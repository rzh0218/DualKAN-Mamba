"""Stage 3 best-checkpoint refinement and training-only BN calibration."""
import copy
from contextlib import contextmanager
import hashlib
import json
import math
import os
import random

import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset

from ..metrics.build import MetricsCalculator
from .optimizer import build_optimizer


def capture_rng():
    return dict(python=random.getstate(), numpy=np.random.get_state(),
                torch=torch.get_rng_state(),
                cuda=torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None)


def restore_rng(state):
    random.setstate(state['python'])
    np.random.set_state(state['numpy'])
    torch.set_rng_state(state['torch'].cpu())
    if state['cuda'] is not None:
        torch.cuda.set_rng_state_all([value.cpu() for value in state['cuda']])


def cpu_state(model):
    return {name: value.detach().cpu().clone() for name, value in model.state_dict().items()}


def state_hash(model):
    digest = hashlib.sha256()
    for name, value in model.state_dict().items():
        digest.update(name.encode())
        digest.update(value.detach().cpu().contiguous().numpy().tobytes())
    return digest.hexdigest()


def atomic_json(path, value):
    temporary = path + '.tmp'
    with open(temporary, 'w') as stream:
        json.dump(value, stream, indent=2, allow_nan=False)
    os.replace(temporary, path)


@contextmanager
def preserved_evaluation(model):
    rng = capture_rng()
    flags = [(module, module.training) for module in model.modules()]
    before = state_hash(model)
    try:
        model.eval()
        yield
        if before != state_hash(model):
            raise RuntimeError('Evaluation changed model state')
    finally:
        for module, flag in flags:
            module.training = flag
        restore_rng(rng)


class FullFrameFlips(Dataset):
    """Common per-image flip stream used by the previous NUDT short runs."""
    def __init__(self, dataset, epoch, seed):
        self.dataset, self.epoch, self.seed = dataset, epoch, seed

    def __len__(self):
        return len(self.dataset)

    def __getitem__(self, index):
        item = dict(self.dataset[index])
        rng = random.Random(self.seed * 10000 + self.epoch * 1000 + index)
        rng.random()
        horizontal, vertical = rng.random() < .5, rng.random() < .5
        for key in ('image', 'mask'):
            if horizontal:
                item[key] = item[key].flip(-1)
            if vertical:
                item[key] = item[key].flip(-2)
        return item


class Stage3Refinement:
    """Optional Stage 3 tail; each phase starts from the current best model.

    State includes phase position, optimizer/scaler, RNG and the selected model,
    so an epoch-boundary resume also works into a new experiment directory.
    """
    def __init__(self, trainer):
        self.t = trainer
        self.cfg = trainer.cfg
        self.options = copy.deepcopy(self.cfg['train']['stage3']['refinement'])
        self.phases = self.options['phases']
        if not self.phases or any(int(p['epochs']) <= 0 for p in self.phases):
            raise ValueError('Stage3 refinement needs positive phase budgets')
        names = [p['name'] for p in self.phases]
        if len(set(names)) != len(names) or any(not n.replace('_', '').isalnum() for n in names):
            raise ValueError('Refinement phase names must be unique safe identifiers')
        for phase in self.phases:
            if phase.get('selection', 'endpoint') not in ('each_epoch', 'endpoint'):
                raise ValueError('Unknown refinement selection rule')
            for key in ('lr_encoder', 'lr_target', 'lr_bg'):
                if not math.isfinite(float(phase[key])) or float(phase[key]) <= 0:
                    raise ValueError('Refinement learning rates must be positive and finite')
            ratio = float(phase.get('min_lr_ratio', .5))
            if not 0 < ratio <= 1:
                raise ValueError('min_lr_ratio must be in (0,1]')
        self.mode = 'val' if trainer.val_loader is not None else 'test'
        self.selector = trainer.val_loader if self.mode == 'val' else trainer.test_loader
        if self.selector is None or (self.mode == 'test' and not self.cfg['train'].get('eval_on_test')):
            raise ValueError('Refinement requires validation or explicitly enabled test selection')
        self.train_eval = trainer._make_training_metric_loader()
        train_ids = set(getattr(self.train_eval.dataset, 'sample_names', []))
        selected_ids = set(getattr(self.selector.dataset, 'sample_names', []))
        if train_ids & selected_ids:
            raise ValueError('Training and selection splits overlap')
        # The selection loader has a fixed order and evaluation batch size.
        self.selector = DataLoader(self.selector.dataset, batch_size=self.cfg['data']['batch_size'],
                                   shuffle=False, drop_last=False, num_workers=0,
                                   collate_fn=self.selector.collate_fn)
        self.root = trainer.dirs['exp']
        self.best_path = os.path.join(trainer.dirs['checkpoints'], 'best_model.pth')
        self.history = []
        self.summary = []
        self.best = None
        self.best_record = None

    def evaluate(self, loader):
        with preserved_evaluation(self.t.model), torch.inference_mode():
            calculator = MetricsCalculator(self.cfg)
            for batch in loader:
                prediction = self.t.model(batch['image'].to(self.t.device))['pred'].float().cpu()
                if not torch.isfinite(prediction).all():
                    raise RuntimeError('Non-finite refinement prediction')
                calculator.update(prediction, batch['mask'].cpu())
            return calculator.compute()

    def select(self, metric, phase, epoch, calibrated=False):
        if self.best is not None and metric['iou'] <= self.t.best_metric + 1e-8:
            return False
        self.t.best_metric = metric['iou']
        self.best = cpu_state(self.t.model)
        self.best_record = dict(epoch=self.t.current_epoch + 1, stage=3, mode=self.mode,
                                phase=phase, phase_epoch=epoch, bn_calibrated=calibrated,
                                val_iou=metric['iou'], val_niou=metric['niou'],
                                val_pd=metric['pd'], val_fa=metric['fa'],
                                threshold=metric['threshold'])
        self.t.best_val_record = copy.deepcopy(self.best_record)
        # Selection weights are not a training-resume checkpoint.
        torch.save(dict(model_state_dict=self.best, cfg=self.cfg, best_metric=self.t.best_metric,
                        epoch=self.t.current_epoch, stage=3, val_record=self.best_record,
                        inference_only=True), self.best_path)
        return True

    def calibrate(self):
        """Reset cumulative BN using ONLY unaugmented training images."""
        model = self.t.model
        rng, before = capture_rng(), cpu_state(model)
        flags = [(module, module.training) for module in model.modules()]
        allowed, momenta = set(), {}
        model.eval()
        for name, module in model.named_modules():
            if isinstance(module, torch.nn.modules.batchnorm._BatchNorm) and module.track_running_stats:
                momenta[name] = module.momentum
                module.reset_running_stats()
                module.momentum = None
                module.train()
                allowed.update(name + '.' + k for k in ('running_mean', 'running_var', 'num_batches_tracked'))
        try:
            with torch.no_grad():
                for batch in self.train_eval:
                    output = model(batch['image'].to(self.t.device))
                    if not torch.isfinite(output['pred']).all():
                        raise RuntimeError('Non-finite output during BN calibration')
            for name, value in model.state_dict().items():
                if not torch.isfinite(value).all():
                    raise RuntimeError('Non-finite calibrated state: ' + name)
                if name not in allowed and not torch.equal(value.cpu(), before[name]):
                    raise RuntimeError('BN calibration changed non-BN state: ' + name)
            for name, module in model.named_modules():
                if name in momenta and int(module.num_batches_tracked) != len(self.train_eval):
                    raise RuntimeError('Calibration batch count mismatch: ' + name)
            return dict(training_images=len(self.train_eval.dataset), batches=len(self.train_eval),
                        bn_layers=len(momenta), parameters_and_non_bn_buffers_unchanged=True)
        except Exception:
            model.load_state_dict(before)
            raise
        finally:
            for name, module in model.named_modules():
                if name in momenta:
                    module.momentum = momenta[name]
            for module, flag in flags:
                module.training = flag
            restore_rng(rng)

    def checkpoint(self, phase_index, phase_epoch, completed=False):
        state = dict(epoch=self.t.current_epoch, stage=3, global_step=self.t.global_step,
                     cfg=self.cfg, model_state_dict=self.t.model.state_dict(),
                     optimizer_state_dict=self.t.optimizer.state_dict(),
                     scaler_state_dict=self.t.scaler.state_dict(), best_metric=self.t.best_metric,
                     val_record=self.best_record,
                     stage3_refinement=dict(options=self.options, phase_index=phase_index,
                         phase_epoch=phase_epoch, completed=completed, best_model=self.best,
                         best_record=self.best_record, history=self.history, summary=self.summary,
                         rng=capture_rng(), selection_mode=self.mode))
        for name in ('stage3_refinement_last.pth', 'last_model.pth'):
            path = os.path.join(self.t.dirs['checkpoints'], name)
            torch.save(state, path + '.tmp')
            os.replace(path + '.tmp', path)
        atomic_json(os.path.join(self.root, 'stage3_refinement_history.json'), self.history)
        atomic_json(os.path.join(self.root, 'stage3_refinement_status.json'),
                    dict(status='completed' if completed else 'running', phase_index=phase_index,
                         phase_epoch=phase_epoch, best_iou=self.t.best_metric,
                         selection_mode=self.mode, summary=self.summary))

    def train_epoch(self, phase, epoch):
        t = self.t
        seed = int(self.cfg['project'].get('seed', 42))
        epoch_seed = seed * 10000 + epoch
        random.seed(epoch_seed); np.random.seed(epoch_seed); torch.manual_seed(epoch_seed)
        if t.device.type == 'cuda':
            torch.cuda.manual_seed_all(epoch_seed)
        dataset = FullFrameFlips(self.train_eval.dataset, epoch, seed)
        loader = DataLoader(dataset, batch_size=self.cfg['data']['batch_size'], shuffle=True,
                            generator=torch.Generator().manual_seed(epoch_seed), drop_last=True,
                            num_workers=0, collate_fn=self.train_eval.collate_fn)
        if not len(loader):
            raise ValueError('Training split smaller than refinement batch size')
        t.model.train()
        t._unfreeze_all()
        if hasattr(t.model, 'set_force_T_zero'):
            t.model.set_force_T_zero(False)
        if hasattr(t.model, 'set_saliency_alpha_value'):
            t.model.set_saliency_alpha_value(0.)
        losses, retries = {}, 0
        for step, batch in enumerate(loader):
            progress = ((epoch - 1) * len(loader) + step) / max(1, int(phase['epochs']) * len(loader) - 1)
            ratio = float(phase.get('min_lr_ratio', .5))
            for group in t.optimizer.param_groups:
                key = 'lr_bg' if group['name'] in ('bg_branch', 'mamba') else (
                    'lr_target' if group['name'] == 'target_branch' else 'lr_encoder')
                group['lr'] = float(phase[key]) * (ratio + (1 - ratio) * .5 * (1 + math.cos(math.pi * progress)))
            batch = dict(batch, image=batch['image'].to(t.device), mask=batch['mask'].to(t.device))
            # Retry overflows without applying additional BN or RNG updates.
            buffers = [(v, v.clone()) for m in t.model.modules()
                       if isinstance(m, torch.nn.modules.batchnorm._BatchNorm) and m.track_running_stats
                       for v in (m.running_mean, m.running_var, m.num_batches_tracked)]
            rng = capture_rng()
            for attempt in range(12):
                if attempt:
                    with torch.no_grad():
                        for value, saved in buffers:
                            value.copy_(saved)
                    restore_rng(rng)
                t.optimizer.zero_grad(set_to_none=True)
                with torch.autocast(device_type=t.device.type, dtype=torch.float16, enabled=t.use_amp):
                    output = t.model(batch['image'])
                output = {k: v.float() if isinstance(v, torch.Tensor) else v for k, v in output.items()}
                with torch.autocast(device_type=t.device.type, enabled=False):
                    raw = t.criterion(output, batch, stage=3)
                if not all(torch.isfinite(v).all() for v in raw.values()):
                    raise RuntimeError('Non-finite Stage3 refinement loss')
                t.scaler.scale(raw['loss']).backward()
                t.scaler.unscale_(t.optimizer)
                norm = torch.nn.utils.clip_grad_norm_(t.model.parameters(), self.cfg['train'].get('grad_clip', 1.))
                if torch.isfinite(norm):
                    t.scaler.step(t.optimizer); t.scaler.update()
                    break
                if not t.use_amp:
                    raise RuntimeError('Non-finite FP32 refinement gradient')
                t.scaler.update(new_scale=t.scaler.get_scale() / 2)
            else:
                raise RuntimeError('12 failed refinement gradient attempts')
            retries += attempt
            t.global_step += 1
            for key, value in raw.items():
                losses[key] = losses.get(key, 0.) + float(value.detach()) / len(loader)
        return dict(losses=losses, overflow_retries=retries, successful_updates=len(loader),
                    lr={g['name']: g['lr'] for g in t.optimizer.param_groups})

    def run(self, resume=None):
        t = self.t
        if resume:
            if resume['options'] != self.options or resume['selection_mode'] != self.mode:
                raise ValueError('Cannot resume refinement with changed protocol')
            self.best = {k: v.detach().cpu().clone() for k, v in resume['best_model'].items()}
            self.best_record = resume['best_record']
            self.history, self.summary = resume['history'], resume['summary']
            restore_rng(resume['rng'])
            # Restore selected weights file in a new output directory as well.
            torch.save(dict(model_state_dict=self.best, cfg=self.cfg, val_record=self.best_record,
                            best_metric=t.best_metric, inference_only=True), self.best_path)
            first, first_epoch = resume['phase_index'], resume['phase_epoch']
        else:
            if not os.path.exists(self.best_path):
                raise RuntimeError('Stage3 refinement requires an existing selected checkpoint')
            saved = torch.load(self.best_path, map_location='cpu', weights_only=False)
            t.model.load_state_dict(saved['model_state_dict'], strict=True)
            self.select(self.evaluate(self.selector), 'base', 0)
            if self.options.get('calibrate_initial', False):
                self.calibrate()
                self.select(self.evaluate(self.selector), 'initial_bn', 0, True)
            first, first_epoch = 0, 0
        for index in range(first, len(self.phases)):
            phase = self.phases[index]
            t.logger.info('[STAGE3-REFINE] %s: %d epochs, selection=%s, normal BN updates',
                          phase['name'], phase['epochs'], phase.get('selection', 'endpoint'))
            continuing = resume is not None and index == first and first_epoch > 0
            if not continuing:
                t.model.load_state_dict(self.best)
                t._unfreeze_all()
                cfg = copy.deepcopy(self.cfg)
                cfg['train']['stage1'].update({k: phase[k] for k in ('lr_encoder', 'lr_target', 'lr_bg')})
                t.optimizer = build_optimizer(t.model, cfg)
                t.scaler = torch.amp.GradScaler('cuda', enabled=t.use_amp, init_scale=128.)
            t.scheduler = t.mamba_warmup = None
            start = first_epoch if continuing else 0
            for epoch in range(start + 1, int(phase['epochs']) + 1):
                t.current_epoch = sum(t.stage_epochs.values()) + sum(int(p['epochs']) for p in self.phases[:index]) + epoch - 1
                t.current_stage = 3
                row = dict(phase=phase['name'], phase_epoch=epoch, epoch=t.current_epoch + 1,
                           **self.train_epoch(phase, epoch))
                row['training_set'] = self.evaluate(self.train_eval)
                t.logger.info('[TRAIN-METRICS] Stage3/%s epoch%d IoU %.8f nIoU %.8f Pd %.8f Fa %.8f',
                              phase['name'], epoch, *[row['training_set'][k] for k in ('iou', 'niou', 'pd', 'fa')])
                if phase.get('selection', 'endpoint') == 'each_epoch':
                    metric = self.evaluate(self.selector)
                    row[self.mode + '_set_selection'] = metric
                    self.select(metric, phase['name'], epoch)
                self.history.append(row)
                self.checkpoint(index, epoch)
            # Every phase calibrates the terminal candidate (or selected best
            # for the coarse refine phase), then compares it with the incumbent.
            if phase.get('selection', 'endpoint') == 'each_epoch':
                t.model.load_state_dict(self.best)
            before = self.evaluate(self.selector)
            audit = self.calibrate()
            after = self.evaluate(self.selector)
            candidate = os.path.join(t.dirs['checkpoints'], 'stage3_' + phase['name'] + '_bn.pth')
            torch.save(dict(model_state_dict=t.model.state_dict(), cfg=self.cfg,
                            phase=phase, selection_mode=self.mode, metrics=after,
                            calibration=audit, inference_only=True), candidate)
            improved = self.select(after, phase['name'], int(phase['epochs']), True)
            self.summary.append(dict(phase=phase['name'], before_bn=before, after_bn=after,
                                     calibration=audit, improved=improved, best_iou=t.best_metric))
            t.model.load_state_dict(self.best)
            # A phase-boundary checkpoint starts a fresh optimizer next phase.
            self.checkpoint(index + 1, 0, completed=index + 1 == len(self.phases))
            first_epoch = 0
        t.model.load_state_dict(self.best)
        t.best_val_record = self.best_record
        atomic_json(os.path.join(self.root, 'stage3_refinement_results.json'),
                    dict(status='completed', selection_mode=self.mode, best=self.best_record,
                         phases=self.summary, total_refinement_epochs=sum(int(p['epochs']) for p in self.phases)))
