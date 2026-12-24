"""Train IRSTD-1K from scratch: 600 epochs = 20 warmup + 580 cosine, batch 8.

Protocol:
  - NUDT W20B8C recipe (LR / loss / model), IRSTD-1K 800-train / 201-test data, no validation.
  - Single joint stage (stage1=stage2=0, stage3=600).
  - Test-only selection from epoch 101; no train-set and no val evaluation.
  - Fast evaluation: trainer._evaluate_test with cached GT components (FastMetricsCalculator).
"""
import fcntl, json, os, sys, time
from pathlib import Path

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))
from common import atomic_json, digest, verify_splits
from worker import (AblationTrainer, FiniteFP32Loss, audit_data, build_dataloader,
                    build_loss, build_variant, set_seed, torch, yaml)
from src.engine.trainer import ThreeStageTrainer
from schedules import AllGroupWarmupCosine

torch.set_num_threads(4)
OUT = ROOT / 'results'
EXP = 'irstd_W20B8C600_seed42'


class IrstdTrainer(AblationTrainer):
    """AblationTrainer minus per-epoch train-set evaluation."""

    def _save_checkpoint(self,epoch,stage,is_best=False,val_record=None,is_last=False,ckpt_prefix=None):
        if is_last:
            return super()._save_checkpoint(epoch,stage,is_last=True)
        if epoch+1<101:
            return
        row=self.history[-1]
        assert row['epoch']==epoch+1
        m=row['metrics']
        folder=Path(self.dirs['checkpoints'])
        manifest=folder/'top3.json'
        old=json.loads(manifest.read_text()) if manifest.exists() else []
        name=f'test_epoch_{epoch+1:03d}'
        item=dict(epoch=epoch+1,file=name+'.pth',iou=m['iou'],niou=m['niou'],pd=m['pd'],fa=m['fa'],fa_unit=m['fa_unit'])
        top=sorted([r for r in old if r['epoch']!=epoch+1]+[item],key=lambda r:(-r['iou'],r['epoch']))[:3]
        if item not in top:
            return
        record=dict(epoch=epoch+1,stage=stage,mode='test',val_iou=m['iou'],val_niou=m['niou'],val_pd=m['pd'],val_fa=m['fa'],threshold=m['threshold'],fa_unit=m['fa_unit'])
        ThreeStageTrainer._save_checkpoint(self,epoch,stage,val_record=record,ckpt_prefix=name+'.tmp')
        (folder/(name+'.tmp.pth')).replace(folder/item['file'])
        link=folder/'best_model.pth.tmp'
        link.unlink(missing_ok=True)
        link.symlink_to(top[0]['file'])
        link.replace(folder/'best_model.pth')
        atomic_json(manifest,top)
        for r in old:
            if r not in top and r['file']==f"test_epoch_{r['epoch']:03d}.pth":
                (folder/r['file']).unlink(missing_ok=True)

    def _train_one_epoch(self, epoch, stage):
        self.lr_history.append({'epoch': epoch + 1,
                                'lr': {g.get('name', 'other'): g['lr']
                                       for g in self.optimizer.param_groups}})
        atomic_json(Path(self.dirs['exp']) / 'learning_rates.json', self.lr_history)
        ThreeStageTrainer._train_one_epoch(self, epoch, stage)

    def _evaluate_test(self, epoch, stage):
        start = time.perf_counter()
        metric, det = ThreeStageTrainer._evaluate_test(self, epoch, stage)
        self.record('test_set_selection', epoch, stage, det)
        self.logger.info('[EVAL_TIMING] epoch=%d images=%d batch=%s seconds=%.2f',
                         epoch + 1, len(self.test_loader.dataset),
                         self.test_loader.batch_size, time.perf_counter() - start)
        return metric, det


def main():
    OUT.mkdir(exist_ok=True)
    lock = (OUT / 'run.lock').open('a')
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    if (OUT / 'started.json').exists():
        raise RuntimeError('Existing attempt: inspect before restarting')
    if not torch.cuda.is_available():
        raise RuntimeError('CUDA unavailable')

    cfg = yaml.safe_load((ROOT / 'config.yaml').read_text())
    cfg["data"]["idx_dir"] = str(ROOT / "splits/irstd")
    cfg["data"]["data_root"] = str((ROOT / cfg["data"]["data_root"]).resolve())
    cfg["project"]["output_dir"] = str(OUT / "runs")
    assert cfg['data']['batch_size'] == 8 and cfg['data']['use_val'] is False
    assert [cfg['train'][f'stage{i}']['epochs'] for i in (1, 2, 3)] == [0, 0, 600]
    assert cfg['train']['all_group_warmup'] == {'enabled': True, 'epochs': 20,
                                                'start_factor': 0.1, 'after': 'cosine'}
    assert cfg['train']['eval_on_test_from_epoch'] == 101 and cfg['train']['eval_interval']==1 and cfg['train']['eval_on_test']
    assert cfg['eval']['filter']['area_min'] == 1 and cfg['eval']['threshold'] == 0.3
    assert cfg['ablation']['model_variant'] == 'M1'

    verify_splits()
    audit = audit_data(cfg)
    train_loader = build_dataloader(cfg, 'train')
    test_loader = build_dataloader(cfg, 'test')
    if (Path(cfg['data']['idx_dir']) / 'val.txt').exists():
        raise ValueError('Validation split must not exist')
    assert len(train_loader.dataset) == 800 and len(test_loader.dataset) == 201
    assert not set(train_loader.dataset.sample_names) & set(test_loader.dataset.sample_names)

    set_seed(42)
    model, report = build_variant(cfg)
    exp = OUT / 'runs' / EXP
    atomic_json(exp / 'variant.json', report)
    trainer = IrstdTrainer(cfg, model, FiniteFP32Loss(build_loss(cfg)),
                           train_loader, None, test_loader, EXP)

    probe = AllGroupWarmupCosine(trainer.optimizer, cfg['train'],
                                 total_epochs=sum(trainer.stage_epochs.values()),
                                 warmup_epochs=20, start_factor=0.1)
    assert probe.total_epochs == 600 and probe.warmup_epochs == 20
    lr_first = probe.get_last_lr()
    probe.last_epoch = 599
    probe._apply()
    lr_last = probe.get_last_lr()

    protocol = json.loads((ROOT / 'protocol.json').read_text())
    protocol.update({
        'config_sha256': digest(ROOT / 'config.yaml'),
        'code_sha256': digest(ROOT / 'src/engine/trainer.py'),
        'lr_first_epoch': {n: v for n, v in zip(probe.names, lr_first)},
        'lr_last_epoch': {n: v for n, v in zip(probe.names, lr_last)},
        'train_images': len(train_loader.dataset),
        'test_images': len(test_loader.dataset),
        'iters_per_epoch': len(train_loader),
        'parameters': report['parameters'],
        'data_audit': audit,
        'cuda': torch.cuda.get_device_name(),
    })
    atomic_json(OUT / 'protocol.json', protocol)
    atomic_json(OUT / 'status.json', {'status': 'running', 'epoch': 0, 'end_epoch': 600,
                                      'best': None})
    trainer.logger.info('ACTUAL PROTOCOL: scratch seed42 batch8 warmup20 cosine580; '
                        'test-only evaluation epochs 101-600; no train evaluation')

    start = time.time()
    trainer.train(start_stage=3)

    assert [r['epoch'] for r in trainer.history]==list(range(101,601))
    best_path = exp / 'checkpoints/best_model.pth'
    if not best_path.exists():
        raise RuntimeError('No test-selected best checkpoint')
    state = torch.load(best_path, map_location=trainer.device, weights_only=False)
    trainer.model.load_state_dict(state['model_state_dict'], strict=True)
    trainer.model.set_saliency_alpha(state['epoch'])
    trainer.model.set_force_T_zero(False)
    selected_fast = trainer.measure('test')
    delta = abs(selected_fast['iou'] - state['val_record']['val_iou'])

    last_path = exp / 'checkpoints/last_model.pth'
    last = torch.load(last_path, map_location=trainer.device, weights_only=False)
    trainer.model.load_state_dict(last['model_state_dict'], strict=True)
    trainer.model.set_saliency_alpha(last['epoch'])
    trainer.model.set_force_T_zero(False)
    endpoint = trainer.measure('test')

    result = {
        'experiment': EXP,
        'status': 'completed',
        'selection': 'test_set_selection',
        'batch_size': 8,
        'total_epochs': 600,
        'lr_schedule': 'warmup20 + cosine580',
        'best': state['val_record'],
        'best_checkpoint_epoch': state['epoch'] + 1,
        'test_selected': selected_fast,
        'fast_eval_vs_selection_abs_iou_diff': delta,
        'epoch600': endpoint,
        'parameters': report['parameters'],
        'seconds': time.time() - start,
        'config_sha256': protocol['config_sha256'],
        'checkpoint_sha256': digest(best_path),
    }
    atomic_json(exp / 'result.json', result)
    atomic_json(OUT / 'status.json', {'status': 'completed', 'epoch': 600,
                                      'best': state['val_record']})
    print(json.dumps(result, indent=2, ensure_ascii=False), flush=True)


if __name__ == '__main__':
    main()
