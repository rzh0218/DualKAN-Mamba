"""One isolated job; only --mode train may perform optimizer updates."""
import argparse, contextlib, json, os, random, sys, time
from pathlib import Path
from common import ROOT,atomic_json,digest,verify_splits
sys.path.insert(0,str(ROOT))
import numpy as np
import torch
import yaml
from torch.utils.data import DataLoader
from src.data.build import build_dataloader,build_dataset
from src.data.transforms import build_val_transforms
from src.engine.trainer import ThreeStageTrainer
from src.losses.build import build_loss
from src.metrics.fast import FastMetricsCalculator,build_target_cache
from src.utils.misc import set_seed
from variants import build_variant
from schedules import AllGroupWarmupCosine,AllGroupWarmupConstant

@contextlib.contextmanager
def preserve_rng():
    state=(random.getstate(),np.random.get_state(),torch.get_rng_state(),torch.cuda.get_rng_state_all())
    try: yield
    finally:
        random.setstate(state[0]);np.random.set_state(state[1]);torch.set_rng_state(state[2]);torch.cuda.set_rng_state_all(state[3])

class FiniteFP32Loss(torch.nn.Module):
    def __init__(self,inner): super().__init__();self.inner=inner
    def forward(self,outputs,batch,stage=3):
        with torch.autocast(device_type='cuda',enabled=False):
            out={k:(v.float() if torch.is_tensor(v) else v) for k,v in outputs.items()}
            result=self.inner(out,batch,stage=stage)
        if not torch.isfinite(result['loss']): raise FloatingPointError('Non-finite loss; stop this job')
        return result

def audit_data(cfg):
    """File existence and decoded-content duplicate checks, without mutating data."""
    from PIL import Image
    import hashlib
    records={}; fingerprints={}
    d=cfg['data'];root=Path(d['data_root'])
    for split in ('train','test'):
        names=(Path(d['idx_dir'])/(split+'.txt')).read_text().split();records[split]=len(names)
        for name in names:
            image=root/d['img_subdir']/(name+'.png');mask=root/d['mask_subdir']/(name+d['mask_suffix']+'.png')
            if not image.is_file() or not mask.is_file(): raise FileNotFoundError(f'{image} or {mask}')
            with Image.open(image) as im:
                im=im.convert('L');h=hashlib.sha256(str(im.size).encode()+im.tobytes()).hexdigest()
            if h in fingerprints and fingerprints[h][0]!=split:
                raise ValueError(f'Identical decoded image across splits: {fingerprints[h]} vs {(split,name)}')
            fingerprints[h]=(split,name)
    return {'counts':records,'exact_cross_split_duplicate_images':0,'near_duplicate_scene_audit':'not automated; no sequence metadata supplied'}

class AblationTrainer(ThreeStageTrainer):
    def __init__(self,*args,**kwargs):
        super().__init__(*args,**kwargs);self.metric_cache={};self.history=[];self.lr_history=[]
        self.best_metric=-1.0
    def _build_mamba_warmup(self,total_epochs=None):
        if self.cfg['train'].get('all_group_warmup',{}).get('enabled'):
            return None
        return super()._build_mamba_warmup(total_epochs)
    def _set_stage(self,stage):
        super()._set_stage(stage)
        warmup=self.cfg['train'].get('all_group_warmup',{})
        if warmup.get('enabled'):
            if stage!=3: raise ValueError('All-group schedule requires single joint stage')
            self.scheduler=AllGroupWarmupCosine(self.optimizer,self.cfg['train'],total_epochs=sum(self.stage_epochs.values()),warmup_epochs=warmup['epochs'],start_factor=warmup['start_factor'])
            self.mamba_warmup=None
            self.logger.info('[LR-PROTOCOL] All groups warmup20 then COSINE280; separate Mamba warmup disabled; no appended fine-tuning')
    @torch.inference_mode()
    def measure(self,split):
        with preserve_rng():
            if split not in self.metric_cache:
                ds=build_dataset(self.cfg,split)
                ds.transforms=build_val_transforms(512,True,True)
                loader=DataLoader(ds,batch_size=2,shuffle=False,num_workers=0)
                # Cache GT only, keep image memory bounded.
                targets=build_target_cache(torch.cat([b['mask'] for b in loader]))
                self.metric_cache[split]=(loader,targets)
            loader,targets=self.metric_cache[split]
            flags=[(m,m.training) for m in self.model.modules()]
            self.model.eval();calc=FastMetricsCalculator(self.cfg,targets)
            try:
                for batch in loader:
                    pred=self.model(batch['image'].to(self.device))['pred'].float().cpu()
                    if not torch.isfinite(pred).all(): raise FloatingPointError('Nonfinite evaluation prediction')
                    calc.update(pred,batch['mask'])
                result=calc.compute()
                if not all(np.isfinite(v) for v in result.values() if isinstance(v,(float,int))): raise FloatingPointError('Nonfinite metric')
                return result
            finally:
                for m,flag in flags: m.training=flag
    def record(self,label,epoch,stage,metrics):
        self.history.append({'metric_label':label,'epoch':epoch+1,'stage':stage,'metrics':metrics})
        atomic_json(Path(self.dirs['exp'])/'metrics_history.json',self.history)
        self.logger.info('[%s] epoch=%d IoU=%.8f nIoU=%.8f Pd=%.8f Fa=%.8f',label,epoch+1,metrics['iou'],metrics['niou'],metrics['pd'],metrics['fa'])
    def _validate(self,epoch,stage):
        raise RuntimeError('Validation forbidden in no-validation suite')
    def _evaluate_test(self,epoch,stage):
        metrics=self.measure('test');self.record('test_set_selection',epoch,stage,metrics)
        self.test_eval_history.append(dict(epoch=epoch+1,stage=stage,**metrics))
        return metrics['iou'],metrics
    def _train_one_epoch(self,epoch,stage):
        row={'epoch':epoch+1,'lr':{g.get('name','other'):g['lr'] for g in self.optimizer.param_groups}}
        self.lr_history.append(row)
        atomic_json(Path(self.dirs['exp'])/'learning_rates.json',self.lr_history)
        super()._train_one_epoch(epoch,stage)
        if epoch>=0: self.record('training_set',epoch,stage,self.measure('train'))
    def _save_checkpoint(self,epoch,stage,is_best=False,val_record=None,is_last=False,ckpt_prefix=None):
        # Every validation call reaches here; retain only best + last to bound disk usage.
        if is_best or is_last:
            super()._save_checkpoint(epoch,stage,is_best,val_record,is_last,ckpt_prefix='latest_write')
            (Path(self.dirs['checkpoints'])/'latest_write.pth').unlink(missing_ok=True)


def preflight(cfg,out,device="cuda"):
    import copy
    cfg=copy.deepcopy(cfg)
    size=512 if device=="cuda" else 64
    if device=="cpu": cfg["model"]["bg_branch"]["mamba"]["backend"]="reference"
    if device=='cuda' and not torch.cuda.is_available(): raise RuntimeError('CUDA required; refusing CPU fallback')
    verify_splits();audit=audit_data(cfg);set_seed(42)
    model,report=build_variant(cfg);model.to(device).eval()
    loss=FiniteFP32Loss(build_loss(cfg));batch_size=cfg['data']['batch_size'] if device=='cuda' else 2
    torch.cuda.reset_peak_memory_stats() if device=='cuda' else None
    x=torch.rand(batch_size,1,size,size,device=device)
    y=torch.zeros_like(x);y[:,:,size//2:size//2+3,size//2:size//2+3]=1
    # Forward/backward only: no trainer, optimizer, scheduler, checkpoint or optimizer.step.
    model.set_force_T_zero(False);model.set_saliency_alpha(10)
    # Match training-mode BN. These randomly initialized buffers are discarded.
    model.train()
    valid=False
    for scale in ([256.0,16.0,1.0,4096.0] if device=='cuda' else [1.0]):
        model.zero_grad(set_to_none=True)
        with torch.autocast('cuda',dtype=torch.float16,enabled=device=='cuda'): outputs=model(x)
        value=loss(outputs,{'image':x,'mask':y},stage=3)['loss']
        (value*scale).backward()
        finite=all(torch.isfinite(p.grad).all().item() for p in model.parameters() if p.grad is not None)
        target=any(p.grad is not None and bool(p.grad.abs().sum()>0) for p in model.target_branch.kan.parameters())
        mixer_params=list(model.bg_branch.mamba.parameters())
        background=any(p.grad is not None and bool(p.grad.abs().sum()>0) for p in (mixer_params or list(model.bg_branch.kan.parameters())))
        if finite and target and background:
            valid=True
            break
    if not valid: raise FloatingPointError('No finite, nonzero target/background gradient in training-mode preflight')
    expected=cfg['model']['bg_branch']['mamba']['saliency_alpha_max']
    if model.bg_branch.saliency.alpha!=expected: raise RuntimeError('Mask schedule did not take effect')
    # Mask map must reflect activation on nonconstant target signal.
    feat=torch.ones(1,96,16,16,device=device);T=torch.linspace(0,1,512,device=device)[None,None,None,:].expand(1,1,512,512)
    _,mask=model.bg_branch.saliency(feat,T)
    if expected==0 and not torch.equal(mask,torch.ones_like(mask)): raise RuntimeError('Mask must be identity')
    if expected>0 and not bool(mask.min()<1): raise RuntimeError('Mask not enabled')
    atomic_json(out,{'status':'passed','batch_size':batch_size,'peak_allocated_mib':torch.cuda.max_memory_allocated()/2**20 if device=='cuda' else None,'optimizer_steps':0,'gradient_scale':scale,'loss':float(value.detach()),'device':device,'input_size':size,'cuda':torch.cuda.get_device_name() if device=='cuda' else None,'kernel_backend_verified':device=='cuda','torch':torch.__version__,'model':report,'data_audit':audit})



@torch.inference_mode()
def benchmark(model):
    model.eval()
    x=torch.zeros(1,1,512,512,device='cuda')
    for _ in range(10): model(x)
    torch.cuda.synchronize();torch.cuda.reset_peak_memory_stats()
    times=[]
    for _ in range(100):
        begin=torch.cuda.Event(enable_timing=True);end=torch.cuda.Event(enable_timing=True)
        begin.record();model(x);end.record();torch.cuda.synchronize();times.append(begin.elapsed_time(end))
    median=float(np.median(times))
    return {'batch':1,'input':512,'precision':'FP32','warmup':10,'iterations':100,
            'latency_median_ms':median,'latency_p95_ms':float(np.percentile(times,95)),
            'fps':1000/median,'peak_allocated_mb':torch.cuda.max_memory_allocated()/2**20,
            'gpu':torch.cuda.get_device_name(),'scope':'model only; excludes data loading and postprocessing',
            'flops':None,'flops_note':'Not automatically counted; custom Mamba kernel requires a supported counter.'}


def train(cfg,config):
    if not torch.cuda.is_available(): raise RuntimeError('CUDA required')
    verify_splits();set_seed(42)
    train_loader=build_dataloader(cfg,'train');test_loader=build_dataloader(cfg,'test')
    if cfg['data']['use_val'] or (Path(cfg['data']['idx_dir'])/'val.txt').exists(): raise ValueError('Validation must not exist')
    if not len(train_loader) or not len(test_loader): raise ValueError('Empty train/validation loader')
    model,report=build_variant(cfg)
    exp=Path(cfg['project']['output_dir'])/config.stem
    atomic_json(exp/'variant.json',report)
    criterion=FiniteFP32Loss(build_loss(cfg))
    trainer=AblationTrainer(cfg,model,criterion,train_loader,None,test_loader,config.stem)
    # Reset data/augmentation stream after model replacements consume different initializers.
    assert [trainer.stage_epochs[s] for s in (1,2,3)]==[0,0,300]
    set_seed(42);start=time.time();trainer.train(start_stage=3)
    best=exp/'checkpoints/best_model.pth'
    if not best.exists(): raise RuntimeError('No test-selected best checkpoint')
    state=torch.load(best,map_location=trainer.device,weights_only=False)
    trainer.model.load_state_dict(state['model_state_dict'],strict=True)
    # alpha is a Python attribute, not in state_dict: restore the selected stage/epoch schedule.
    if state['stage']==3: trainer.model.set_saliency_alpha(state['epoch']-sum(trainer.stage_epochs[s] for s in (1,2)))
    else: trainer.model.set_saliency_alpha_value(0.0)
    trainer.model.set_force_T_zero(False)
    selection=trainer.measure('test')
    if abs(selection['iou']-state['val_record']['val_iou'])>1e-7: raise RuntimeError('Reloaded test-selection metric mismatch')
    test=selection
    efficiency=benchmark(trainer.model)
    last_path=exp/'checkpoints/last_model.pth'
    last=torch.load(last_path,map_location=trainer.device,weights_only=False)
    trainer.model.load_state_dict(last['model_state_dict'],strict=True)
    trainer.model.set_force_T_zero(False)
    trainer.model.set_saliency_alpha(last['epoch'])
    endpoint=trainer.measure('test')
    result={'treatment':cfg['ablation']['treatment'],'protocol':'single_stage_joint300_warmup20_cosine280','last_test_set':endpoint,'last_epoch':last['epoch']+1,'status':'completed','dataset':cfg['ablation']['dataset'],'group':cfg['ablation']['group'],'seed':42,
            'selection':'test_set_selection','best':state['val_record'],'test_set_selection':selection,'test_set':test,
            'parameters':report['parameters'],'variant':report,'training_seconds':time.time()-start,'efficiency':efficiency,
            'config_sha256':digest(config),'checkpoint_sha256':digest(best),'checkpoint':str(best)}
    atomic_json(exp/'result.json',result)

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--config',type=Path,required=True);p.add_argument('--mode',choices=['preflight','train'],required=True);p.add_argument('--report',type=Path);p.add_argument('--device',choices=['cpu','cuda'],default='cuda')
    a=p.parse_args();cfg=yaml.safe_load(a.config.read_text())
    if a.mode=='preflight': preflight(cfg,a.report or a.config.with_suffix('.preflight.json'),a.device)
    else: train(cfg,a.config)
