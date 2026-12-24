"""Continue NUDT epochs 301-328, the first part of the 301-350 stage with restored optimizer and endpoint learning rates."""
import sys,json,time,copy,shutil,fcntl
from pathlib import Path
BASE=Path(__file__).resolve().parent
sys.path.insert(0,str(BASE))
from worker import AblationTrainer,FiniteFP32Loss,build_loss,build_dataloader,set_seed,torch,yaml,build_variant,atomic_json,digest
from src.engine.optimizer import build_scheduler
SOURCE=BASE/'outputs/300/runs/nudt_W20B8C_seed42'
OUT=BASE/'outputs/328'

def main():
 OUT.mkdir(exist_ok=True)
 lock=(OUT/'run.lock').open('a');fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
 if (OUT/'runs/continue350/result.json').exists(): raise RuntimeError('Already completed; refusing duplicate')
 if (OUT/'started.json').exists(): raise RuntimeError('Existing attempt: inspect before restarting')
 if not torch.cuda.is_available(): raise RuntimeError('CUDA unavailable')
 source_last=SOURCE/'checkpoints/last_model.pth';source_best=SOURCE/'checkpoints/best_model.pth'
 cfg=yaml.safe_load((SOURCE/'config/config.yaml').read_text());cfg=copy.deepcopy(cfg)
 assert cfg['data']['use_val']==False and cfg['ablation']['group']=='W20B8C' and cfg['ablation']['model_variant']=='M1'
 assert [cfg['train'][f'stage{i}']['epochs'] for i in (1,2,3)]==[0,0,300]
 cfg['project']['output_dir']=str(OUT/'runs')
 cfg['train']['stage3']['epochs']=50
 cfg['train']['all_group_warmup']={'enabled':False}
 cfg['train'].update(mamba_warmup_epochs=0,final_eval=False)
 protocol={'start_epoch':301,'end_epoch':350,'source':'last epoch300, original uncalibrated weights','optimizer':'restored AdamW state and AMP scaler','scheduler':'constant actual endpoint learning rates; no warmup or LR restart','seed':42,'rng':'reset42; checkpoint has no RNG state, not exact stochastic continuation','selection':'test_set_selection; retain original best296','source_last_sha256':digest(source_last),'source_best_sha256':digest(source_best),'batch':8,'no_validation':True}
 cfg['continuation']=protocol
 atomic_json(OUT/'protocol.json',protocol);(OUT/'config.yaml').write_text(yaml.safe_dump(cfg,sort_keys=False))
 set_seed(42);model,report=build_variant(cfg)
 state=torch.load(source_last,map_location='cpu',weights_only=False);assert state['epoch']==299
 model.load_state_dict(state['model_state_dict'],strict=True)
 trainer=AblationTrainer(cfg,model,FiniteFP32Loss(build_loss(cfg)),build_dataloader(cfg,'train'),None,build_dataloader(cfg,'test'),'continue350')
 trainer._set_stage(3)
 trainer.optimizer.load_state_dict(state['optimizer_state_dict'])
 trainer.scaler.load_state_dict(state['scaler_state_dict'])
 trainer.scheduler=None;trainer.mamba_warmup=None
 protocol['learning_rates']={g.get('name','other'):g['lr'] for g in trainer.optimizer.param_groups}
 atomic_json(OUT/'protocol.json',protocol)
 old=json.loads((SOURCE/'result.json').read_text());trainer.best_metric=old['test_set_selection']['iou'];trainer.best_val_record=old['best']
 best=Path(trainer.dirs['checkpoints'])/'best_model.pth';shutil.copyfile(source_best,best)
 trainer.model.set_force_T_zero(False);set_seed(42)
 atomic_json(OUT/'started.json',{'pid':__import__('os').getpid(),'protocol':protocol})
 atomic_json(OUT/'status.json',{'status':'running','epoch':300,'end_epoch':350,'best':trainer.best_val_record})
 start=time.time()
 for epoch in range(300,328):
  trainer.current_epoch=epoch;trainer.model.set_saliency_alpha(epoch)
  trainer._train_one_epoch(epoch,3)
  metric,det=trainer._evaluate_test(epoch,3)
  improved=metric>trainer.best_metric+1e-8
  if improved:
   trainer.best_metric=metric;trainer.best_val_record={'epoch':epoch+1,'stage':3,'mode':'test','val_iou':det['iou'],'val_niou':det['niou'],'val_pd':det['pd'],'val_fa':det['fa'],'threshold':det['threshold']}
   trainer._save_checkpoint(epoch,3,is_best=True,val_record=trainer.best_val_record)
  trainer._save_checkpoint(epoch,3,is_last=True)
  atomic_json(OUT/'status.json',{'status':'running','epoch':epoch+1,'end_epoch':350,'best':trainer.best_val_record})
 trainer.tb_logger.close()
 print('Epoch 328 saved. Resume with continue350.py.')
if __name__=='__main__':main()
