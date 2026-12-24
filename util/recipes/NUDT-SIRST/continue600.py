"""Continue NUDT epochs501-600 with restored optimizer and endpoint learning rates."""
import sys,json,time,copy,shutil,fcntl
from pathlib import Path
BASE=Path(__file__).resolve().parent
sys.path.insert(0,str(BASE))
from worker import AblationTrainer,FiniteFP32Loss,build_loss,build_dataloader,set_seed,torch,yaml,build_variant,atomic_json,digest
from src.engine.optimizer import build_scheduler
SOURCE=BASE/'outputs/500/runs/continue500'
OUT=BASE/'outputs/600'


from worker import preserve_rng,build_dataset,build_val_transforms,DataLoader,build_target_cache,FastMetricsCalculator,np
from src.engine.trainer import ThreeStageTrainer
torch.set_num_threads(4)
class FastTrainer(AblationTrainer):
    @torch.inference_mode()
    def measure(self,split):
        with preserve_rng():
            if split not in self.metric_cache:
                ds=build_dataset(self.cfg,split)
                ds.transforms=build_val_transforms(512,True,True)
                loader=DataLoader(ds,batch_size=2,shuffle=False,num_workers=2,pin_memory=True,persistent_workers=True)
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
    def _train_one_epoch(self,epoch,stage):
        self.lr_history.append({'epoch':epoch+1,'lr':{g.get('name','other'):g['lr'] for g in self.optimizer.param_groups}})
        atomic_json(Path(self.dirs['exp'])/'learning_rates.json',self.lr_history)
        ThreeStageTrainer._train_one_epoch(self,epoch,stage)
    def _evaluate_test(self,epoch,stage):
        start=time.perf_counter()
        out=super()._evaluate_test(epoch,stage)
        self.logger.info('[EVAL_TIMING] test seconds=%.3f batch=2 threads=4',time.perf_counter()-start)
        return out


def main():
 OUT.mkdir(exist_ok=True)
 lock=(OUT/'run.lock').open('a');fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
 if (OUT/'runs/continue600/result.json').exists(): raise RuntimeError('Already completed; refusing duplicate')
 if (OUT/'started.json').exists(): raise RuntimeError('Existing attempt: inspect before restarting')
 if not torch.cuda.is_available(): raise RuntimeError('CUDA unavailable')
 source_last=SOURCE/'checkpoints/last_model.pth';source_best=SOURCE/'checkpoints/best_model.pth'
 cfg=yaml.safe_load((SOURCE/'config/config.yaml').read_text());cfg=copy.deepcopy(cfg)
 assert cfg['data']['use_val']==False and cfg['ablation']['group']=='W20B8C' and cfg['ablation']['model_variant']=='M1'
 assert [cfg['train'][f'stage{i}']['epochs'] for i in (1,2,3)]==[0,0,150]
 cfg['project']['output_dir']=str(OUT/'runs')
 cfg['train']['stage3']['epochs']=100
 cfg['train']['all_group_warmup']={'enabled':False}
 cfg['train'].update(mamba_warmup_epochs=0,final_eval=False)
 protocol={'start_epoch':501,'end_epoch':600,'source':'latest saved continuation checkpoint; no BN calibration','optimizer':'restored AdamW state and AMP scaler','scheduler':'constant actual endpoint learning rates; no warmup or LR restart','seed':42,'rng':'reset42; checkpoint has no RNG state, not exact stochastic continuation','selection':'test_set_selection; retain best so far','source_last_sha256':digest(source_last),'source_best_sha256':digest(source_best),'batch':8,'no_validation':True}
 cfg['continuation']=protocol
 atomic_json(OUT/'protocol.json',protocol);(OUT/'config.yaml').write_text(yaml.safe_dump(cfg,sort_keys=False))
 set_seed(42);model,report=build_variant(cfg)
 state=torch.load(source_last,map_location='cpu',weights_only=False);assert state['epoch']==499
 model.load_state_dict(state['model_state_dict'],strict=True)
 trainer=FastTrainer(cfg,model,FiniteFP32Loss(build_loss(cfg)),build_dataloader(cfg,'train'),None,build_dataloader(cfg,'test'),'continue600')
 trainer._set_stage(3)
 trainer.optimizer.load_state_dict(state['optimizer_state_dict'])
 trainer.scaler.load_state_dict(state['scaler_state_dict'])
 trainer.scheduler=None;trainer.mamba_warmup=None
 protocol['learning_rates']={g.get('name','other'):g['lr'] for g in trainer.optimizer.param_groups}
 atomic_json(OUT/'protocol.json',protocol)
 old=json.loads((SOURCE.parent.parent/'status.json').read_text());trainer.best_metric=old['best']['val_iou'];trainer.best_val_record=old['best']
 old['test_set_selection']=json.loads((SOURCE/'result.json').read_text())['test_set_selection']
 best=Path(trainer.dirs['checkpoints'])/'best_model.pth';shutil.copyfile(source_best,best)
 trainer.model.set_force_T_zero(False);set_seed(42)
 reference=[x for x in json.loads((SOURCE/'metrics_history.json').read_text()) if x['metric_label']=='test_set_selection' and x['epoch']==state['epoch']+1][-1]['metrics']
 baseline=trainer.measure('test')
 for key in ('iou','niou','pd','f1','fa_pixel','tp','fp','fn'):
  assert abs(baseline[key]-reference[key])<1e-7,(key,baseline[key],reference[key])
 print('FAST_EVAL_PARITY_PASSED',json.dumps(baseline),flush=True)
 atomic_json(OUT/'started.json',{'pid':__import__('os').getpid(),'protocol':protocol})
 atomic_json(OUT/'status.json',{'status':'running','epoch':state['epoch']+1,'end_epoch':600,'best':trainer.best_val_record})
 start=time.time()
 for epoch in range(state['epoch']+1,600):
  trainer.current_epoch=epoch;trainer.model.set_saliency_alpha(epoch)
  trainer._train_one_epoch(epoch,3)
  metric,det=trainer._evaluate_test(epoch,3)
  improved=metric>trainer.best_metric+1e-8
  if improved:
   trainer.best_metric=metric;trainer.best_val_record={'epoch':epoch+1,'stage':3,'mode':'test','val_iou':det['iou'],'val_niou':det['niou'],'val_pd':det['pd'],'val_fa':det['fa'],'threshold':det['threshold']}
   trainer._save_checkpoint(epoch,3,is_best=True,val_record=trainer.best_val_record)
  trainer._save_checkpoint(epoch,3,is_last=True)
  atomic_json(OUT/'status.json',{'status':'running','epoch':epoch+1,'end_epoch':600,'best':trainer.best_val_record})
 trainer.tb_logger.close()
 last_metrics=trainer.measure('test')
 selected=torch.load(best,map_location=trainer.device,weights_only=False);trainer.model.load_state_dict(selected['model_state_dict'],strict=True)
 trainer.model.set_force_T_zero(False);trainer.model.set_saliency_alpha_value(0)
 metrics=trainer.measure('test')
 result={'status':'completed','protocol':protocol,'best':trainer.best_val_record,'test_set_selection':metrics,'epoch600_test':last_metrics,'epoch500_test':reference,'previous_best':old['test_set_selection'],'delta_iou_pp':100*(metrics['iou']-old['test_set_selection']['iou']),'seconds':time.time()-start,'best_checkpoint_sha256':digest(best),'variant':report}
 atomic_json(OUT/'runs/continue600/result.json',result);atomic_json(OUT/'status.json',{'status':'completed','epoch':600,'best':trainer.best_val_record})
 print(json.dumps(result,indent=2),flush=True)
if __name__=='__main__':main()
