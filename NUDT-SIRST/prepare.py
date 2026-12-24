"""Generate the NUDT-SIRST training config. No model import and no training side effects."""
import argparse, copy, json
from pathlib import Path
import yaml
from common import ROOT,GROUPS,atomic_json,verify_splits,code_hash,digest


def prepare(output, mask_policy, sirst_root=None, irstd_root=None):
    splits=verify_splits(); output=Path(output).resolve()
    base=yaml.safe_load((ROOT/'config.yaml').read_text())
    entries=[]
    for ds,groups in GROUPS.items():
        for group in groups:
            cfg=copy.deepcopy(base)
            cfg['project'].update(seed=42,output_dir=str(output/'runs'),num_workers=4)
            data=cfg['data']; data.update(use_val=False,train_split='train',val_split='val',test_split='test',idx_dir=str(ROOT/'splits'/ds),batch_size=8)
            data.update(data_root=str((ROOT/cfg['data']['data_root']).resolve()),img_subdir='images',mask_subdir='masks',mask_suffix='')
            # baseline-off preserves today's architecture; B4 explicitly enables masking.
            alpha=0.0 if mask_policy=='baseline-off' else 2.0
            if group=='B4': alpha=2.0 if mask_policy=='baseline-off' else 0.0
            cfg['model']['bg_branch']['mamba']['saliency_alpha_max']=alpha
            if group=='B5': cfg['loss']['lambda_decouple']=0.0
            cfg['train'].update(eval_on_test=True,eval_on_test_from_epoch=100,final_eval=False,eval_interval=1,val_smooth_window=1)
            cfg['eval'].update(metric_grid_size=512,inference_precision='FP32')
            cfg['train']['stage1']['epochs']=0
            cfg['train']['stage2']['epochs']=0
            cfg['train']['stage3']['epochs']=300
            cfg['ablation']={'training_protocol':'single_stage_joint300_warmup20_cosine280','dataset':ds,'group':group,'mask_policy':mask_policy,'seed':42,'selection':'test_set_selection','evaluation_precision':'FP32','split_manifest':splits[ds]}
            cfg['ablation']['model_variant']='M1'
            if group=='S1':
                cfg['train']['lr_min_target']=1e-6
                cfg['ablation']['treatment']='target_lr_floor_only_1e-6'
            elif group=='W20B8C':
                cfg['train']['all_group_warmup']={'enabled':True,'epochs':20,'start_factor':0.1,'after':'cosine'}
                cfg['train']['mamba_warmup_epochs']=0
                cfg['train']['cosine_schedule']=True
                cfg['ablation']['treatment']='all_group_warmup20_then_cosine280_batch8'
            else: raise ValueError(group)
            name=f'{ds}_{group}_seed42'; path=output/'configs'/(name+'.yaml'); path.parent.mkdir(parents=True,exist_ok=True)
            path.write_text(yaml.safe_dump(cfg,sort_keys=False,allow_unicode=True))
            entries.append({'id':name,'dataset':ds,'group':group,'config':str(path),'config_sha256':digest(path)})
    manifest={'schema':1,'code_sha256':code_hash(),'mask_policy':mask_policy,'selection':'test_set_selection','epochs':300,'entries':entries}
    atomic_json(output/'manifest.json',manifest)
    return manifest

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--output',required=True);p.add_argument('--mask-policy',choices=['baseline-off','baseline-on'],required=True)
    p.add_argument('--sirst-root');p.add_argument('--irstd-root');a=p.parse_args()
    print(json.dumps(prepare(a.output,a.mask_policy,a.sirst_root,a.irstd_root),indent=2))
