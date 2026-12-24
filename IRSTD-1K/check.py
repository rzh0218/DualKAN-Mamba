from irstd_train import *
verify_splits()
cfg=yaml.safe_load((ROOT/'config.yaml').read_text())
cfg['data']['idx_dir'] = str(ROOT / 'splits/irstd')
cfg['data']['data_root'] = str((ROOT / cfg['data']['data_root']).resolve())
assert OUT==ROOT/'results'
assert cfg['train']['stage3']['epochs']==600 and cfg['train']['all_group_warmup']['epochs']==20
assert len(build_dataloader(cfg,'train').dataset)==800 and len(build_dataloader(cfg,'test').dataset)==201
crit=build_loss(cfg)
print(ROOT.name,crit.lambda_sparse,crit.seg_loss.criterion.iou_weight)
t=torch.rand(2,1,32,32,requires_grad=True)
b=torch.rand_like(t)
x=torch.rand_like(t)
y=(x>.98).float()
loss=crit({'T':t,'B':b,'pred':t/(t+b+1e-6)}, {'image':x,'mask':y},stage=3)
loss['loss'].backward()
assert torch.isfinite(t.grad).all()
if ROOT.name=='A3':assert torch.allclose(loss['loss_sparse'],(t/(t+b+crit.sparse_loss.eps))[y==0].mean())
