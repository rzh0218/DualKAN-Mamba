"""Explicit epoch-based all-group warmup followed by grouped cosine decay."""
import math

class AllGroupWarmupCosine:
    def __init__(self,optimizer,cfg,total_epochs=200,warmup_epochs=10,start_factor=.1):
        if not 1<warmup_epochs<total_epochs: raise ValueError('Invalid warmup duration')
        if not 0<start_factor<=1: raise ValueError('Invalid warmup factor')
        self.optimizer=optimizer;self.total_epochs=total_epochs;self.warmup_epochs=warmup_epochs;self.start_factor=start_factor
        self.base_lrs=[g['lr'] for g in optimizer.param_groups]
        self.names=[g.get('name','other') for g in optimizer.param_groups]
        keys={'encoder':'lr_min_encoder','target_branch':'lr_min_target','bg_branch':'lr_min_bg','mamba':'lr_min_mamba','other':'lr_min'}
        self.min_lrs=[cfg.get(keys[n],cfg.get('lr_min',1e-6)) for n in self.names]
        if any(low>high for low,high in zip(self.min_lrs,self.base_lrs)): raise ValueError('Floor exceeds peak LR')
        self.last_epoch=0  # Number of completed epochs; initial LR is used in epoch1.
        self._apply()
    def _apply(self):
        i=min(self.last_epoch,self.total_epochs-1)
        if i<self.warmup_epochs:
            factor=self.start_factor+(1-self.start_factor)*i/(self.warmup_epochs-1)
            lrs=[lr*factor for lr in self.base_lrs]
        else:
            progress=(i-self.warmup_epochs+1)/(self.total_epochs-self.warmup_epochs)
            factor=.5*(1+math.cos(math.pi*progress))
            lrs=[low+(high-low)*factor for low,high in zip(self.min_lrs,self.base_lrs)]
        for g,lr in zip(self.optimizer.param_groups,lrs): g['lr']=lr
    def step(self): self.last_epoch+=1;self._apply()
    def get_last_lr(self): return [g['lr'] for g in self.optimizer.param_groups]
    def state_dict(self):
        return {k:getattr(self,k) for k in ('last_epoch','total_epochs','warmup_epochs','start_factor','base_lrs','min_lrs','names')}
    def load_state_dict(self,state):
        if state['names']!=self.names: raise ValueError('Optimizer group names/order changed')
        for k,v in state.items(): setattr(self,k,v)
        self._apply()

class AllGroupWarmupConstant:
    """Epoch1-20:0.1x->1x; epoch21-300: fixed peak LR, no low-LR tail."""
    def __init__(self,optimizer,total_epochs=300,warmup_epochs=20,start_factor=.1):
        if not 1<warmup_epochs<total_epochs:raise ValueError('Invalid warmup')
        self.optimizer=optimizer;self.total_epochs=total_epochs;self.warmup_epochs=warmup_epochs;self.start_factor=start_factor
        self.base_lrs=[g['lr'] for g in optimizer.param_groups];self.names=[g.get('name','other') for g in optimizer.param_groups];self.last_epoch=0;self._apply()
    def _apply(self):
        factor=1. if self.last_epoch>=self.warmup_epochs-1 else self.start_factor+(1-self.start_factor)*self.last_epoch/(self.warmup_epochs-1)
        for g,lr in zip(self.optimizer.param_groups,self.base_lrs):g['lr']=lr*factor
    def step(self):self.last_epoch+=1;self._apply()
    def get_last_lr(self):return [g['lr'] for g in self.optimizer.param_groups]
    def state_dict(self):return {k:getattr(self,k) for k in ('last_epoch','total_epochs','warmup_epochs','start_factor','base_lrs','names')}
    def load_state_dict(self,state):
        if state['names']!=self.names:raise ValueError('Group mismatch')
        for k,v in state.items():setattr(self,k,v)
        self._apply()
