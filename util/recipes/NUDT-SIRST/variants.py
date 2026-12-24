"""SIRST scanner-only controls. All other baseline modules stay untouched."""
import math
import torch
from torch import nn
from src.models.dual_kan import DualKANDetector
from src.models.layers.mamba_scan import _DIRECTIONS


def nparams(m): return sum(p.numel() for p in m.parameters())

class ScannerControl(nn.Module):
    @property
    def mamba3(self): return self

class Bypass(ScannerControl):
    backend='identity'
    def forward(self,x): return x

class PointwiseMLP(ScannerControl):
    backend='pointwise_mlp'
    def __init__(self,c,budget):
        super().__init__();h=max(1,round((budget-c)/(2*c+1)))
        self.net=nn.Sequential(nn.Conv2d(c,h,1),nn.GELU(),nn.Conv2d(h,c,1))
    def forward(self,x): return self.net(x)

class OrdinaryConv(ScannerControl):
    backend='ordinary_3x3_conv'
    def __init__(self,c,budget):
        super().__init__();h=max(1,round((budget-c)/(10*c+1)))
        self.net=nn.Sequential(nn.Conv2d(c,h,3,padding=1,dilation=1),nn.GELU(),nn.Conv2d(h,c,1))
    def forward(self,x): return self.net(x)

class SelfAttention(ScannerControl):
    backend='global_self_attention'
    def __init__(self,c,budget):
        super().__init__();assert c%4==0
        self.norm1=nn.LayerNorm(c);self.attn=nn.MultiheadAttention(c,4,dropout=0.0,batch_first=True)
        self.norm2=nn.LayerNorm(c)
        fixed=nparams(self)
        h=max(1,round((budget-fixed-c)/(2*c+1)))
        self.ffn=nn.Sequential(nn.Linear(c,h),nn.GELU(),nn.Linear(h,c))
    @staticmethod
    def position(h,w,c,device,dtype):
        # Deterministic 2D sine/cosine positions, no learned parameters.
        q=c//4;freq=torch.exp(-math.log(10000)*torch.arange(q,device=device,dtype=torch.float32)/q)
        yy,xx=torch.meshgrid(torch.arange(h,device=device),torch.arange(w,device=device),indexing='ij')
        y=yy.reshape(-1,1)*freq;x=xx.reshape(-1,1)*freq
        return torch.cat((x.sin(),x.cos(),y.sin(),y.cos()),dim=-1).to(dtype)[None]
    def forward(self,x):
        b,c,h,w=x.shape;t=x.flatten(2).transpose(1,2)
        z=self.norm1(t);pos=self.position(h,w,c,x.device,z.dtype)
        a,_=self.attn(z+pos,z+pos,z,need_weights=False)
        t=t+a;t=t+self.ffn(self.norm2(t))
        return t.transpose(1,2).reshape(b,c,h,w)


class MeanScan(nn.Module):
    def __init__(self,scan):
        super().__init__();self.scan=scan;self.backend=scan.backend
    def forward(self,x): return self.scan(x)/len(self.scan.directions)

class ResidualMixer(nn.Module):
    def __init__(self,mixer,c):
        super().__init__();self.mixer=mixer
        self.norm_in=nn.LayerNorm(c);self.norm_out=nn.LayerNorm(c)
        self.alpha=nn.Parameter(torch.full((1,c,1,1),0.1))
        self.backend='gated_residual'
    @staticmethod
    def norm(x,layer): return layer(x.permute(0,2,3,1)).permute(0,3,1,2).contiguous()
    def forward(self,x):
        z=self.mixer(self.norm(x,self.norm_in))
        return x+self.alpha*self.norm(z,self.norm_out)

def build_variant(cfg):
    model=DualKANDetector(cfg);g=cfg['ablation'].get('model_variant',cfg['ablation']['group']);before=nparams(model)
    old=model.bg_branch.mamba;budget=nparams(old);c=model.bg_branch.mid_channels
    if g=='M1': replacement=MeanScan(old)
    elif g=='M2': replacement=ResidualMixer(MeanScan(old),c)
    elif g=='M3': replacement=ResidualMixer(PointwiseMLP(c,budget),c)
    else: raise ValueError(g)
    model.bg_branch.mamba=replacement;after=nparams(replacement)
    if g=='M1': assert after==budget
    if abs(after-budget)/budget>.05: raise ValueError('Parameter mismatch')
    return model,{'parameters':nparams(model),'original_parameters':before,
        'changes':[{'module':'bg_branch.mamba','before':budget,'after':after}],
        'mask_alpha_max':model.bg_branch.saliency.alpha_max,
        'lambda_decouple':cfg['loss']['lambda_decouple'],
        'alpha_init':0.1 if g in ('M2','M3') else None}
