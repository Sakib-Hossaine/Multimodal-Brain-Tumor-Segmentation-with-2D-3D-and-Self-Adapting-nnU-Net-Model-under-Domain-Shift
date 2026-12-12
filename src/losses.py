import torch
from torch import nn
class SoftDiceLoss(nn.Module):
    def __init__(self,smooth=1.0): super().__init__(); self.smooth=smooth
    def forward(self,logits,target,valid_mask=None):
        p=torch.sigmoid(logits).float(); t=target.float()
        if valid_mask is not None:
            v=valid_mask.float(); p=p*v; t=t*v
        dims=tuple(range(1,p.ndim)); inter=(p*t).sum(dims); den=p.sum(dims)+t.sum(dims)
        return (1-(2*inter+self.smooth)/(den+self.smooth)).mean()
class BCEWithLogitsLoss(nn.Module):
    """Stable binary cross entropy wrapper with optional positive class weight."""
    def __init__(self,pos_weight=None):
        super().__init__(); self.register_buffer('pos_weight',None if pos_weight is None else torch.as_tensor(pos_weight,dtype=torch.float32))
    def forward(self,logits,target,valid_mask=None):
        pw=self.pos_weight.to(logits.device) if self.pos_weight is not None else None
        loss=nn.functional.binary_cross_entropy_with_logits(logits.float(),target.float(),pos_weight=pw,reduction='none')
        if valid_mask is None: return loss.mean()
        valid=valid_mask.float()
        return (loss*valid).sum()/valid.sum().clamp_min(1.)
class BCEDiceLoss(nn.Module):
    def __init__(self,bce_weight=1.,dice_weight=1.,smooth=1.,pos_weight=None): super().__init__(); self.bce=BCEWithLogitsLoss(pos_weight);self.dice=SoftDiceLoss(smooth);self.bw=bce_weight;self.dw=dice_weight
    def forward(self,logits,target,valid_mask=None): return self.bw*self.bce(logits.float(),target.float(),valid_mask)+self.dw*self.dice(logits,target,valid_mask)
