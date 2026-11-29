"""Small independent-eye baseline; unsupported brow outputs are not predicted."""
from __future__ import annotations
import torch
from torch import nn


class EyeBaseline(nn.Module):
    def __init__(self):
        super().__init__()
        layers=[]
        for before,after in [(1,8),(8,16),(16,24),(24,32)]:
            layers += [nn.Conv2d(before,after,3,stride=2,padding=1),nn.GroupNorm(4,after),nn.ReLU()]
        self.encoder=nn.Sequential(*layers,nn.AdaptiveAvgPool2d((4,4)),nn.Flatten())
        self.heads=nn.ModuleList([nn.Sequential(nn.Linear(512,64),nn.ReLU(),nn.Dropout(.1),nn.Linear(64,4)) for _ in range(2)])

    def forward(self,images):
        batch=images.shape[0]
        eyes=images.reshape(batch*2,1,128,128)
        eyes=(eyes-eyes.mean(dim=(2,3),keepdim=True))/eyes.std(dim=(2,3),keepdim=True,correction=0).clamp_min(.05)
        features=self.encoder(eyes).reshape(batch,2,512)
        eyes=[]
        for eye in range(2):
            raw=self.heads[eye](features[:,eye])
            eyes.append(torch.cat([torch.tanh(raw[:,:2])*30,torch.sigmoid(raw[:,2:])],dim=1))
        left,right=eyes
        return torch.stack([left[:,0],left[:,1],right[:,0],right[:,1],left[:,2],right[:,2],left[:,3],right[:,3]],dim=1)


def masked_loss(prediction,labels,mask,weights):
    """Equal active-output contribution; unknown labels have zero gradient."""
    scale=prediction.new_tensor([30,30,30,30,1,1,1,1])
    error=nn.functional.smooth_l1_loss(prediction/scale,labels[:,:8]/scale,reduction='none',beta=.05)
    effective=weights[:,:8]*mask[:,:8]
    totals=effective.sum(0)
    per_output=(error*effective).sum(0)/totals.clamp_min(1e-8)
    active=totals>0
    return (per_output*active).sum()/active.sum().clamp_min(1)
