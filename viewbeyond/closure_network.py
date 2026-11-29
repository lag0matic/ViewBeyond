"""Small independent-eye closure network with its own learned image features."""
import json
from pathlib import Path
import numpy as np,torch
from torch import nn
from .common import config_hash


class ClosureNet(nn.Module):
    def __init__(self):
        super().__init__();layers=[]
        for a,b in [(1,8),(8,16),(16,24),(24,32)]:layers.extend([nn.Conv2d(a,b,3,2,1),nn.GroupNorm(4,b),nn.ReLU()])
        self.encoder=nn.Sequential(*layers,nn.AdaptiveAvgPool2d((4,4)),nn.Flatten(),nn.Dropout(.1))
        self.heads=nn.ModuleList([nn.Linear(512,1),nn.Linear(512,1)])

    def forward(self,images):
        batch=len(images);x=images.reshape(batch*2,1,128,128)
        x=(x-x.mean((2,3),keepdim=True))/x.std((2,3),keepdim=True,correction=0).clamp_min(.05)
        features=self.encoder(x).reshape(batch,2,512)
        return torch.cat([head(features[:,j]) for j,head in enumerate(self.heads)],dim=1)


def load_network(folder):
    folder=Path(folder);p=json.loads((folder/'provenance.json').read_text())
    if config_hash(folder/'network.pt')!=p['network_sha256']:raise ValueError('Closure network checkpoint changed')
    if config_hash(Path(__file__))!=p['source_sha256']['closure_network.py']:raise ValueError('Closure network implementation changed')
    model=ClosureNet();model.load_state_dict(torch.load(folder/'network.pt',map_location='cpu',weights_only=True));model.eval();return model
