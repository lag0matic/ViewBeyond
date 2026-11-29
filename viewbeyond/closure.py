"""Binary closure gate on a frozen eye encoder, separate from blendshape openness."""
from __future__ import annotations
import json
from pathlib import Path
import numpy as np,torch
from .common import config_hash


def image_features(encoder,images):
    x=torch.as_tensor(images,dtype=torch.float32);batch=len(x);x=x.reshape(batch*2,1,128,128)
    x=(x-x.mean(dim=(2,3),keepdim=True))/x.std(dim=(2,3),keepdim=True,correction=0).clamp_min(.05)
    with torch.inference_mode():return encoder(x).reshape(batch,2,512).numpy()


def probability(model,x):
    normalized=(np.asarray(x)-model['mean'])/model['scale']
    logits=normalized@np.asarray(model['coefficient'])+model['intercept']
    return 1/(1+np.exp(-np.clip(logits,-60,60)))


def load_gate(folder,baseline):
    folder,baseline=Path(folder),Path(baseline);p=json.loads((folder/'provenance.json').read_text())
    if config_hash(baseline/'model.pt')!=p['baseline_checkpoint_sha256']:raise ValueError('Closure encoder checkpoint mismatch')
    if config_hash(folder/'model.json')!=p['gate_model_sha256']:raise ValueError('Closure gate model changed')
    if config_hash(Path(__file__))!=p['source_sha256']['closure.py']:raise ValueError('Closure feature implementation changed')
    return json.loads((folder/'model.json').read_text())
