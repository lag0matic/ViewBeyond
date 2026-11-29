"""Weakly supervised squint control, separate from blink confidence."""
import json
from pathlib import Path
import numpy as np
from .common import config_hash


def eye_features(features,eye):
    x=np.asarray(features)
    return np.concatenate([x[:,eye*512:(eye+1)*512],x[:,1024+eye*384:1024+(eye+1)*384]],axis=1)


def predict(model,features):
    results=[]
    for eye in range(2):
        m=model['eyes'][eye];x=(eye_features(features,eye)-m['mean'])/m['scale']
        z=x@np.asarray(m['coefficient']).T+m['intercept'];z-=z.max(axis=1,keepdims=True)
        p=np.exp(z);p/=p.sum(axis=1,keepdims=True)
        results.append(p[:,m['classes'].index('partial')])
    return np.stack(results,axis=1)


class PartialLids:
    def __init__(self,folder,baseline):
        folder=Path(folder);p=json.loads((folder/'provenance.json').read_text())
        if config_hash(folder/'model.json')!=p['model_sha256'] or config_hash(Path(baseline)/'model.pt')!=p['baseline_checkpoint_sha256']:
            raise ValueError('Partial lid checkpoint mismatch')
        for name,digest in p['source_sha256'].items():
            if config_hash(Path(__file__).with_name(name))!=digest:raise ValueError('Partial lid feature source changed: '+name)
        self.model=json.loads((folder/'model.json').read_text())

    def predict(self,features):return predict(self.model,features)
