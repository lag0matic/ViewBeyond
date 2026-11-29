"""Independent anatomical closure estimates and separate bilateral wink intent."""
import json
from pathlib import Path
import numpy as np
from .common import config_hash
from .partial_lids import eye_features


def probability(model,x):
    z=((np.asarray(x)-model['mean'])/model['scale'])@np.asarray(model['coefficient'])+model['intercept']
    return 1/(1+np.exp(-np.clip(z,-60,60)))


def predict(model,features):
    closed=np.stack([probability(m,eye_features(features,e)) for e,m in enumerate(model['closed'])],axis=1)
    m=model['intent'];x=(np.asarray(features)-m['mean'])/m['scale']
    z=x@np.asarray(m['coefficient']).T+m['intercept'];z-=z.max(axis=1,keepdims=True)
    p=np.exp(z);p/=p.sum(axis=1,keepdims=True)
    return closed,[dict(zip(m['classes'],r.tolist())) for r in p]


class LidExpressions:
    def __init__(self,folder,baseline):
        folder=Path(folder);p=json.loads((folder/'provenance.json').read_text())
        if config_hash(folder/'model.json')!=p['model_sha256'] or config_hash(Path(baseline)/'model.pt')!=p['baseline_checkpoint_sha256']:
            raise ValueError('Lid expression checkpoint mismatch')
        for name,digest in p['source_sha256'].items():
            if config_hash(Path(__file__).with_name(name))!=digest:raise ValueError('Lid expression feature source changed: '+name)
        self.model=json.loads((folder/'model.json').read_text())

    def predict(self,features):return predict(self.model,features)
