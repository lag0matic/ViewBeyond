"""Bilateral expression-intent proxies, not direct eyebrow measurements."""
import json
from pathlib import Path
import numpy as np
from .common import config_hash
from .closure import image_features
from .closure_features import appearance


def feature_batch(encoder,images):
    learned=image_features(encoder,images).reshape(len(images),-1)
    direct=appearance(images).reshape(len(images),-1)
    return np.concatenate([learned,direct],axis=1)


def labels(row,duration):
    if not row.get('active') or row.get('stimulus_age_seconds',1)>.1:return None
    routine,pose,local=row.get('routine'),row.get('pose'),row.get('segment_elapsed',0)
    minimum=1.6 if pose in ('neutral','neutral_expression') else (0.4 if routine=='gaze' else 2.7)
    if not minimum<=local<=duration-.3:return None
    if routine=='cross_intent':return (None if pose=='cross_intent' else 'neutral',int(pose=='cross_intent'))
    if routine=='social_brows':return ({'brow_lower_intent':'lower','brow_raise_intent':'raise'}.get(pose,'neutral'),0)
    if routine=='brows':return ({'lower':'lower','raise':'raise','neutral':'neutral'}.get(pose),0)
    if routine=='gaze':return ('neutral',0)
    if routine=='lids':return (None,0)
    return None


def infer(model,x):
    x=(np.asarray(x)-model['mean'])/model['scale']
    logits=x@np.asarray(model['brow']['coefficient']).T+model['brow']['intercept']
    logits-=logits.max(axis=1,keepdims=True);probs=np.exp(logits);probs/=probs.sum(axis=1,keepdims=True)
    cross=x@np.asarray(model['cross']['coefficient'])+model['cross']['intercept']
    cross=1/(1+np.exp(-np.clip(cross,-60,60)))
    return probs,cross


class IntentModel:
    def __init__(self,folder,baseline):
        folder,baseline=Path(folder),Path(baseline);p=json.loads((folder/'provenance.json').read_text())
        if config_hash(folder/'model.json')!=p['model_sha256'] or config_hash(baseline/'model.pt')!=p['baseline_checkpoint_sha256']:raise ValueError('Intent model/checkpoint mismatch')
        for name in ['intent.py','closure.py','closure_features.py']:
            if config_hash(Path(__file__).with_name(name))!=p['source_sha256'][name]:raise ValueError('Intent feature implementation changed')
        self.model=json.loads((folder/'model.json').read_text())

    def predict(self,encoder,images):
        brow,cross=infer(self.model,feature_batch(encoder,images))
        classes=self.model['brow']['classes']
        return [{'brow_raise':float(b[classes.index('raise')]),'brow_lower':float(b[classes.index('lower')]),
                 'cross_intent':float(c),'quality':'weakly supervised expression-intent proxy'} for b,c in zip(brow,cross)]
