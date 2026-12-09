"""Practical expression prototype: absolute brow cues, neutral-centered crossing."""
import json
from pathlib import Path

import numpy as np
from .intent import IntentModel,infer
from .intent_centered import CenteredIntentModel
from .closure_features import appearance


class ExpressionRuntime:
    def __init__(self,baseline,brow_model,cross_model):
        self.brows=IntentModel(brow_model,baseline);self.cross=CenteredIntentModel(cross_model,baseline)
        # JSON models contain lists. Prepare the constant arrays once for infer().
        for model in (self.brows.model, self.cross.model):
            for key in ('mean', 'scale'):
                model[key] = np.asarray(model[key])
            for head in (model['brow'], model['cross']):
                for key in ('coefficient', 'intercept'):
                    head[key] = np.asarray(head[key])
        self.reference=None
        self.brow_lower_candidate = None

    def load_brow_lower_candidate(self, path):
        model = json.loads(Path(path).read_text(encoding='utf-8'))
        mean, scale, weights = (np.asarray(model[key], dtype=float)
                                for key in ('mean', 'scale', 'coefficient'))
        width = len(self.brows.model['mean'])
        intercept = float(model['intercept'])
        if (any(array.shape != (width,) or not np.isfinite(array).all()
                for array in (mean, scale, weights))
                or not np.isfinite(intercept) or np.any(scale <= 0.)):
            raise ValueError('Brow-lower candidate has invalid coefficients.')
        self.brow_lower_candidate = mean, scale, weights, intercept

    def predict_brow_lower_candidate(self, features):
        mean, scale, weights, intercept = self.brow_lower_candidate
        logits = ((features - mean) / scale) @ weights + intercept
        return 1. / (1. + np.exp(-np.clip(logits, -60., 60.)))

    @staticmethod
    def features(images,encoded):
        return np.concatenate([np.asarray(encoded).reshape(len(images),-1),appearance(images).reshape(len(images),-1)],axis=1)

    def calibrate(self,feature_samples):
        self.reference=np.median(np.asarray(feature_samples),axis=0)

    def predict_features(self,features):
        b,_=infer(self.brows.model,features);classes=self.brows.model['brow']['classes']
        if self.reference is None:c=np.zeros(len(features))
        else:_,c=infer(self.cross.model,features-self.reference)
        return [{'brow_raise':float(p[classes.index('raise')]),'brow_lower':float(p[classes.index('lower')]),
                 'cross_intent':float(q),'cross_calibrated':self.reference is not None} for p,q in zip(b,c)]
