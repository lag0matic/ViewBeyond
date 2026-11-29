"""Expression proxies with an explicit per-wearing neutral reference."""
from pathlib import Path
import json,numpy as np
from .intent import IntentModel,feature_batch,infer
from .common import config_hash


class CenteredIntentModel(IntentModel):
    def __init__(self,folder,baseline):
        super().__init__(folder,baseline);p=json.loads((Path(folder)/'provenance.json').read_text())
        if config_hash(Path(__file__))!=p['source_sha256']['intent_centered.py']:raise ValueError('Centered intent implementation changed')
        if self.model.get('model_type')!='neutral-centered':raise ValueError('Expected a centered intent model')
        self.reference=None

    def calibrate(self,encoder,images):
        self.reference=np.median(feature_batch(encoder,images),axis=0)

    def predict(self,encoder,images):
        if self.reference is None:return [{'brow_raise':0.,'brow_lower':0.,'cross_intent':0.,'quality':'awaiting neutral-face calibration'} for _ in images]
        brow,cross=infer(self.model,feature_batch(encoder,images)-self.reference);classes=self.model['brow']['classes']
        return [{'brow_raise':float(b[classes.index('raise')]),'brow_lower':float(b[classes.index('lower')]),'cross_intent':float(c),'quality':'neutral-calibrated expression-intent proxy'} for b,c in zip(brow,cross)]
