"""Opt-in frozen closure + measured-gap runtime. Never opens a device."""
import json
import copy
from pathlib import Path

import numpy as np
import onnxruntime as ort

from .aperture_gap import ApertureGap
from .common import config_hash


def candidate_control_profile(existing):
    from .control_filters import defaults
    config=copy.deepcopy(existing)
    fresh=defaults()
    for channel in ('closure_left','closure_right','squint_left','squint_right'):
        config['channels'][channel]=fresh['channels'][channel]
    return config


def gaze_thresholds(thresholds):
    result={}
    for eye in ('left','right'):
        threshold=thresholds[eye]
        low=max(0.,1-float(threshold))
        result[eye]={'close_threshold':low,'reopen_threshold':float(np.nextafter(low,1.))}
    return result


def checked_thresholds(values):
    if set(values)!=set(('left','right')):
        raise ValueError('Candidate needs exactly two eye thresholds')
    for value in values.values():
        if isinstance(value,bool) or not np.isfinite(value) or not (0<value<=1 or value==1.000001):
            raise ValueError('Invalid candidate threshold')
    return {eye:float(value) for eye,value in values.items()}


class GapReference:
    """Freeze a neutral apparent-gap reference; never learn from held expressions."""
    def __init__(self):
        self.reset()

    def reset(self):
        self.samples=[[],[]]
        self.reference=[None,None]
        self.finished=False

    def update(self,elapsed,gaps,scores,thresholds,active=True):
        if active and not self.finished and 2.7<=elapsed<=7.7:
            for i,eye in enumerate(('left','right')):
                if scores[i]<thresholds[eye] and np.isfinite(gaps[i]) and gaps[i]>=10:
                    self.samples[i].append(float(gaps[i]))
        if elapsed>7.7 and not self.finished:
            self.reference=[float(np.median(values)) if len(values)>=20 else None for values in self.samples]
            self.finished=True
        return np.array([0. if ref is None else float(np.clip((1-float(gaps[i])/ref)/.65,0,1))
                         for i,ref in enumerate(self.reference)],np.float32)


class AcquisitionLids:
    def __init__(self,candidate,gap_model):
        candidate=Path(candidate)
        provenance=json.loads((candidate/'provenance.json').read_text())
        export=json.loads((candidate/'export-verification.json').read_text())
        if config_hash(candidate/'frozen-selection.json')!=provenance['frozen_selection_sha256']:
            raise ValueError('Frozen lid operating points changed')
        if config_hash(candidate/'lid-candidate.onnx')!=export['onnx_sha256']:
            raise ValueError('Frozen lid ONNX changed')
        self.thresholds=checked_thresholds(json.loads((candidate/'frozen-selection.json').read_text())['closure_thresholds'])
        options=ort.SessionOptions();options.intra_op_num_threads=2;options.inter_op_num_threads=1
        self.runtime=ort.InferenceSession(str(candidate/'lid-candidate.onnx'),sess_options=options,providers=['CPUExecutionProvider'])
        self.gaps=ApertureGap(gap_model)
        self.neutral=GapReference()

    def predict_closed(self,images):
        logits,_=self.runtime.run(None,{'eyes':np.asarray(images,np.float32)})
        scores=1/(1+np.exp(-logits[0]))
        for i,eye in enumerate(('left','right')):
            if self.thresholds[eye]>1:scores[i]=0.
        return scores

    def partial(self,images,elapsed,scores,active):
        gaps=self.gaps.predict(images)[0]
        squint=self.neutral.update(elapsed,gaps,scores,self.thresholds,active)
        return gaps,squint
