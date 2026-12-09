"""Guided per-fit eye calibration."""
import numpy as np
from .cross_calibration import CrossCalibration
from .wide_eyes import PerFitWide
from .angular_cross import AngularCross
from .lid_range_calibration import BLINK_GUIDE, SQUINT_PROMPT, TONE_PROMPTS, StartupLids


class PreviewCalibration:
    continuous_convergence = False
    common_stages=[(0,8,'neutral','Relax your face and look ahead.'),
            (8,14.5,'gaze','Look around normally.'),
            (14.5,21,'brows','Lower your brows.'),
            (21,27,'squint',SQUINT_PROMPT), (27,30.5,'lid_rest','Relax. Look ahead.'),
            (30.5,36.5,'blink_guide',BLINK_GUIDE), (36.5,39,'blink_1',TONE_PROMPTS[0]),
            (39,41.5,'blink_2',TONE_PROMPTS[1]), (41.5,48,'wide','Widen your eyes and hold.')]
    bigscreen_stages = common_stages + [(48,52.5,'recovery','Relax. Look ahead.')]
    stages = common_stages + [(48,54.5,'cross','Cross your eyes now, and hold.'),
                              (54.5,59,'recovery','Relax. Look ahead.')]

    def __init__(self,scale,cross_reference='existing',wide_reference='strict',continuous_convergence=False):
        if cross_reference not in ['existing','directional'] or wide_reference not in ['strict','gap']:raise ValueError('Unknown calibration variant')
        self.cross=AngularCross(scale) if cross_reference=='directional' else CrossCalibration(scale)
        self.shadow_cross_kind='existing' if cross_reference=='directional' else 'directional'
        self.shadow_cross=CrossCalibration(scale) if cross_reference=='directional' else AngularCross(scale)
        self.shadow_cross_accepted=False;self.shadow_cross_reason=None
        self.wide=PerFitWide(scale,adaptive=wide_reference=='gap',relaxation_fallback=continuous_convergence)
        self.wide_samples=[]
        self.neutral=[];self.ordinary=[];self.positive=[];self.recovery=[]
        self.complete=False;self.accepted=False;self.reason=None
        self.continuous_convergence = continuous_convergence
        self.lid_references = {}
        if continuous_convergence:
            self.stages = self.bigscreen_stages
            self.startup_lids = StartupLids()

    def update(self,elapsed,features,active=True,closure=None):
        stage=None if self.complete else next((s for s in self.stages if s[0]<=elapsed<s[1]),None)
        if stage:
            start,end,name,prompt=stage
            settle = {'neutral':2.7,'squint':3.3,'blink_1':0.,'blink_2':0.}.get(name,2.)
            margin = .15 if self.continuous_convergence else .3
            if active and elapsed>=start+settle and elapsed<=end-margin:
                if self.continuous_convergence and closure is not None:
                    self.startup_lids.collect(name,elapsed-start,closure)
                group={'neutral':self.neutral,'gaze':self.ordinary,'brows':self.ordinary,
                       'squint':self.ordinary,'blink_1':self.ordinary,'blink_2':self.ordinary,
                       'wide':self.wide_samples,'cross':self.positive,'recovery':self.recovery}.get(name)
                if group is not None:group.append(features[0].copy())
            return name,prompt
        if not self.complete:
            self.complete=True
            if self.continuous_convergence:
                self.lid_references = self.startup_lids.result()
            try:
                if not self.continuous_convergence:
                    self.cross.fit(self.neutral,self.positive,self.ordinary+self.wide_samples)
                    if len(self.recovery)<5 or np.max(self.cross.predict(self.recovery))>=.55:
                        raise ValueError('Cross score stayed high after relaxation')
                    self.accepted=True
            except ValueError as error:
                self.reason=str(error);self.cross.direction=None
            # Diagnostic comparison only; shadow scores never drive the avatar.
            try:
                if not self.continuous_convergence:
                    self.shadow_cross.fit(self.neutral,self.positive,self.ordinary+self.wide_samples)
                    if len(self.recovery)<5 or np.max(self.shadow_cross.predict(self.recovery))>=.55:
                        raise ValueError('Shadow score stayed high after relaxation')
                    self.shadow_cross_accepted=True
            except ValueError as error:
                self.shadow_cross_reason=str(error);self.shadow_cross.direction=None
            self.wide.fit(self.neutral,self.wide_samples,self.ordinary+self.positive,self.recovery)
            # Only the fitted references are used by subsequent tracking or fit persistence.
            for samples in (self.neutral,self.ordinary,self.positive,self.recovery,self.wide_samples):
                samples.clear()
            if self.continuous_convergence:
                self.startup_lids.samples.clear()
        if self.accepted and all(self.wide.accepted):
            prompt='Ready. Try gaze, squints, brows, widening and deliberate crossing.'
        else:
            prompt='Eye tracking is ready. Gaze, blinks and brows are live.'
            if not self.continuous_convergence and not self.accepted:prompt+=' Crossing is unavailable because its reference was not accepted.'
            missing=[eye for eye,accepted in zip(['left','right'],self.wide.accepted) if not accepted]
            if missing:prompt+=' Widening is unavailable for the '+(' and '.join(missing))+' eye'+('s.' if len(missing)>1 else '.')
        return 'live',prompt
