"""Independent-eye gaze holding with explicit stale/unavailable states."""
from __future__ import annotations
from dataclasses import dataclass
import math
import numpy as np


@dataclass
class EyeState:
    gaze: object = None
    closed: object = None
    reacquiring: bool = True
    accepted_time: object = None


class GazeController:
    def __init__(self,close_threshold=.25,reopen_threshold=.75,maximum_gap_seconds=.2,smoothing_seconds=0.,eye_thresholds=None):
        if not 0<=close_threshold<reopen_threshold<=1 or maximum_gap_seconds<=0 or smoothing_seconds<0:
            raise ValueError('Invalid gaze controller settings')
        self.low,self.high=close_threshold,reopen_threshold
        self.thresholds=eye_thresholds or {}
        for item in self.thresholds.values():
            if not 0<=item['close_threshold']<item['reopen_threshold']<=1:raise ValueError('Invalid eye-specific thresholds')
        self.gap,self.tau=maximum_gap_seconds,smoothing_seconds
        self.eyes={e:EyeState() for e in ('left','right')};self.time=None

    def update(self,timestamp,observations,active=True):
        if not math.isfinite(timestamp) or (self.time is not None and timestamp<=self.time):
            raise ValueError('Timestamps must be finite and strictly increasing')
        dt=None if self.time is None else timestamp-self.time
        if not active or (dt is not None and dt>self.gap):self.eyes={e:EyeState() for e in self.eyes}
        self.time=timestamp;result={}
        for eye,state in self.eyes.items():
            item=observations[eye];p=item.get('openness');g=item.get('gaze');source=item.get('source')
            if not active:status='inactive'
            elif p is None or not math.isfinite(p) or not 0<=p<=1:status='held_visibility_unknown'
            else:
                low=self.thresholds.get(eye,{}).get('close_threshold',self.low)
                high=self.thresholds.get(eye,{}).get('reopen_threshold',self.high)
                if p<=low:state.closed=True;state.reacquiring=True
                elif p>=high:state.closed=False
                if state.closed is True:status='held_closed'
                elif state.closed is None:status='held_visibility_unknown'
                elif g is None or len(g)!=2 or not np.isfinite(g).all() or np.any(np.abs(g)>=45):status='held_invalid_gaze'
                elif state.reacquiring and source!='geometry':status='held_reacquiring'
                else:
                    new=np.asarray(g,float)
                    if self.tau and state.gaze is not None and dt is not None:
                        new=state.gaze+(1-math.exp(-dt/self.tau))*(new-state.gaze)
                    state.gaze=new;state.accepted_time=timestamp;state.reacquiring=False
                    status='tracking_geometry' if source=='geometry' else 'tracking_fallback'
            result[eye]={'gaze':None if state.gaze is None else state.gaze.tolist(),
                         'state':status,'fresh':status.startswith('tracking_'),
                         'age_seconds':None if state.accepted_time is None else timestamp-state.accepted_time}
        return result
