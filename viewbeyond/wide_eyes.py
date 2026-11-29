"""Independent per-eye widening cue; not inferred from brow motion."""
import json
from pathlib import Path
import numpy as np
from .common import config_hash
from .partial_lids import eye_features
from .cross_calibration import CrossCalibration


class PerFitWide:
    """Two independent references, rejected separately if poses overlap."""
    def __init__(self,scale,adaptive=False,relaxation_fallback=False):
        self.eyes=[CrossCalibration(eye_features(np.asarray(scale)[None],e)[0]) for e in range(2)]
        self.accepted=[False,False];self.reasons=[None,None]
        self.adaptive=adaptive;self.offset=[0.,0.];self.span=[1.,1.]
        self.relaxation_fallback=relaxation_fallback

    @staticmethod
    def separation(positive_low,ordinary_high,recovery_high):
        ceiling=max(ordinary_high,recovery_high)
        span=positive_low-ceiling
        if not np.isfinite([positive_low,ceiling,span]).all() or positive_low<.75 or span<.15:
            raise ValueError('Widening reference does not separate widening from ordinary movements')
        return ceiling,span

    def fit(self,neutral,positive,negative,recovery):
        for e,model in enumerate(self.eyes):
            self.accepted[e]=False;self.reasons[e]=None;self.offset[e]=0.;self.span[e]=1.
            try:
                groups=[eye_features(np.asarray(a),e) for a in [neutral,positive,negative]]
                if any(a.ndim!=2 or len(a)<5 or not np.isfinite(a).all() for a in groups):
                    raise ValueError('Widening reference needs neutral, wide and ordinary samples')
                # Include missed hard negatives instead of allowing a long gaze
                # block to crowd short brow/lid examples out of the fit.
                pool=np.concatenate([groups[0],groups[2]])
                pos=groups[1][np.linspace(0,len(groups[1])-1,min(32,len(groups[1]))).astype(int)]
                selected=np.linspace(0,len(pool)-1,min(128,len(pool))).astype(int)
                model.reference=(np.mean(pos,axis=0)+np.mean(pool,axis=0))/2
                for _ in range(4):
                    neg=pool[selected];x=(np.concatenate([neg,pos])-model.reference)/model.scale
                    y=np.r_[-np.ones(len(neg)),np.ones(len(pos))]
                    w=np.sqrt(np.r_[np.full(len(neg),len(x)/(2*len(neg))),np.full(len(pos),len(x)/(2*len(pos)))])
                    a=x*w[:,None];model.direction=a.T@np.linalg.solve(a@a.T+100*np.eye(len(x)),y*w)
                    hard=np.argsort(model.predict(pool))[-32:]
                    selected=np.unique(np.r_[selected,hard])
                model.quality={'positive_lower_quartile':float(np.quantile(model.predict(groups[1]),.25)),
                               'ordinary_maximum':float(np.max(model.predict(pool)))}
                if len(recovery)<5:raise ValueError('Widening reference needs relaxation samples')
                recovery_high=float(np.max(model.predict(eye_features(np.asarray(recovery),e))))
                if not np.isfinite(recovery_high):raise ValueError('Finite relaxation samples required')
                model.quality['recovery_maximum']=recovery_high
                ordinary_separated=(model.quality['positive_lower_quartile']>=.75
                                    and model.quality['ordinary_maximum']<.55)
                use_fallback=self.relaxation_fallback and ordinary_separated and recovery_high>=.55
                if self.adaptive or use_fallback:
                    self.offset[e],self.span[e]=self.separation(model.quality['positive_lower_quartile'],model.quality['ordinary_maximum'],recovery_high)
                    model.quality.update(output_offset=self.offset[e],output_span=self.span[e])
                else:
                    if not ordinary_separated:
                        raise ValueError('Widening reference overlaps ordinary eye movements; retry')
                    if recovery_high>=.55:raise ValueError('Widening score stayed high after relaxation')
                self.accepted[e]=True
            except (ValueError,IndexError) as error:
                model.direction=None;self.accepted[e]=False;self.reasons[e]=str(error).replace('Cross','Widening').replace('crossed','wide')

    def predict(self,features):
        return np.stack([np.clip((m.predict(eye_features(features,e))-self.offset[e])/self.span[e],0,1)
                         if self.accepted[e] else np.zeros(len(features)) for e,m in enumerate(self.eyes)],axis=1)


def predict(model,features):
    result=[]
    for eye,m in enumerate(model['eyes']):
        x=(eye_features(features,eye)-m['mean'])/m['scale']
        z=x@np.asarray(m['coefficient'])+m['intercept']
        result.append(1/(1+np.exp(-np.clip(z,-60,60))))
    return np.stack(result,axis=1)


class WideEyes:
    def __init__(self,folder,baseline):
        folder=Path(folder);p=json.loads((folder/'provenance.json').read_text())
        if config_hash(folder/'model.json')!=p['model_sha256'] or config_hash(Path(baseline)/'model.pt')!=p['baseline_checkpoint_sha256']:
            raise ValueError('Wide-eye checkpoint mismatch')
        for name,digest in p['source_sha256'].items():
            if config_hash(Path(__file__).with_name(name))!=digest:raise ValueError('Wide-eye feature source changed: '+name)
        self.model=json.loads((folder/'model.json').read_text())

    def predict(self,features):return predict(self.model,features)
