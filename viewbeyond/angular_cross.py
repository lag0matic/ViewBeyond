"""Offline crossing-reference experiment with amplitude-normalized feature changes."""
import numpy as np


class AngularCross:
    def __init__(self,scale):
        self.scale=np.maximum(np.asarray(scale,float),1e-3);self.reference=None;self.direction=None;self.quality=None;self.minimum_motion=0.

    def design(self,features):
        x=(np.asarray(features)-self.reference)/self.scale
        length=np.linalg.norm(x,axis=1)
        unit=x/np.maximum(length[:,None],1e-6)*np.sqrt(len(self.scale))
        return np.column_stack([unit,np.ones(len(unit))]),length

    def predict(self,features):
        if self.direction is None:return np.zeros(len(features))
        x,length=self.design(features);score=np.clip((x@self.direction+1)/2,0,1)
        return np.where(length>=self.minimum_motion,score,0.)

    def fit(self,neutral,positive,negative):
        self.direction=None;self.quality=None
        groups=[np.asarray(a,float) for a in [neutral,positive,negative]]
        if any(a.ndim!=2 or len(a)<5 or a.shape[1]!=len(self.scale) or not np.isfinite(a).all() for a in groups):raise ValueError('Finite calibration samples required')
        self.reference=np.median(groups[0],axis=0)
        # Median displacement tolerates occasional blinks in the neutral window.
        # Do not amplify tiny neutral changes into arbitrary unit directions.
        self.minimum_motion=max(1e-6,float(np.median(self.design(groups[0])[1]))*1.5)
        pool=np.concatenate([groups[0],groups[2]])
        pool=pool[self.design(pool)[1]>=self.minimum_motion]
        if len(pool)<5:raise ValueError('Need ordinary movement beyond neutral noise')
        pos=groups[1][np.linspace(0,len(groups[1])-1,min(32,len(groups[1]))).astype(int)]
        selected=np.linspace(0,len(pool)-1,min(128,len(pool))).astype(int)
        for _ in range(4):
            neg=pool[selected];x,_=self.design(np.concatenate([neg,pos]));y=np.r_[-np.ones(len(neg)),np.ones(len(pos))]
            w=np.sqrt(np.r_[np.full(len(neg),len(x)/(2*len(neg))),np.full(len(pos),len(x)/(2*len(pos)))])
            # Intercept keeps ordinary movement near zero probability instead
            # of requiring unrelated negative directions to share a mean.
            center=np.average(x[:,:-1],axis=0,weights=w*w);target=np.average(y,weights=w*w)
            a=(x[:,:-1]-center)*w[:,None]
            coefficient=a.T@np.linalg.solve(a@a.T+100*np.eye(len(x)),(y-target)*w)
            self.direction=np.r_[coefficient,target-center@coefficient]
            selected=np.unique(np.r_[selected,np.argsort(self.predict(pool))[-32:]])
        self.quality={'positive_lower_quartile':float(np.quantile(self.predict(groups[1]),.25)),'ordinary_maximum':float(self.predict(pool).max()),'minimum_motion':self.minimum_motion}
        if self.quality['positive_lower_quartile']<.75 or self.quality['ordinary_maximum']>=.55:
            self.direction=None;raise ValueError('Directional reference overlaps ordinary movement')
        return self.quality
