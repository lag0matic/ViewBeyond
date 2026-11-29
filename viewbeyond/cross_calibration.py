"""Temporary per-fit intentional-cross reference; never inferred from eye disparity."""
import numpy as np


class CrossCalibration:
    def __init__(self,scale):
        self.scale=np.maximum(np.asarray(scale,float),1e-3)
        self.reference=None;self.direction=None;self.quality=None

    def predict(self,features):
        if self.direction is None:return np.zeros(len(features))
        x=(np.asarray(features)-self.reference)/self.scale
        return np.clip((x@self.direction+1)/2,0,1)

    def fit(self,neutral,positive,negative):
        groups=[np.asarray(a,float) for a in [neutral,positive,negative]]
        if any(a.ndim!=2 or len(a)<5 or a.shape[1]!=len(self.scale) or not np.isfinite(a).all() for a in groups):
            raise ValueError('Cross reference needs finite neutral, crossed and ordinary samples')
        # Ordinary gaze moves the iris too. A template similarity alone confuses
        # crossing with side gaze; fit against the observed ordinary movements.
        negative=np.concatenate([groups[0],groups[2]])
        negative=negative[np.linspace(0,len(negative)-1,min(128,len(negative))).astype(int)]
        positive=groups[1][np.linspace(0,len(groups[1])-1,min(32,len(groups[1]))).astype(int)]
        self.reference=(np.mean(positive,axis=0)+np.mean(negative,axis=0))/2
        x=(np.concatenate([negative,positive])-self.reference)/self.scale
        y=np.concatenate([-np.ones(len(negative)),np.ones(len(positive))])
        weights=np.sqrt(np.concatenate([np.full(len(negative),len(x)/(2*len(negative))),np.full(len(positive),len(x)/(2*len(positive)))]))
        weighted=x*weights[:,None]
        self.direction=weighted.T@np.linalg.solve(weighted@weighted.T+100*np.eye(len(x)),y*weights)
        pos=self.predict(groups[1]);neg=self.predict(groups[2])
        self.quality={'positive_lower_quartile':float(np.quantile(pos,.25)),'ordinary_maximum':float(np.max(neg))}
        if self.quality['positive_lower_quartile']<.75 or self.quality['ordinary_maximum']>=.55:
            self.direction=None;raise ValueError('Cross reference overlaps ordinary eye movements; retry')
        return self.quality
