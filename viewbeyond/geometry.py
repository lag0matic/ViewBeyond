"""Pupil-shape gaze regression. Invalid boundaries explicitly abstain."""
from __future__ import annotations
import numpy as np


def features(detection,size=400):
    if not detection.get('valid'):return None
    a,b=np.asarray(detection['axes'],float)/2
    angle=np.radians(detection['angle_deg']);c,s=np.cos(angle),np.sin(angle)
    xx=a*a*c*c+b*b*s*s;yy=a*a*s*s+b*b*c*c;xy=(a*a-b*b)*c*s
    trace=xx+yy
    if min(a,b)<=0 or trace<=0:return None
    # Trace-normalized shape excludes absolute pupil size and is invariant to
    # equivalent OpenCV axis/angle parameterizations.
    result=np.r_[np.asarray(detection['center'],float)/size,(xx-yy)/trace,2*xy/trace]
    return result if np.isfinite(result).all() else None


def basis(x,kind):
    width=2 if kind.startswith('center_') else 4
    x=x[:,:width]
    terms=[np.ones((len(x),1)),x]
    if kind.endswith('quadratic'):
        terms.append(np.stack([x[:,i]*x[:,j] for i in range(width) for j in range(i,width)],axis=1))
    return np.concatenate(terms,axis=1)


def fit(x,y,weights,kind,alpha):
    keep=np.asarray(weights)>0;x=np.asarray(x)[keep];y=np.asarray(y)[keep];weights=np.asarray(weights)[keep]
    if len(x)<5:raise ValueError('Insufficient supported training geometry')
    mean=np.average(x,axis=0,weights=weights)
    scale=np.sqrt(np.average((x-mean)**2,axis=0,weights=weights)).clip(1e-6)
    design=basis((x-mean)/scale,kind);penalty=np.eye(design.shape[1])*alpha;penalty[0,0]=0
    coefficients=np.linalg.solve(design.T@(design*weights[:,None])+penalty,design.T@(y*weights[:,None]))
    return {'kind':kind,'alpha':alpha,'mean':mean.tolist(),'scale':scale.tolist(),'coefficients':coefficients.tolist()}


def predict(model,x):
    normalized=(np.asarray(x)-model['mean'])/model['scale']
    return basis(normalized,model['kind'])@np.asarray(model['coefficients'])
