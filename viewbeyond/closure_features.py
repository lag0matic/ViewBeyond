"""Fixed appearance features for closure; no fitted image encoder."""
import json
from pathlib import Path
import cv2,numpy as np
from .common import config_hash


def appearance(images):
    batch=[]
    for pair in images:
        eyes=[]
        for image in pair:
            eye=image[0];h,w=eye.shape;roi=eye[int(.15*h):int(.96*h),int(.04*w):int(.96*w)]
            low,high=np.quantile(roi,[.05,.95]);normalized=np.clip((roi-low)/max(float(high-low),.05),0,1).astype(np.float32)
            values=[cv2.resize(normalized,(16,16),interpolation=cv2.INTER_AREA).ravel()]
            for dx,dy in [(1,0),(0,1)]:
                edge=np.abs(cv2.Sobel(normalized,cv2.CV_32F,dx,dy,ksize=3))
                values.append(cv2.resize(edge,(8,8),interpolation=cv2.INTER_AREA).ravel())
            eyes.append(np.concatenate(values))
        batch.append(eyes)
    return np.asarray(batch,np.float32)


def verify(folder):
    p=json.loads((Path(folder)/'provenance.json').read_text())
    if config_hash(Path(__file__))!=p['source_sha256']['closure_features.py']:raise ValueError('Closure appearance implementation changed')
