"""Per-eye clarity reminders from fresh, open-eye frames. Stores only numeric references."""
import hashlib
import json
import logging
from pathlib import Path

import cv2
import numpy as np

from .eye_camera import save_camera_data


def reference_file(folder, camera):
    device=camera['device']
    key=f"{device['path'] or device['name']}|{camera['width']}x{camera['height']}".casefold()
    return Path(folder)/('clarity-'+hashlib.sha256(key.encode()).hexdigest()[:24]+'.json')


def image_quality(eye):
    h,w=eye.shape
    roi=eye[int(.22*h):int(.85*h),int(.18*w):int(.82*w)]
    blurred=cv2.GaussianBlur(roi,(3,3),.6)
    mask=cv2.erode(((blurred>8)&(blurred<245)).astype('uint8'),np.ones((3,3),'uint8')).astype(bool)
    edges=cv2.Laplacian(blurred,cv2.CV_32F)
    sharpness=float(np.abs(edges[mask]).mean()) if mask.any() else 0.
    low,high=np.percentile(roi,[10,90])
    return [sharpness,float(high-low)]


class EyeCameraQuality:
    def __init__(self, path):
        self.path=path
        try:
            values=np.asarray(json.loads(path.read_text(encoding='utf-8')),dtype=float)
            if values.shape!=(2,2) or not np.isfinite(values).all() or (values<=0).any():
                raise ValueError('Invalid reference')
            self.reference=values
        except (OSError,ValueError,TypeError,OverflowError):
            self.reference=None
        self.episodes=[0,0]
        self.reset_fit()

    def reset_fit(self):
        self.last_sample=None
        self.last_open=[None,None]
        self.bad=[0.,0.]
        self.good=[0.,0.]
        self.alert=[False,False]
        self.neutral=[]

    def update(self,timestamp,gray,closure,*,neutral,live,active):
        if self.last_sample is not None and timestamp-self.last_sample<.2:
            return
        previous_sample=self.last_sample
        self.last_sample=timestamp
        if not active or not (live or neutral):
            self.last_open=[None,None]
            self.bad=[0.,0.]
            self.good=[0.,0.]
            return
        opened=np.asarray(closure)<.35
        if live and self.reference is None:
            neutral=True
        if neutral and (len(self.neutral)>=12 or not opened.all()):
            return
        metrics=[]
        for j,eye in enumerate(np.hsplit(gray,2)):
            if not opened[j]:
                continue
            score=image_quality(eye)
            if neutral:
                metrics.append(score)
                continue
            previous=self.last_open[j]
            self.last_open[j]=timestamp
            dt=0. if previous is None else timestamp-previous
            if dt>.8:
                self.bad[j]=self.good[j]=dt=0.
            if previous!=previous_sample:
                dt=0.
            # A short blink pauses the clock. It does not count towards the warning.
            dt=min(.25,dt)
            sharp,contrast=score/self.reference[j]
            if sharp<.55 or contrast<.65:
                self.good[j]=0.
                self.bad[j]+=dt
                if self.bad[j]>=5. and not self.alert[j]:
                    self.alert[j]=True
                    self.episodes[j]+=1
            else:
                # A single clearer frame in a hazy feed should not restart five seconds of observation.
                self.bad[j]=max(0., self.bad[j]-2*dt)
                self.good[j]+=dt
                if self.good[j]>=1.5:
                    self.alert[j]=False
                    self.bad[j]=0.
        if neutral and min(np.ravel(metrics))>0:
            self.neutral.append(metrics)
            if len(self.neutral)==12:
                baseline=np.median(self.neutral,axis=0)
                # Later fits may improve the reference, but a smudge must not lower it.
                if self.reference is not None:
                    improve=np.all(baseline>=self.reference,axis=1) & np.any(baseline>1.15*self.reference,axis=1)
                    if not improve.any():
                        return
                    baseline=np.where(improve[:,None],baseline,self.reference)
                self.reference=baseline
                try:
                    save_camera_data(self.path,baseline.tolist())
                except OSError as error:
                    logging.warning('Could not save camera clarity reference: %s',error)

    def warnings(self):
        return tuple((side,self.episodes[j]) for j,side in enumerate(('Left','Right')) if self.alert[j])
