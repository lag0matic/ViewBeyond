"""Persistent camera-free tracker engine; capture/output integration is separate."""
from __future__ import annotations
import json
from pathlib import Path
import numpy as np,torch,cv2
from concurrent.futures import ThreadPoolExecutor
from .common import config_hash
from .predict import load_model
from .closure import load_gate,image_features,probability
from .dataset import eye_images
from .geometry import features,predict as geometry_predict
from .pupil import detect
from .labels import NAMES
from .temporal import GazeController
from .closure_network import load_network
from .closure_features import appearance,verify


class Tracker:
    def __init__(self,baseline,geometry,closure,settings,lid_candidate=None):
        baseline,geometry=Path(baseline),Path(geometry)
        self.network=load_model(baseline);self.gate=load_gate(closure,baseline);torch.set_num_threads(6)
        self.lid_candidate=lid_candidate
        self.closure_network=load_network(closure) if lid_candidate is None and self.gate.get('architecture')=='ClosureNet-v1' else None
        if self.gate.get('feature_kind')=='appearance':verify(closure)
        p=json.loads((geometry/'provenance.json').read_text())
        if config_hash(baseline/'model.pt')!=p['baseline_checkpoint_sha256'] or config_hash(geometry/'model.json')!=p['geometry_model_sha256']:
            raise ValueError('Geometry checkpoint mismatch')
        if config_hash(Path(__file__).with_name('geometry.py'))!=p['source_sha256']['geometry.py']:
            raise ValueError('Geometry feature implementation changed')
        self.geometry=json.loads((geometry/'model.json').read_text())
        settings=dict(settings)
        if lid_candidate is not None:
            from .acquisition_runtime import gaze_thresholds
            settings['eye_thresholds']=gaze_thresholds(lid_candidate.thresholds)
        elif self.gate.get('controller_thresholds'):settings['eye_thresholds']=self.gate['controller_thresholds']
        self.controller=GazeController(**settings)
        cv2.setNumThreads(1)
        self.workers=ThreadPoolExecutor(max_workers=2,thread_name_prefix='viewbeyond-eye')

    def close(self):self.workers.shutdown(wait=True)

    def __enter__(self):return self

    def __exit__(self,*args):self.close()

    def update(self,gray,timestamp,active=True):
        if gray is None or gray.dtype!=np.uint8 or gray.ndim!=2 or gray.shape[1]!=2*gray.shape[0]:
            raise ValueError('Expected uint8 grayscale side-by-side square eyes')
        size=gray.shape[0]
        pending=[self.workers.submit(detect,gray[:,j*size:(j+1)*size],self.geometry['detector_config']) for j in range(2)]
        images=eye_images(gray,128)[None,:,None]
        encoded=image_features(self.network.encoder,images)[0]
        self.last_images=images
        self.last_encoded=encoded[None]
        with torch.inference_mode():
            values=[]
            for j in range(2):
                raw=self.network.heads[j](torch.from_numpy(encoded[j:j+1]))
                values.append(torch.cat([torch.tanh(raw[:,:2])*30,torch.sigmoid(raw[:,2:])],dim=1)[0])
            left,right=values
            cnn=torch.stack([left[0],left[1],right[0],right[1],left[2],right[2],left[3],right[3]]).numpy()
        observations={};details={}
        if self.lid_candidate is not None:
            closed_values=self.lid_candidate.predict_closed(images)
        elif self.closure_network is not None:
            with torch.inference_mode():closed_values=torch.sigmoid(self.closure_network(torch.from_numpy(images)))[0].numpy()
        gate_features=appearance(images)[0] if self.gate.get('feature_kind')=='appearance' else encoded
        for j,eye in enumerate(['left','right']):
            closed=float(closed_values[j]) if self.lid_candidate is not None or self.closure_network is not None else float(probability(self.gate['eyes'][eye],gate_features[j:j+1])[0])
            reading=pending[j].result()
            x=features(reading,size);gaze=cnn[j*2:j*2+2];source='cnn_fallback'
            if x is not None:
                candidate=geometry_predict(self.geometry['eyes'][eye],x[None])[0]
                if np.isfinite(candidate).all() and np.all(np.abs(candidate)<45):gaze=candidate;source='geometry'
            observations[eye]={'gaze':gaze.tolist(),'openness':1-closed,'source':source}
            details[eye]={'fully_closed_score':closed,'original_openness':float(cnn[4+j]),
                          'raw_gaze':gaze.tolist(),'source':source,'boundary_supported':bool(reading['valid']),
                          'apparent_pupil_major_px':reading.get('major_px')}
            if self.lid_candidate is not None:
                threshold=self.lid_candidate.thresholds[eye]
                details[eye].update(lid_closed_score=closed,lid_close_threshold=threshold,lid_reopen_threshold=threshold)
        return {'timestamp':timestamp,'gaze':self.controller.update(timestamp,observations,active),
                'eyes':details,'raw_model_outputs':dict(zip(NAMES[:8],cnn.tolist())),
                'contract':'fresh describes a current algorithm estimate, not certified gaze validity; held gaze is stale; closure scores are not continuous openness'}
