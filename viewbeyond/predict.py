"""Offline baseline prediction for a saved side-by-side eye image."""
from __future__ import annotations
import argparse,json
from pathlib import Path
import cv2,numpy as np,torch
from .common import config_hash,json_write
from .dataset import eye_images
from .model import EyeBaseline
from .labels import NAMES


def load_model(folder):
    folder=Path(folder)
    provenance=json.loads((folder/'provenance.json').read_text())
    if config_hash(folder/'model.pt')!=provenance.get('checkpoint_sha256'):
        raise ValueError('Checkpoint checksum missing or changed')
    if config_hash(Path(__file__).with_name('model.py'))!=provenance['source_sha256']['model.py']:
        raise ValueError('Model implementation differs from the recorded architecture source')
    checkpoint=torch.load(folder/'model.pt',map_location='cpu',weights_only=True)
    if checkpoint['model']['architecture']!='EyeBaseline-v2':raise ValueError('Unsupported baseline architecture')
    model=EyeBaseline();model.load_state_dict(checkpoint['state_dict']);model.eval()
    return model


def predict(folder,image_path):
    model=load_model(folder);torch.set_num_threads(6)
    raw=cv2.imdecode(np.frombuffer(Path(image_path).read_bytes(),np.uint8),cv2.IMREAD_GRAYSCALE)
    images=eye_images(raw,128)[:,None]
    with torch.inference_mode():values=model(torch.from_numpy(images[None]))[0].tolist()
    return {'source':str(Path(image_path).resolve()),'outputs':dict(zip(NAMES[:8],values)),
            'brow_raise_wide':None,'brow_lower':None,
            'status':'offline_development_baseline; no live camera or deployment integration',
            'limits':'No learned visibility/uncertainty gate; do not interpret gaze/pupil on closed or obscured eyes. Openness endpoints only; fractional values and wink timing unvalidated. Pupils are image-derived pseudo-label predictions.'}


def main():
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--model',type=Path,required=True)
    parser.add_argument('--image',type=Path,required=True);parser.add_argument('--output',type=Path)
    args=parser.parse_args();result=predict(args.model,args.image)
    if args.output:json_write(args.output,result)
    print(json.dumps(result,indent=2))


if __name__=='__main__':main()
