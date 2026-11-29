"""Exploratory image-gap regression; never a closure decision or anatomical opening."""
import json
from pathlib import Path

import numpy as np

from .closure_features import appearance
from .common import config_hash


def predict_gap(model, images):
    images=np.asarray(images)
    if images.ndim!=5 or images.shape[1:]!=(2,1,128,128) or not len(images):
        raise ValueError('Expected nonempty stereo eye batch B,2,1,128,128')
    if not np.isfinite(images).all() or images.min()<0 or images.max()>1:
        raise ValueError('Gap input must contain finite grayscale values in [0,1]')
    features = appearance(images)
    result = []
    for index, eye in enumerate(('left', 'right')):
        head = model['eyes'][eye]
        normalized = (features[:, index] - np.asarray(head['mean'])) / np.asarray(head['scale'])
        result.append(normalized @ np.asarray(head['coefficient']) + head['intercept'])
    return np.clip(np.stack(result, axis=1), 0., 400.)


class ApertureGap:
    def __init__(self, folder):
        folder = Path(folder)
        provenance = json.loads((folder / 'gap-provenance.json').read_text())
        if config_hash(folder / 'gap-model.json') != provenance['model_sha256']:
            raise ValueError('Gap model changed')
        for name, digest in provenance['runtime_source_sha256'].items():
            if config_hash(Path(__file__).with_name(name)) != digest:
                raise ValueError('Gap runtime source changed')
        self.model = json.loads((folder / 'gap-model.json').read_text())

    def predict(self, images):
        return predict_gap(self.model, images)
