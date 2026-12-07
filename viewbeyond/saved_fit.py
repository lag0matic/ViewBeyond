"""Numeric Bigscreen fit references. Never store camera frames or pose samples."""
from datetime import datetime, timezone
import json
from pathlib import Path

import numpy as np

from .bigscreen_files import MODELS
from .eye_camera import save_camera_data


def fit_identity(camera, backend, model_provenance, wide_mode):
    device = camera['device']
    return {
        'schema': 1,
        'device': (device['path'] or device['name']).casefold(),
        'frame': [camera['width'], camera['height'], camera.get('left_half_eye', 'left')],
        'driver_model': MODELS[backend.model_path.name],
        'geometry': backend.geometry.tolist(),
        'encoder': model_provenance['baseline_checkpoint_sha256'],
        'expression_model': model_provenance['model_sha256'],
        'widening_mode': wide_mode,
    }


def array(value, shape):
    result = np.asarray(value, dtype=float)
    if result.shape != shape or not np.isfinite(result).all():
        raise ValueError('Invalid fit reference')
    return result


def validate_lids(lids):
    if not isinstance(lids, dict) or set(lids) != {'left', 'right'}:
        raise ValueError('Missing eyelid references')
    for ref in lids.values():
        if ref is not None:
            values = array([ref['rest'], ref['squint'], ref['recovery'], *ref['blink_peaks']], (5,))
            if np.any((values < 0) | (values > 1)):
                raise ValueError('Invalid eyelid reference')
    return lids


def save_fit(path, identity, tracker, expressions, calibration, social):
    if not calibration.complete or expressions.reference is None or tracker.reference is None:
        raise ValueError('Missing gaze or expression center')
    wide = calibration.wide
    eyes = []
    for i, model in enumerate(wide.eyes):
        eyes.append({
            'accepted': wide.accepted[i], 'reason': wide.reasons[i], 'quality': model.quality,
            'reference': model.reference.tolist() if wide.accepted[i] else None,
            'direction': model.direction.tolist() if wide.accepted[i] else None,
            'offset': wide.offset[i], 'span': wide.span[i],
        })
    snapshot = {
        'identity': identity, 'saved': datetime.now(timezone.utc).isoformat(timespec='seconds'),
        'center': array(tracker.reference, (2, 2)).tolist(),
        'expression_center': array(expressions.reference, calibration.cross.scale.shape).tolist(),
        'eyes': eyes, 'lids': validate_lids(calibration.lid_references),
        'pupils': [social.pupils[eye]['reference'] for eye in ('left', 'right')],
    }
    save_camera_data(path, snapshot)


def restore_fit(path, identity, tracker, expressions, calibration, social):
    """Validate the entire snapshot before installing any of its references."""
    path = Path(path)
    if path.stat().st_size > 1024 * 1024:
        raise ValueError('Invalid fit file size')
    data = json.loads(path.read_text(encoding='utf-8'))
    if not isinstance(data, dict) or data.get('identity') != identity:
        raise ValueError('Saved fit does not match this camera or model')
    center = array(data['center'], (2, 2))
    expression_center = array(data['expression_center'], calibration.cross.scale.shape)
    lids = validate_lids(data['lids'])
    pupils = data['pupils']
    if not isinstance(pupils, list) or len(pupils) != 2 or any(
            p is not None and (type(p) not in (float, int) or not np.isfinite(p) or p <= 0) for p in pupils):
        raise ValueError('Invalid pupil reference')
    saved = datetime.fromisoformat(data['saved'])
    if saved.tzinfo is None or not isinstance(data['eyes'], list) or len(data['eyes']) != 2:
        raise ValueError('Incomplete fit')
    wide = calibration.wide
    fitted = []
    for eye, model in zip(data['eyes'], wide.eyes):
        accepted = eye['accepted']
        reason, quality = eye['reason'], eye['quality']
        if type(accepted) is not bool or (reason is not None and not isinstance(reason, str)):
            raise ValueError('Invalid widening status')
        if quality is not None and (not isinstance(quality, dict) or
                not all(isinstance(v, (float, int)) and np.isfinite(v) for v in quality.values())):
            raise ValueError('Invalid widening diagnostics')
        offset, span = array([eye['offset'], eye['span']], (2,))
        if not 0 <= offset <= 1 or not 0 < span <= 1:
            raise ValueError('Invalid widening range')
        reference = array(eye['reference'], model.scale.shape) if accepted else None
        direction = array(eye['direction'], model.scale.shape) if accepted else None
        fitted.append((accepted, reason, quality, offset, span, reference, direction))
    tracker.reference = center
    expressions.reference = expression_center
    for eye, pupil in zip(('left', 'right'), pupils):
        social.pupils[eye]['reference'] = pupil
    for i, model in enumerate(wide.eyes):
        (wide.accepted[i], wide.reasons[i], model.quality, wide.offset[i], wide.span[i],
         model.reference, model.direction) = fitted[i]
    calibration.lid_references = lids
    calibration.complete = True
    return saved
