"""Adapt stock Bigscreen eye signals to the ViewBeyond live pipeline."""
import numpy as np
import torch

from .bigscreen_backend import BigscreenBackend
from .closure import image_features
from .control_filters import defaults
from .dataset import eye_images
from .predict import load_model


def bigscreen_control_profile():
    profile = defaults()
    for eye in ('left', 'right'):
        profile['channels']['closure_' + eye].update(input_min=.20, input_max=.95)
        profile['channels']['squint_' + eye].update(output_max=.50)
        profile['channels']['pupil_' + eye].update(input_min=.10, input_max=.90, mode='off')
    return profile


class BigscreenTracking:
    def __init__(self, bin_dir, expression_baseline):
        torch.set_num_threads(6)
        self.backend = BigscreenBackend(bin_dir)
        self.network = load_model(expression_baseline)
        self.reset()

    def reset(self):
        self.reference = None
        self.samples = []
        self.center_delay = 0.
        self.retry_center = False
        self.sampled_center = False

    def calibration_elapsed(self, elapsed):
        """Hold the rest of the routine at the end of the look-ahead window."""
        if self.reference is None:
            return min(elapsed, 7.7)
        return elapsed - self.center_delay

    def update(self, gray, timestamp, elapsed, active):
        prediction = self.backend.predict(gray)
        self.last_images = eye_images(gray, 128)[None, :, None]
        self.last_encoded = image_features(self.network.encoder, self.last_images)
        self.sampled_center = (self.reference is None and active and elapsed >= 2.7
                               and np.all(np.asarray(prediction.closure) < .65)
                               and np.isfinite(prediction.uncalibrated_driver_angles).all())
        if self.sampled_center:
            self.samples.append(prediction.uncalibrated_driver_angles)
        if elapsed >= 7.7 and self.reference is None and len(self.samples) >= 20:
            self.reference = np.median(self.samples, axis=0)
            self.center_delay = elapsed - 7.7
        if elapsed >= 7.7 and self.reference is None:
            self.retry_center = True
        eyes, gaze = {}, {}
        for j, eye in enumerate(('left', 'right')):
            closure = float(prediction.closure[j])
            pupil = float(prediction.pupil_size_signal[j])
            angles = prediction.uncalibrated_driver_angles[j]
            centered = None if self.reference is None else angles - self.reference[j]
            fresh = bool(active and closure <= .50 and centered is not None and np.all(np.abs(centered) < 45.))
            eyes[eye] = dict(fully_closed_score=closure, original_openness=1. - closure,
                             raw_gaze=angles.tolist(), source='bigscreen', continuous_lid=True,
                             boundary_supported=active and pupil > 0., stock_pupil_size=pupil)
            gaze[eye] = dict(fresh=fresh, gaze=centered.tolist() if fresh else None)
        vergence = None
        if all(reading['fresh'] for reading in gaze.values()):
            vergence = gaze['left']['gaze'][0] - gaze['right']['gaze'][0]
        return dict(timestamp=timestamp, eyes=eyes, gaze=gaze, relative_vergence_deg=vergence)
