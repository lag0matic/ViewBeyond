"""Local Bigscreen v6 inference on a caller-owned pair of grayscale eye images."""
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from .common import config_hash
from .dataset import eye_images


DRIVER_SHA256 = 'a7955bba504c3ecee2ea09485a63adfd70ba4fe1793340319d4f19f5263784c3'
MODEL_SHA256 = '0327ae4800af1d14d42c47f8a063ceb91a5ba48bde5d01b60c9cdab713fe7c11'


@dataclass(frozen=True)
class BigscreenEyes:
    """Anatomical left/right order, before any per-user calibration."""

    closure: np.ndarray
    gaze_camera_relative: np.ndarray
    uncalibrated_driver_angles: np.ndarray
    pupil_xy: np.ndarray
    pupil_size_signal: np.ndarray


class BigscreenBackend:
    """Loads the installed model in memory and leaves camera ownership to ViewBeyond."""

    def __init__(self, bin_dir, providers=('CPUExecutionProvider',)):
        import onnxruntime as ort
        import pefile

        bin_dir = Path(bin_dir)
        exe = bin_dir / 'BeyondHID.exe'
        models = list(bin_dir.rglob('et-generic-v6-dml.model'))
        if (len(models) != 1 or config_hash(exe) != DRIVER_SHA256
                or config_hash(models[0]) != MODEL_SHA256):
            raise ValueError('Bigscreen installation differs from the locally inspected v6 build')
        pe = pefile.PE(str(exe), fast_load=True)
        try:
            mask = (pe.get_data(0x1A94C8, 11) + bytes((0x48, 0x49))
                    + pe.get_data(0x1A94A0, 18) + pe.get_data(0x1A94B8, 13))
            self.geometry = np.stack([
                np.frombuffer(pe.get_data(offset, 56), '<f4') for offset in (0x18FDA8, 0x18FDE0)])
        finally:
            pe.close()
        encrypted = np.frombuffer(models[0].read_bytes(), np.uint8)
        payload = np.bitwise_xor(encrypted, np.resize(np.frombuffer(mask, np.uint8), encrypted.size))
        options = ort.SessionOptions()
        options.intra_op_num_threads = 2
        options.log_severity_level = 3
        self.session = ort.InferenceSession(payload.tobytes(), options, providers=list(providers))
        source, = self.session.get_inputs()
        target, = self.session.get_outputs()
        if source.name != 'eye' or source.shape != [2, 1, 128, 128] or target.name != 'out':
            raise ValueError('Unexpected Bigscreen tensor contract')

    def predict(self, gray_pair):
        pair = eye_images(gray_pair, 128)[:, None]
        tensor = (pair * 255.) / np.float32(127.5) - np.float32(1.)
        tensor[0] = tensor[0, :, :, ::-1]
        raw, = self.session.run(['out'], {'eye': tensor})
        if raw.shape != (2, 13) or not np.isfinite(raw).all():
            raise ValueError('Invalid Bigscreen output')

        # Generic postprocess at 0x140116E90. The sigmoid is continuous through squint.
        closure = 1. / (1. + np.exp(-raw[:, 8].clip(-30., 30.)))
        gaze = raw[:, 5:8].copy()
        gaze[0, 0] *= -1.
        gaze /= np.linalg.norm(gaze, axis=1, keepdims=True).clip(1e-6)
        projected = np.einsum('eij,ei->ej', self.geometry[:, :9].reshape(2, 3, 3), gaze)
        angles = np.arctan2(projected[:, :2], -projected[:, 2:])
        center = self.geometry[:, 11:13]
        angles = np.rad2deg((angles - center) / self.geometry[:, 9:11] + center)
        pupil = raw[:, :2].copy()
        pupil[0, 0] = 399. / 400. - pupil[0, 0]
        return BigscreenEyes(closure, gaze, angles, pupil, raw[:, 11].copy())
