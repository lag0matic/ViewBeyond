"""Local Bigscreen v6 inference on a caller-owned pair of grayscale eye images."""
from dataclasses import dataclass

import numpy as np

from .bigscreen_files import DRIVER_SHA256, MODEL_SHA256, driver_files
from .dataset import eye_images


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

        exe, model = driver_files(bin_dir)
        self.model_path = model
        pe = pefile.PE(str(exe), fast_load=True)
        try:
            mask = (pe.get_data(0x1A94C8, 11) + bytes((0x48, 0x49))
                    + pe.get_data(0x1A94A0, 18) + pe.get_data(0x1A94B8, 13))
            self.geometry = np.stack([
                np.frombuffer(pe.get_data(offset, 56), '<f4') for offset in (0x18FDA8, 0x18FDE0)])
        finally:
            pe.close()
        encrypted = np.frombuffer(model.read_bytes(), np.uint8)
        payload = np.bitwise_xor(encrypted, np.resize(np.frombuffer(mask, np.uint8), encrypted.size))
        options = ort.SessionOptions()
        options.intra_op_num_threads = 2
        options.add_session_config_entry("session.intra_op.allow_spinning", "0")
        options.log_severity_level = 3
        self.session = ort.InferenceSession(payload.tobytes(), options, providers=list(providers))
        source, = self.session.get_inputs()
        target, = self.session.get_outputs()
        batch = 'n' if model.name.endswith('-cpu.model') else 2
        if (source.name != 'eye' or source.type != 'tensor(float)' or source.shape != [batch, 1, 128, 128]
                or target.name != 'out' or target.type != 'tensor(float)' or target.shape != [batch, 13]):
            raise ValueError('Unexpected Bigscreen tensor contract')

    def predict(self, gray_pair):
        return self.predict_resized(eye_images(gray_pair, 128))

    def predict_resized(self, pair):
        """Use a normalized left/right pair shared with the expression encoder."""
        tensor = (pair[:, None] * 255.) / np.float32(127.5) - np.float32(1.)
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
