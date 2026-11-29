# ViewBeyond agent handoff

Read [README.md](README.md) for setup, model dependencies, and the public-facing feature summary. This handoff covers the Windows desktop app. Mouth tracking, range and smoothing controls, and VRChat output are the best starting points for the shared source.

## Runtime map

| Area | Files and entry points |
| --- | --- |
| Desktop | `python -m viewbeyond.desktop_app` opens the Tk app with cameras and OSC stopped. `--bigscreen-bin` selects the Bigscreen eye path and a separate face profile. `share_launcher.py` discovers the driver and provides a camera-free `--check`. |
| Mouth capture and inference | `face_capture.py` owns the camera, including Babble serial JPEG frames. `face_profile.py` handles the 45-channel model, frame transform, stock/personal model selection, range mapping, and smoothing. `desktop_app.py` owns the camera controls and calibration popout. |
| Mouth tuning and training | Common tuning shows jaw open, left/right smile and frown, pucker, and tongue out. Advanced exposes the full channel list. Sliders apply live and persist on release. `mouth_training_job.py` coordinates the eight-pose workflow and `mouth_training.py` drives training on a local capture. The trainer source and license are under `third_party/baballonia_face/`. |
| Eyes | `live_social.py` owns the worker and per-fit calibration. `bigscreen_backend.py` binds to the checked installed driver/model. `bigscreen_tracking.py` adapts its output, while `expression_runtime.py`, `social.py`, and `control_filters.py` shape the result. Convergence changes the two gaze directions. Brow raise follows widening, and brow lowering has its own signal. |
| VRChat output | `osc_output.py` starts and stops the built-in bridge and sends shaped values to it. `bridge/Program.cs` hosts the service. `bridge/Imported/BabbleOSC.cs` maps incoming channels, `IntegratedVrcftOutputService.cs` discovers the avatar and selects the legacy or native path, and `FullFaceOscEncoder.cs` builds native face packets. |

## Constraints and verification

- Keep stock defaults, user profiles, and model files independent. Keep all local app state out of source control, including face captures, session registries, tuned eye profiles, numeric traces, and model training metadata. Use the neutral mouth profile example for fixtures.
- Preserve left/right semantics and the 45 mouth channel IDs. The UI shortlist is presentation only. Legacy avatars receive compatible parameters they expose. Native avatars receive a full-face packet, including pupil dilation or constriction when a fresh pupil sample exists.
- Use synthetic fixtures for offline tests. Install `pytest` in the environment from the README, then run `python -m pytest -q tests` from the source snapshot root. With the bridge dependencies staged, build it and run its `--self-test` and `--test-adapter` modes. The adapter test uses temporary UDP loopback and does not contact VRChat or open a camera.
- Treat driver and model hashes as compatibility checks. If a new driver or different weight set fails validation, investigate its compatibility before updating the pins. Preserve matching provenance files when supplying ViewBeyond eye weights.
- The built-in bridge and native pupil packets previously passed local checks. End-to-end avatar behavior still needs live verification on a compatible rig. Ask before opening cameras, launching VR, recording, or training.
- Use a clean source snapshot for any first push. Retain upstream licenses and credits. Confirm the target GitHub owner, repository name, and visibility before publishing.
