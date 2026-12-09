# Working on ViewBeyond

ViewBeyond translates eye and mouth camera feeds into expressions for a VRChat avatar. The goal is natural, stable movement across normal headset re-seating. A useful regression check is whether a smile or mild squint leaves the avatar's eyes partly open, a full blink closes them, and a wink leaves the opposite eye free to move.

Read [Getting started](GETTING_STARTED.md) for the sequence a user sees, the [README](README.md) for dependencies and build commands, and the [bridge notes](bridge/IMPLEMENTATION-NOTES.md) for upstream credits and packet mappings. The public repo contains the Windows desktop runtime. The maintainer's workspace also contains capture sessions, rendering experiments and personal profiles. Start from the public checkout for contributions and releases.

## Follow one frame

| Where to start | What happens there |
| --- | --- |
| [Packaged launcher](viewbeyond/share_launcher.py) and [desktop app](viewbeyond/desktop_app.py) | The launcher checks models and selects the Bigscreen backend. The Tk app opens selected camera previews on launch. **Start tracking** starts inference and fit calibration, then starts configured output when ready. Device enumeration alone does not open the camera. |
| [Eye worker](viewbeyond/live_social.py) and [Bigscreen adapter](viewbeyond/bigscreen_tracking.py) | The worker gives the same camera frames to Bigscreen and ViewBeyond. Bigscreen supplies gaze, pupil size and eyelid closure. ViewBeyond extracts expression features for brow lowering and widening, and combines evidence for deliberate convergence. Check the Bigscreen branch when diagnosing the installed app. |
| [Expression features](viewbeyond/expression_runtime.py), [avatar controls](viewbeyond/social.py) and [filters](viewbeyond/control_filters.py) | These turn measurements into avatar movement. Brow raise follows eye widening. Brow lower has a dedicated model. Convergence moves the two gaze directions inward. Preserve left/right ordering through the camera split, controls and output. |
| [Mouth camera](viewbeyond/face_capture.py), [framing](viewbeyond/face_framing.py) and [mouth profile](viewbeyond/face_profile.py) | The crop and rotation affect the input used for inference and new training captures. Keep the stock and optional personal mouth models selectable. Preserve all 45 output channel IDs, including channels hidden by the short slider list. |
| [Python output](viewbeyond/osc_output.py) → [bridge receiver](bridge/Imported/BabbleOSC.cs) → [avatar output](bridge/Imported/IntegratedVrcftOutputService.cs) | The built-in .NET bridge discovers the active avatar and chooses legacy VRCFT parameters or native full-face packets. Native pupils need a fresh sample. The optional **Direct gaze for native avatars** switch sends eye angles alongside native expressions and defaults off. |

## Calibration, tuning and training

- **Startup calibration** measures the current headset fit. It leaves the Bigscreen model weights and the user's slider ranges alone. The default is a fresh calibration. **Use last fit when starting tracking** can reuse a compatible fit. A completed fresh run replaces the single numeric file at `data/eyes/last-fit.json`. An interrupted run preserves the previous file. See [fit persistence](viewbeyond/saved_fit.py) and [fit tests](tests/test_saved_fit.py).
- **Tune eye gestures** measures ranges using separate squint, blink and left/right wink cues. Reliable changes go into a dated profile the user can compare with Baseline. Manual sliders apply live and save on release. See [eye range calibration](viewbeyond/lid_range_calibration.py).
- **Mouth → Capture and train** trains an optional personal model locally. Each of the eight poses has one spoken instruction ending in “and hold.” Capture starts after the clip plus a short settling interval. If you change a pose, update the [pose definitions](viewbeyond/mouth_training.py), [capture timing](viewbeyond/mouth_training_job.py) and [prompt cache](viewbeyond/app_audio.py) together. The [cadence test](tests/test_mouth_pose_timing.py) runs without a camera.
- A camera-cleaning reminder is advisory. Each eye has its own clarity reference. Preserve the ability to dismiss the warning and keep tracking. See [camera quality](viewbeyond/camera_quality.py).

## Reproduce a problem offline first

Use Windows x64, Python 3.12 and the dependencies in the README. With that virtual environment active, run the following from the repository root. The bridge commands require the .NET 10 SDK and the 13 checked-in DLLs listed in [the checksum manifest](bridge/runtime-sha256.json). The two test modes accept a directory argument and exit before loading a live profile.

```powershell
python -m pip install pytest
python -m pytest -q tests
./tools/build_bridge.ps1
dotnet bridge/bin/Release/net10.0/ViewBeyond.Bridge.dll --profile configs --self-test
dotnet bridge/bin/Release/net10.0/ViewBeyond.Bridge.dll --profile configs --test-adapter
```

The self-test exercises the encoder. The adapter test sends temporary UDP packets over loopback. For a camera-free UI check use `python -m viewbeyond.desktop_app --seconds 3`. With the release models and a compatible driver available, `python -m viewbeyond.share_launcher --check` also verifies model loading. Ask before opening cameras, recording, training or launching VR.

For reports of lag, compare the camera feed, ViewBeyond's drawn eyes and the avatar during the same blink. If only the avatar stalls, inspect the bridge's receive and send gaps in `bridge-timing.log` in the active face profile. If the drawn eyes stall too, start with the worker counters in `outputs/desktop-latest/tracking.json`. Normal runs replace this small report. Enable `--eye-trace` only when individual numeric samples are useful. [Bridge timing](bridge/TrackingTiming.cs) · [Desktop diagnostics](viewbeyond/run_diagnostics.py)

## Build and release

Build from a clean snapshot of the public commit. The [README's installer section](README.md#build-the-windows-installer) lists the release model directories, stock mouth weights and voice cache a source clone needs. Bigscreen's own eye runtime comes from Steam. Validate any new driver or weights against [the compatibility checks](viewbeyond/bigscreen_files.py) and retain the matching model provenance.

Stage with [the share packager](tools/build_share_package.py) and build with [the installer script](tools/build_installer.ps1). Keep personal mouth weights, tuned profiles, last-fit files, captures, traces, local driver caches and machine paths out of Git and release assets. Retain third-party licenses and the pinned bridge DLLs. Run [installer verification](tools/installer/verify_setup.ps1) in a new temporary directory to check clean installation, missing-model warnings, repair and preservation of user calibration. Match the uploaded installer's SHA-256 to the tested file.

The Device rail separates camera selection from each preview’s Show/Hide button. After the first fresh, calibrated eye packet (or mouth packet in a mouth-only session), both raw previews hide once. This temporary override stays separate from the avatar preview, the output bridge and the saved setup choices. Stopping or explicitly repeating fit calibration restores those setup choices. Desktop setup display preferences live in `data/desktop/previews.json`. Hidden views must not change inference, calibration, avatar output or camera selection. The desktop requests drawn eyes only when that preview is visible. The VR scene still renders every frame. Keep eye-only inference imports out of desktop startup. See [preview resource tests](tests/test_preview_resources.py) and [preview scheduling tests](tests/test_desktop_preview_work.py).

The [latest Windows release](https://github.com/lag0matic/ViewBeyond/releases/latest) has the installer and release-specific verification notes. A long VRChat session remains the relevant check for intermittent avatar stalls. A live mirror comparison is also needed to assess subtle squint/wink behavior and the optional direct gaze setting.
