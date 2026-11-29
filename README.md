# ViewBeyond

ViewBeyond is a Windows desktop tracker for VRChat. You can run just the mouth camera, or add eye tracking with a Bigscreen Beyond 2e. The mouth controls let you tune how much movement reaches the avatar, smooth the signal, and train an optional personal model on your own poses. The built-in VRChat bridge supports avatars configured for legacy VRCFaceTracking or native face tracking.

## Run mouth tracking from source

Use 64-bit Python 3.12 on Windows. Tkinter is included with the standard Windows Python installation. From the source folder, run these commands in PowerShell.

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements-app.txt pefile
New-Item -ItemType Directory -Force data/face/profile
Copy-Item configs/mouth-profile.example.json data/face/profile/profile.json
```

Download the [stock Project Babble mouth model](https://github.com/Project-Babble/Baballonia/blob/main/src/Baballonia/faceModel.onnx) as a raw file and save it as `data/face/profile/faceModel.onnx`. Its expected SHA-256 is `14a907b116c885b1a383f4297569d305e752ce7499b18a6040fd5126a7859719`. If upstream has changed the file, obtain the matching copy from a known-good ViewBeyond runtime bundle or the maintainer.

```powershell
Get-FileHash data/face/profile/faceModel.onnx -Algorithm SHA256
.\.venv\Scripts\python.exe -m viewbeyond.desktop_app
```

On **Tracking**, clear **Eyes** for mouth-only use, select your mouth camera or COM port under **Mouth camera settings**, enable **Mouth**, and click **Start tracking**. Open **Mouth → Mouth ranges and smoothing** for jaw open, smile, frown, pucker, and tongue out. **Advanced expressions** shows all 45 channels. Sliders apply live and save on release. **Capture and train** and **Train from saved capture** are optional. Your new model and captures stay in the local `data/face/` tree.

## Connect to VRChat

The example profile enables the built-in bridge. The bridge source uses .NET 10, including the ASP.NET Core runtime. To compile it, install the .NET 10 SDK and place the matching 13 dependencies in `bridge/runtime/`. Use the DLLs from `bridge/windows-x64/` in a known-good built-in-bridge runtime bundle, or request the pinned dependency set from the maintainer. Match each filename and checksum against [bridge/runtime-sha256.json](bridge/runtime-sha256.json). Standard NuGet restore alone cannot replace this pinned set.

```powershell
.\tools\build_bridge.ps1
dotnet bridge/bin/Release/net10.0/ViewBeyond.Bridge.dll --profile data/face/profile --self-test
dotnet bridge/bin/Release/net10.0/ViewBeyond.Bridge.dll --profile data/face/profile --test-adapter
```

With the bridge built, close standalone VRCFaceTracking and other Baballonia copies, enable OSC in VRChat, and start tracking. ViewBeyond starts output when the camera is ready or eye calibration completes. The active avatar determines which expressions are visible. Browse the [VRChat face-tracking guide](https://creators.vrchat.com/avatars/face-tracking/) for native avatar setup.

## Add Bigscreen eye tracking

1. Install the official Beyond driver through Steam and use the matching **0.108.2.bd9420-alpha** build. ViewBeyond expects `BeyondHID.exe` and `et-generic-v6-dml.model` from the same installation. Steam libraries outside the default location are supported with `--driver`. Availability of this specific older build depends on Bigscreen. See the [official Beyond setup guide](https://bigscreenvr.com/mybeyond/).
2. Create `data/face/profile-bigscreen/` with the example profile renamed to `profile.json` and the verified stock mouth model beside it. Keep the recipient's own calibration files local.
3. Get the ViewBeyond eye accessory weights from a known-good ViewBeyond runtime bundle or the maintainer. There is no public upstream download for these weights. Copy just the following directories from that bundle into `outputs/` at the source root. Keep the supplied provenance files with their models.

   | Directory | Contents |
   | --- | --- |
   | `baseline-v3-multifit` | `model.pt` and `provenance.json` |
   | `social-intent-model-v1` | `model.json` and `provenance.json` |
   | `social-intent-model-v2-centered` | `model.json` and `provenance.json` |
   | `brow-lower-specific-20261110` | `candidate.json` |

4. Run a camera-free check before starting. Use a driver path only if automatic Steam discovery misses it.

   ```powershell
   .\.venv\Scripts\python.exe -m viewbeyond.share_launcher --check
   .\.venv\Scripts\python.exe -m viewbeyond.share_launcher
   ```

5. Disable native Beyond eye tracking before opening ViewBeyond's eye camera. Start tracking and follow the on-screen calibration. The camera feeds and rendered eyes appear together. **Calibration → Tune eye gestures** saves a dated range profile you can compare with the baseline.

Prerecorded guidance is optional. Copy the compatible `data/app_audio/` WAV cache and manifest from a clean ViewBeyond bundle, or run `python tools/prepare_app_audio.py --endpoint <speech-URL>` with a compatible WAV-generating endpoint you control. On-screen prompts are available without this cache.

## Source and credits

The source snapshot covers the desktop runtime, its focused tests, the mouth trainer, and bridge source. It excludes built releases, capture and rendering experiments, personal models and settings, and runtime dependencies. Start with the [agent handoff](AGENTS.md) for code locations and offline verification.

The mouth model and trainer come from Project Babble. The integrated bridge adapts Baballonia and VRCFaceTracking. See the [Babble license](third_party/baballonia_face/LICENSE.txt), [bridge notes](bridge/IMPLEMENTATION-NOTES.md), and the license and credit files in `bridge/`.
