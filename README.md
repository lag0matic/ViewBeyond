# ViewBeyond

ViewBeyond is a Windows desktop tracker for VRChat. You can run just the mouth camera, or add eye tracking with a Bigscreen Beyond 2e. The mouth controls let you tune how much movement reaches the avatar, smooth the signal, and train an optional personal model on your own poses. The built-in VRChat bridge supports avatars configured for legacy VRCFaceTracking or native face tracking.

## Install on Windows

For your first session, follow [Getting started with ViewBeyond](GETTING_STARTED.md). An offline copy is available from the Windows Start menu as **ViewBeyond getting started**.

[Download the Windows x64 installer from the latest release.](https://github.com/lag0matic/ViewBeyond/releases/latest)

Under **Assets**, choose `ViewBeyond-Setup-…-x64.exe` and run it. It installs for the current user and includes Python, the built-in VRChat bridge, the stock mouth model, and ViewBeyond's eye expression models. Setup checks the models before finishing and preserves existing profiles and camera settings during repairs and upgrades.

Open **ViewBeyond model setup** from Start to check again, choose a custom driver folder, open Bigscreen's official Steam installer, or restore the stock mouth model from Project Babble. The download is verified before replacement. Rerunning the installer restores bundled eye expression files offline. Steam supplies Bigscreen's eye runtime separately. [Bigscreen's installation guide](https://bigscreen-inc.frontkb.com/en/articles/2700928)

## Run mouth tracking from source

Use 64-bit Python 3.12 on Windows. Tkinter is included with the standard Windows Python installation. From the source folder, run these commands in PowerShell.

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements-app.txt
New-Item -ItemType Directory -Force data/face/profile
Copy-Item configs/mouth-profile.example.json data/face/profile/profile.json
```

Save the stock model as `data/face/profile/faceModel.onnx`. Its expected SHA-256 is `14a907b116c885b1a383f4297569d305e752ce7499b18a6040fd5126a7859719`. [Download the matching Project Babble model.](https://raw.githubusercontent.com/Project-Babble/Baballonia/c51b22b845bb760d47cc5dda2fe27c9b07a19cc7/src/Baballonia/faceModel.onnx)

```powershell
Get-FileHash data/face/profile/faceModel.onnx -Algorithm SHA256
.\.venv\Scripts\python.exe -m viewbeyond.desktop_app
```

On launch, **Tracking** previews the selected cameras so you can check the headset fit and mouth framing. Clear **Eyes** for mouth-only use. Select your mouth camera or COM port under **Mouth camera settings** and enable **Mouth**. Click **Start tracking** when you're ready for calibration and avatar output. **Stop tracking** releases the cameras. The left rail holds the device switches. **Show** and **Hide** beside each preview control drawing independently. Raw feeds fold away after the first calibrated tracking update. You can show either again during the session. Avatar eyes and your saved setup choices are unchanged. Minimizing the window also pauses preview drawing.

The eye camera picker remembers the Windows device even if its number changes. If it is missing, reconnect it and click **Refresh**, or choose its replacement. During Bigscreen calibration, look straight ahead with both eyes open. If ViewBeyond misses the center reference, it holds that step and resumes the routine when it has a usable reference.

During Bigscreen tracking, a dismissible reminder beside the eye cameras identifies a persistently hazy view. It compares fresh, open-eye images with a separate clarity reference for each eye and clears when the picture recovers. The local reference contains measurements only. The output indicator shows **Waiting for avatar**, **Native face tracking**, or **Legacy VRCFT** when using the built-in bridge.

With the built-in bridge and a native avatar, **Output → Direct gaze for native avatars** sends each eye’s direction in degrees alongside the full-face expressions. It starts off. You can switch it live and compare normal gaze and deliberate crossing in the same mirror. After switching it off, allow 10 seconds for VRChat to release direct eye control. [VRChat OSC eye tracking](https://docs.vrchat.com/docs/osc-eye-tracking)

For Bigscreen eyes, enable **Calibration → Use last fit when starting tracking** to skip the guided routine. Complete one calibration on this version first. ViewBeyond saves the fit locally when the routine finishes. Later starts can reuse its gaze center, pupil baseline, eyelid references and widening measurements. If the saved fit is missing or incompatible with the selected camera or eye models, ViewBeyond runs the routine. Use **Repeat eye calibration** whenever the headset sits differently. Fresh calibration remains the default.

Each completed fresh calibration replaces `data/eyes/last-fit.json`. Reusing the fit or interrupting a recalibration keeps that file intact. Regular desktop tracking writes one small report at `outputs/desktop-latest/tracking.json`. It records the latest run’s settings, most recent calibration result and counters. **Tune eye gestures** still saves the dated profiles you create.

For troubleshooting, start ViewBeyond with `--eye-trace` to collect numeric eye measurements for that launch. Stopping tracking replaces `outputs/desktop-latest/eye-controls.jsonl` with the most recent 20,000 frames or fewer. Camera images are never included in this trace.

Open **Mouth → Mouth ranges and smoothing** for jaw open, smile, frown, pucker, and tongue out. **Advanced expressions** shows all 45 channels. Sliders apply live and save on release. **Capture and train** and **Train from saved capture** are optional. Your new model and captures stay in the local `data/face/` tree.

**Mouth → Capture and train** guides you through eight poses in about 93 seconds with the bundled voice. Hold each pose until you hear the next one. Recording starts just after the instruction finishes and lasts eight seconds. If voice guidance is unavailable, follow the on-screen countdown.

For an off-center mouth camera, open **Tracking → Adjust framing**. Drag the box over your mouth and drag a corner to resize. The second view shows the input used for tracking and new mouth training captures. Release the pointer to save the crop, or use **Reset to full frame**.

## Connect to VRChat

The example profile enables the built-in bridge. Install the .NET 10 SDK, which includes the ASP.NET Core runtime. The checkout already includes the 13 pinned bridge DLLs under `bridge/runtime/`. Their checksums are in [bridge/runtime-sha256.json](bridge/runtime-sha256.json).

```powershell
.\tools\build_bridge.ps1
dotnet bridge/bin/Release/net10.0/ViewBeyond.Bridge.dll --profile data/face/profile --self-test
dotnet bridge/bin/Release/net10.0/ViewBeyond.Bridge.dll --profile data/face/profile --test-adapter
```

With the bridge built, close standalone VRCFaceTracking and other Baballonia copies, enable OSC in VRChat, and start tracking. ViewBeyond starts output when the camera is ready or eye calibration completes. The active avatar determines which expressions are visible. Browse the [VRChat face-tracking guide](https://creators.vrchat.com/avatars/face-tracking/) for native avatar setup.

## Add Bigscreen eye tracking

1. Install Beyond Utility through Steam and its eye tracking add-on. ViewBeyond supports the verified generic v6 DML and CPU weights. Its reference driver is **0.108.2.bd9420-alpha**. Updates with matching executable code and read-only data at the verified locations also work. Setup and normal startup keep a local copy of the verified driver executable and generic model under `data/bigscreen-runtime/`. Automatic discovery searches Steam libraries first, then uses this copy if a Steam update changes the runtime. An explicit `--driver` checks that folder directly. A first install with a different runtime needs a compatible local copy or an update adding support. [Official Beyond setup guide](https://bigscreenvr.com/mybeyond/)
2. Create `data/face/profile-bigscreen/` with the example profile renamed to `profile.json` and the verified stock mouth model beside it. Keep the recipient's own calibration files local.
3. Install the matching ViewBeyond release. In its installation folder (by default `%LOCALAPPDATA%\Programs\ViewBeyond`), open `outputs` and copy the following four directories into `outputs/` in your checkout. Keep the supplied provenance files beside the models. [ViewBeyond releases](https://github.com/lag0matic/ViewBeyond/releases)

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

5. Disable native Beyond eye tracking before opening ViewBeyond. Check the camera images, then click **Start tracking**. During the 53-second fit calibration, hold a moderate squint, relax, and blink once at each of two tones. During tracking, the camera feeds and rendered eyes appear together. To change your ranges, run **Calibration → Tune eye gestures**. Its separate left- and right-wink cues use two quick winks per side. Reliable measurements go into a dated profile you can compare with the baseline. Startup alone keeps your saved ranges.

Prerecorded guidance is optional. Copy the compatible `data/app_audio/` WAV cache and manifest from a clean ViewBeyond bundle, or run `python tools/prepare_app_audio.py --endpoint <speech-URL>` with a compatible WAV-generating endpoint you control. On-screen prompts are available without this cache.

## Build the Windows installer

Start with a fresh checkout, the source dependencies above, the .NET 10 SDK, and Inno Setup 6. Copy the four eye model directories, the stock `data/face/profile-bigscreen/faceModel.onnx`, and `data/app_audio/` from a matching release. Activate the source environment and build the executable, bridge, and installer.

```powershell
.\.venv\Scripts\Activate.ps1
python -m pip install pyinstaller==6.11.1
.\tools\build_windows_exe.ps1 -BuildOnly
.\tools\build_installer.ps1 -Version 2026.12.9 -ExeDirectory outputs/windows-exe-build/dist/ViewBeyond -BridgeDirectory outputs/windows-exe-build/bridge-win-x64
```

The installer is written to `outputs/installers/`. Packaging uses stock defaults and excludes local calibration, training captures, personal mouth weights and the local Bigscreen runtime cache.

## Source and credits

The checkout includes the desktop runtime, its focused tests, the mouth trainer, the bridge source, and the bridge's pinned DLLs. Built releases, capture and rendering experiments, and personal models and settings are excluded. Start with the [agent handoff](AGENTS.md) for code locations and offline verification.

The mouth model and trainer come from Project Babble. The integrated bridge adapts Baballonia and VRCFaceTracking. See the [Babble license](third_party/baballonia_face/LICENSE.txt), [bridge notes](bridge/IMPLEMENTATION-NOTES.md), and the license and credit files in `bridge/`.
