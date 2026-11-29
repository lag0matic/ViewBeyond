# Built-in VRChat bridge

This bridge adapts the Baballonia receiver and VRCFaceTracking output. [runtime-sha256.json](runtime-sha256.json) pins the managed and native DLLs expected in `bridge/runtime/`. See the main README for how to obtain them. Original licenses and credits are included.

Local adaptations:

- A .NET 10 console host reads the active face profile and runs the bridge when the desktop app requests output. EOF or STOP shuts it down. It detects a conflicting receiver before starting.
- The OSC endpoint and prefix come from the face profile. A local VRCFT settings file is optional and read-only.
- BabbleOSC adds independent left/right brow raise, private left/right widening inputs that do not change brows, and a normalized pupil input, plus diagnostic receive/error counters. Existing face mappings remain intact.
- Imported face mutations are retained while already-shaped eye data/brow/squint controls are preserved after mutation, avoiding old eye calibration and duplicate smoothing.
- Legacy output maps the compatible parameters of the active avatar. Native output uses the 102-byte face packet, including pupil dilation and constriction from a fresh normalized sample.
- `--self-test` validates the native face encoder without starting ports. `--test-adapter` uses its own temporary loopback receiver, does not discover avatars or send to VRChat, and checks the actual OSC adapter and eye preservation.

Build with `tools/build_bridge.ps1` and the .NET 10 SDK. Loopback tests cover the adapter and packet encoding. Avatar behavior also needs verification in VRChat.
