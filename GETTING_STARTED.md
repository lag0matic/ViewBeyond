Getting started with ViewBeyond
===============================

This guide takes you from a Windows install to seeing your own blink and smile in a VRChat mirror. Start with the stock settings. You can tune them after you see how your avatar moves.

Install and connect
-------------------

1. In Steam, install Bigscreen Beyond Driver (Beyond Utility) and its eye-tracking add-on. The Windows installer includes ViewBeyond’s own models, Python and the VRChat bridge. The packaged app also checks for Bigscreen’s eye runtime at startup.
2. Download the Windows x64 installer from the latest release and run it. When upgrading, close ViewBeyond first. Setup preserves your local profiles. [ViewBeyond releases](https://github.com/lag0matic/ViewBeyond/releases/latest)
3. Connect your headset and any mouth camera you use. Turn off native eye tracking in Beyond Utility so ViewBeyond can open the eye cameras. Close Baballonia and standalone VRCFaceTracking when using the built-in bridge.
4. In VRChat, enable OSC in the Action Menu under OSC → Enabled. Choose a face-tracking avatar and stand at a mirror. VRChat uses OSC to receive the movements from ViewBeyond. [VRChat’s OSC guide](https://docs.vrchat.com/docs/osc-overview)

Check the cameras
-----------------

Open ViewBeyond from the Windows Start menu. On the Tracking page, enable Eyes and select Bigeye above the eye preview. Put the headset on as you normally wear it and check that you can see both eyes. The cameras preview before you start tracking. Choose **Eyes** and **Mouth** in the left rail to enable devices. Each preview has its own **Show** or **Hide** button. After fit calibration finishes, the two raw camera views fold away. **Avatar eyes** keeps its current setting. Select **Show** to bring either camera back for the rest of the session. Your setup views return when you stop or repeat fit calibration. A compatible saved fit folds the views on the first live eye update. With mouth-only tracking this happens on the first live mouth update. Hiding a view or minimizing the window leaves tracking and avatar output running.

For a mouth camera, select its camera address or COM port under Mouth camera settings and enable Mouth. Move your lips to check that you picked the right feed. Adjust Brightness and Rotation until you can see your mouth upright. If it sits to one side, choose Adjust framing and drag the box around it. You can leave Mouth off if you only use eyes, or clear Eyes for a mouth-only session once model setup is complete.

Start tracking
--------------

1. On the Output tab, leave “Use the built-in VRChat bridge” selected. The default address and port are ready to use.
2. On Tracking, click Start tracking. The first eye calibration takes about 53 seconds. Look straight ahead with both eyes open for the first instruction. For the squint, narrow both eyes about halfway and hold. For the blinks, blink once at each tone and reopen between them.
3. Avatar output starts automatically when eye calibration finishes, or when the mouth camera is ready in a mouth-only session. In the mirror, look left and right, blink and smile. ViewBeyond shows “Native face tracking” or “Legacy VRCFT” when it recognizes the avatar. The avatar determines which expressions are visible.

Make it feel like you
---------------------

- Skip the startup routine next time by enabling Calibration → Use last fit when starting tracking. A fresh calibration replaces the saved fit. If your gaze is off after moving the headset, choose Repeat eye calibration.
- During the halfway-squint prompt, squint both eyes comfortably and hold. ViewBeyond uses that fit to balance sustained two-eye squints when both references are usable. Reusing the last fit also reuses its halfway measurement.
- If mild squints close your avatar’s eyes, try Calibration → Tune eye gestures. Follow the squint, blink and wink cues. ViewBeyond saves reliable range changes in a dated profile, so you can switch back to Baseline. Open **Ranges and smoothing** to adjust the two handles for each eye. The cyan dot shows the live input. Raise **Rest** to ignore small movements. Raise **Full** if a small movement already produces a full expression. Use the **Smoothing** tab for jitter. Paired movements share smoothing across both eyes. Mouth smoothing applies to every mouth expression.
- Try the stock mouth model first. For a personal model, start mouth tracking and choose Mouth → Capture and train. The eight poses take about 93 seconds. Each instruction ends with “and hold.” Keep the pose until the next instruction. Training runs locally, and Use personal model lets you switch back to stock.

If something stays still
------------------------

- If a driver or model is missing, open ViewBeyond model setup from Start. If you use a custom Steam library, choose the driver folder containing BeyondHID.exe, then select Check again. Restore stock mouth model can recover the mouth model. Rerun the installer to repair the bundled eye expression models. [Bigscreen’s installation guide](https://bigscreen-inc.frontkb.com/en/articles/2700928)
- If the eye preview is blank, check that native Beyond eye tracking is off and another tracker hasn’t opened Bigeye. Reconnect the headset, click Refresh above the eye preview and select it again.
- If the preview moves but the avatar stays still, check that OSC is enabled in VRChat and the bridge recognizes the avatar. “Waiting for avatar” means ViewBeyond is still looking for it. If the bridge shows a tracking mode and only some expressions are missing, check which movements the avatar supports.
