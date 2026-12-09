"""SteamVR avatar mirror. SPACE opens cameras; no camera images are saved."""
from __future__ import annotations

import argparse
import ctypes
import json
import threading
import time
from collections import deque
from contextlib import nullcontext
from pathlib import Path

import cv2
import numpy as np

from .avatar_render import draw_face, project_face
from .app_audio import CachedSpeech as Speech
from .common import ROOT, json_write, load_config, transform34, utc_stamp
from .render import GLMirror
from .social import SocialOutputs
from .partial_lids import PartialLids
from .lid_expression import LidExpressions
from .preview_calibration import PreviewCalibration
from .control_filters import SettingsStore
from .lid_range_calibration import EyeRangeCalibration
from .eye_camera import cameras, find_camera
from .camera_quality import EyeCameraQuality, reference_file
from .saved_fit import fit_identity, restore_fit, save_fit


BROW_LOWER_MODEL = ROOT/'outputs/brow-lower-specific-20261110/candidate.json'


class LivePipeline:
    """A one-frame mailbox keeps camera backlog from building up."""

    def __init__(self, config, settings_store=None, *, preview_on_demand=False):
        self.config = config
        self.settings_store=settings_store or SettingsStore()
        self.stop_event = threading.Event()
        self.reset_event = threading.Event()
        self.lock = threading.Lock()
        self.slot = None
        self.face = None
        self.preview_requested = threading.Event() if preview_on_demand else None
        self.camera_frame = None
        self.latest = None
        self.face_time = None
        self.error = None
        self.active = True
        self.manual_cross = False
        self.lid_tune_requested = threading.Event()
        self.lid_tune_result = None
        self.calibrated = False
        self.fit_message = ''
        self.prompt = None
        self.trace = deque(maxlen=20000) if config.get('record_eye_trace') else None
        self.stats = {'read': 0, 'processed': 0, 'skipped': 0,
                      'camera_images_saved': False, 'camera_released': True,'calibration_attempts':0,'calibrations':[],'trace_frames_overwritten':0}
        self.threads = [threading.Thread(target=f, daemon=True) for f in (self.read, self.process)]

    def render_preview(self, avatar, tracking, caption, status):
        # The desktop asks for a frame when its preview is visible. The VR scene
        # uses every frame and keeps the worker's default rendering behavior.
        if self.preview_requested is not None:
            if not self.preview_requested.is_set():
                return None
            self.preview_requested.clear()
        return draw_face(avatar, tracking, caption, status)

    def start_preview(self):
        self.threads[0].start()

    def start(self):
        try:
            if self.threads[0].ident is None:
                self.start_preview()
            else:
                with self.lock:
                    self.slot = None
                    self.stats['read'] = 0
            self.threads[1].start()
        except RuntimeError:
            self.stop_event.set()
            raise

    def read(self):
        camera = None
        try:
            c = self.config['camera']
            index = c['index']
            if c.get('device'):
                device = find_camera(cameras(), c['device'])
                if device is None:
                    raise RuntimeError('Eye camera missing. Refresh the camera list on the Tracking page.')
                index = device.index
            camera = cv2.VideoCapture(index, cv2.CAP_DSHOW)
            if not camera.isOpened():
                raise RuntimeError('Camera unavailable; check Beyond eye tracking is disabled')
            self.stats['camera_released'] = False
            camera.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*'MJPG'))
            for prop, key in [(cv2.CAP_PROP_FRAME_WIDTH, 'width'),
                              (cv2.CAP_PROP_FRAME_HEIGHT, 'height'), (cv2.CAP_PROP_FPS, 'fps')]:
                camera.set(prop, c[key])
            failures = 0
            while not self.stop_event.is_set():
                ok, frame = camera.read()
                if not ok:
                    failures += 1
                    if failures >= 10:
                        raise RuntimeError('Camera stopped delivering frames')
                    continue
                failures = 0
                timestamp = time.perf_counter()
                if frame.shape[:2] != (c['height'], c['width']):
                    raise RuntimeError(f'Unexpected camera dimensions: {frame.shape}')
                gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
                with self.lock:
                    self.stats['read'] += 1
                    self.slot = (self.stats['read'], timestamp, gray)
                    self.camera_frame = gray
        except Exception as error:
            self.error = repr(error)
            self.stop_event.set()
        finally:
            try:
                if camera is not None:
                    camera.release()
                self.stats['camera_released'] = True
            except Exception as error:
                self.error = self.error or f'Could not release eye camera: {error}'
                self.stop_event.set()

    def process(self):
        try:
            base = ROOT/'outputs/baseline-v3-multifit'
            from .expression_runtime import ExpressionRuntime
            expressions = ExpressionRuntime(base, ROOT/'outputs/social-intent-model-v1',
                                            ROOT/'outputs/social-intent-model-v2-centered')
            bigscreen = None
            if self.config.get('bigscreen_bin'):
                from .bigscreen_tracking import BigscreenTracking
                bigscreen = BigscreenTracking(self.config['bigscreen_bin'], base)
                self.stats['eye_backend'] = 'bigscreen'
                expressions.load_brow_lower_candidate(self.config.get('brow_lower_candidate',BROW_LOWER_MODEL))
            candidate=None
            if self.config.get('acquisition_lid_candidate'):
                from .acquisition_runtime import AcquisitionLids
                candidate=AcquisitionLids(self.config['acquisition_lid_candidate'],self.config['aperture_gap_model'])
                self.stats['acquisition_lid_candidate']=str(self.config['acquisition_lid_candidate'])
                self.stats['aperture_gap_model']=str(self.config['aperture_gap_model'])
            partial = PartialLids(ROOT/'outputs/partial-lids-v1',base) if candidate is None and bigscreen is None else None
            lid_directory=Path(self.config.get('lid_model_directory',ROOT/'outputs/lid-expression-v2'))
            lids = LidExpressions(lid_directory,base) if candidate is None and bigscreen is None else None
            self.stats['lid_model_directory']=str(self.config['acquisition_lid_candidate']) if candidate is not None else str(lid_directory)
            calibration_options={'cross_reference':self.config.get('cross_reference','existing'),'wide_reference':self.config.get('wide_reference','strict')}
            quality=None
            fit_path=self.config.get('fit_cache_path') if bigscreen is not None else None
            if bigscreen is not None:
                calibration_options['continuous_convergence'] = True
                if fit_path:
                    provenance=json.loads((ROOT/'outputs/social-intent-model-v2-centered/provenance.json').read_text())
                    identity=fit_identity(self.config['camera'],bigscreen.backend,provenance,calibration_options['wide_reference'])
                if self.config['camera'].get('device'):
                    quality=EyeCameraQuality(reference_file(ROOT/'data/eyes',self.config['camera']))
            self.stats['calibration_variants']=calibration_options.copy()
            reference_samples = []
            start = None
            last = 0
            lid_tune = None
            if bigscreen is None:
                from .tracker import Tracker
                tracker_context = Tracker(base, ROOT/'outputs/geometry-study-v1',
                    ROOT/'outputs/closure-gate-v4-open-gaze-operating-points',
                    load_config(ROOT/'configs/tracking.yaml'), lid_candidate=candidate)
            else:
                tracker_context = nullcontext(bigscreen)
            with tracker_context as tracker:
                while not self.stop_event.is_set():
                    with self.lock:
                        slot = self.slot
                    if slot is None or slot[0] == last:
                        self.stop_event.wait(.001)
                        continue
                    sequence, timestamp, gray = slot
                    self.stats['skipped'] += sequence-last-1
                    last = sequence
                    if start is None or self.reset_event.is_set():
                        reuse = start is None and not self.reset_event.is_set() and fit_path and self.config.get('reuse_fit')
                        start = timestamp
                        reference_samples = []
                        expressions.reference = None
                        with self.lock:
                            self.calibrated = False
                            self.latest = None
                        calibration = PreviewCalibration(expressions.cross.model['scale'],**calibration_options)
                        if self.stats['calibrations'] and self.stats['calibrations'][-1]['status']=='in_progress':
                            self.stats['calibrations'][-1]['status']='interrupted'
                        social = SocialOutputs(settings_store=self.settings_store)
                        if candidate is not None:candidate.neutral.reset()
                        if bigscreen is not None:bigscreen.reset()
                        if quality is not None:quality.reset_fit()
                        self.fit_message = ''
                        if reuse:
                            try:
                                saved=restore_fit(fit_path,identity,bigscreen,expressions,calibration,social)
                                social.set_squint_fit(calibration.lid_references)
                                self.fit_message=f"Using the fit saved {saved.astimezone():%d %b at %H:%M}."
                                self.stats['calibrations'].append({'status':'reused','saved':saved.isoformat(),
                                    'lid_references':calibration.lid_references,'wide_accepted':calibration.wide.accepted.copy()})
                            except (OSError, ValueError, KeyError, IndexError, TypeError, OverflowError, RecursionError) as error:
                                self.fit_message='No compatible saved fit. Follow the calibration prompts.'
                                self.stats['fit_restore_error']=str(error)
                        if not calibration.complete:
                            self.stats['calibration_attempts'] += 1
                            self.stats['calibrations'].append({'attempt':self.stats['calibration_attempts'],'status':'in_progress'})
                        lid_tune = None
                        self.lid_tune_requested.clear()
                        self.reset_event.clear()
                    elapsed = timestamp-start
                    tracking = (bigscreen.update(gray, timestamp, elapsed, self.active) if bigscreen is not None
                                else tracker.update(gray, timestamp, active=self.active))
                    if bigscreen is not None:
                        elapsed = bigscreen.calibration_elapsed(elapsed)
                    features = expressions.features(tracker.last_images, tracker.last_encoded)
                    # Match the initial neutral window used to train the centered model.
                    # Freeze it once ready; held expressions never adapt the reference.
                    sample_center = bigscreen.sampled_center if bigscreen is not None else (2.7 <= elapsed <= 7.7 and self.active)
                    if sample_center:
                        reference_samples.append(features[0].copy())
                    center_ready = bigscreen.reference is not None if bigscreen is not None else elapsed > 7.7
                    if center_ready and reference_samples:
                        if len(reference_samples) >= 20:
                            expressions.calibrate(reference_samples)
                        reference_samples.clear()
                    intent = expressions.predict_features(features)[0]
                    existing_brow_lower = intent['brow_lower']
                    candidate_brow_lower = None
                    brow_lower_source = 'existing'
                    if expressions.brow_lower_candidate is not None:
                        candidate_brow_lower = float(expressions.predict_brow_lower_candidate(features)[0])
                        intent['brow_lower'] = candidate_brow_lower
                        brow_lower_source = 'candidate'
                    stock_closure = ([tracking['eyes'][eye]['fully_closed_score'] for eye in ('left','right')]
                                     if bigscreen is not None else None)
                    valid_pose = self.active and (bigscreen is None or elapsed >= 8 or bigscreen.sampled_center)
                    phase,prompt = calibration.update(elapsed,features,valid_pose,stock_closure)
                    if bigscreen is not None and bigscreen.retry_center and phase=='neutral':
                        phase,prompt = 'neutral_retry','Relax. Look ahead.'
                    if quality is not None:
                        quality.update(timestamp,gray,stock_closure,neutral=sample_center,live=phase=='live' and lid_tune is None,
                                       active=self.active and time.perf_counter()-timestamp<=.5)
                    attempt=self.stats['calibrations'][-1]
                    if calibration.complete and attempt['status']=='in_progress':
                        if bigscreen is not None:social.set_squint_fit(calibration.lid_references)
                        attempt.update(status='complete',lid_references=calibration.lid_references,
                                       cross_accepted=calibration.accepted,cross_reason=calibration.reason,
                                       cross_quality=calibration.cross.quality,wide_accepted=calibration.wide.accepted.copy(),
                                       shadow_cross_kind=calibration.shadow_cross_kind,shadow_cross_accepted=calibration.shadow_cross_accepted,
                                       shadow_cross_reason=calibration.shadow_cross_reason,shadow_cross_quality=calibration.shadow_cross.quality,
                                       wide_reasons=calibration.wide.reasons.copy(),wide_quality=[m.quality for m in calibration.wide.eyes])
                        if fit_path:
                            try:
                                save_fit(fit_path,identity,bigscreen,expressions,calibration,social)
                                self.fit_message='Current fit saved for the next start.'
                            except (OSError, ValueError) as error:
                                self.fit_message='Tracking is ready, but this fit could not be saved.'
                                attempt['fit_save_error']=str(error)
                    gap_values=None
                    if bigscreen is not None:
                        closure=np.array([stock_closure])
                        squint=np.zeros(2)
                        lid_intent={'wink_left':0.,'wink_right':0.,'blink':0.}
                    elif candidate is not None:
                        closure=np.array([[tracking['eyes'][e]['fully_closed_score'] for e in ['left','right']]])
                        gap_values,squint=candidate.partial(tracker.last_images,elapsed,closure[0],self.active)
                        lid_intent={'wink_left':0.,'wink_right':0.,'blink':0.}
                        self.stats['gap_reference_accepted']=[r is not None for r in candidate.neutral.reference]
                        self.stats['gap_reference_samples']=[len(values) for values in candidate.neutral.samples]
                        missing=[e for e,r in zip(['left','right'],candidate.neutral.reference) if r is None]
                        if calibration.complete and candidate.neutral.finished and missing:
                            prompt+=' Squint range is unavailable for the '+(' and '.join(missing))+' eye. Relax and repeat eye calibration.'
                    else:
                        squint = partial.predict(features)[0]
                        closure,intents=lids.predict(features);lid_intent=intents[0]
                        for j,e in enumerate(['left','right']):
                            tracking['eyes'][e].update(lid_closed_score=float(closure[0,j]),
                                                      lid_close_threshold=lids.model['close_threshold'],lid_reopen_threshold=lids.model['reopen_threshold'])
                    wide = calibration.wide.predict(features)[0]
                    if bigscreen is not None and self.lid_tune_requested.is_set():
                        channels = self.settings_store.snapshot()[1]['channels']
                        limits = {key:channels[key]['input_max'] for key in ('closure_left','closure_right')}
                        lid_tune = EyeRangeCalibration(timestamp,calibration.lid_references,limits)
                        self.lid_tune_requested.clear()
                    if lid_tune is not None:
                        scores = dict(closure_left=closure[0,0], closure_right=closure[0,1],
                                      wide_left=wide[0], wide_right=wide[1],
                                      brow_lower=intent['brow_lower'])
                        tune_prompt, result = lid_tune.update(timestamp, scores, self.active)
                        if tune_prompt is not None:
                            prompt = tune_prompt
                        else:
                            with self.lock:
                                self.lid_tune_result = result
                            lid_tune = None
                    personal_score=float(calibration.cross.predict(features)[0]) if calibration.accepted else 0.
                    shadow_cross_score=float(calibration.shadow_cross.predict(features)[0]) if calibration.shadow_cross_accepted else 0.
                    raw_score=intent['cross_intent']
                    intent['cross_intent']=personal_score
                    source='per_fit' if calibration.accepted else 'off'
                    if bigscreen is not None:
                        source = 'measured'
                    elif self.manual_cross:
                        intent['cross_intent']=1.;source='manual_override'
                    if not self.active:
                        intent.update(cross_intent=0., brow_raise=0., brow_lower=0.)
                    avatar = social.update(tracking, **{k:intent[k] for k in
                                                        ['cross_intent', 'brow_raise', 'brow_lower']},
                                           cross_qualified=calibration.accepted,
                                           cross_minimum=min(1.,(calibration.cross.quality or {}).get('ordinary_maximum',1.)+.1),
                                           squint_left=float(squint[0]),squint_right=float(squint[1]),
                                           wide_left=float(wide[0]),wide_right=float(wide[1]),
                                           wink_left=lid_intent['wink_left'],wink_right=lid_intent['wink_right'],blink_intent=lid_intent['blink'])
                    caption = 'Live preview - no images saved' if calibration.complete else prompt
                    status = f"Cross {personal_score:.2f} / output {avatar['cross_amount']:.2f} | R: recalibrate | Hold C: cross | Esc: exit"
                    if bigscreen is not None:
                        status = f"Convergence output {avatar['cross_amount']:.2f} | R: recalibrate | Esc: exit"
                    if not self.active:
                        caption = 'Waiting for headset tracking / scene focus'
                    elif calibration.complete and not calibration.accepted and bigscreen is None:
                        caption='Cross reference not accepted - R: retry | C: visual comparison'
                    if self.trace is not None:
                        if len(self.trace)==self.trace.maxlen:self.stats['trace_frames_overwritten']+=1
                        self.trace.append({'elapsed':elapsed,'timestamp':timestamp,'phase':phase,'active':self.active,'cross_source':source,
                                               'global_cross_score':raw_score,'personal_cross_score':personal_score,
                                               'shadow_cross_score':shadow_cross_score,'shadow_cross_kind':calibration.shadow_cross_kind,
                                               'cross_amount':avatar['cross_amount'],'squint':squint.tolist(),
                                               'opening':[avatar['eyes'][e]['opening'] for e in ['left','right']],
                                               'squint_output':[avatar['eyes'][e].get('squint',0.) for e in ['left','right']],
                                               'closed_scores':[tracking['eyes'][e]['fully_closed_score'] for e in ['left','right']],
                                               'model_openness':[tracking['eyes'][e]['original_openness'] for e in ['left','right']],
                                               'lid_closed_scores':closure[0].tolist(),'lid_intent':lid_intent,
                                               'apparent_gap_px':None if gap_values is None else gap_values.tolist(),
                                               'gap_neutral_reference_px':None if candidate is None else candidate.neutral.reference,
                                               'wink_isolation_active':avatar['wink_isolation_active'],
                                               'controlled_closure':[social.controls.telemetry['closure_'+e]['output'] for e in ['left','right']],
                                               'cross_detection_control':social.controls.telemetry.get('cross_detection',{}).copy(),
                                               'relative_vergence_deg':tracking.get('relative_vergence_deg'),
                                               'cross_ordinary_floor':min(1.,(calibration.cross.quality or {}).get('ordinary_maximum',1.)+.1),
                                               'raw_gaze':[tracking['eyes'][e]['raw_gaze'] for e in ['left','right']],
                                               'boundary_supported':[tracking['eyes'][e]['boundary_supported'] for e in ['left','right']],
                                               'wide_raw':wide.tolist(),'wide_output':[avatar['eyes'][e]['wide'] for e in ['left','right']],
                                               'brows':[avatar['brow_raise'],avatar['brow_lower']],
                                               'brow_lower_raw':intent['brow_lower'],
                                               'brow_lower_source':brow_lower_source,
                                               'brow_lower_existing':existing_brow_lower,
                                               'brow_lower_candidate':candidate_brow_lower,
                                               'generation':self.stats['calibration_attempts']})
                        self.trace[-1]['settings_revision']=social.controls.revision
                    self.stats.update(cross_reference_accepted=calibration.accepted,cross_reference_reason=calibration.reason,
                                      cross_reference_quality=calibration.cross.quality,
                                      wide_reference_accepted=calibration.wide.accepted.copy(),wide_reference_reasons=calibration.wide.reasons.copy(),
                                      wide_reference_quality=[m.quality for m in calibration.wide.eyes])
                    face = self.render_preview(avatar, tracking, caption, status)
                    with self.lock:
                        self.calibrated = calibration.complete
                        self.prompt = prompt
                        if face is not None:
                            self.face, self.face_time = face, timestamp
                        self.latest={'timestamp':timestamp,'avatar':avatar,'phase':phase,
                                     'gaze_fresh':all(tracking['gaze'][eye]['fresh'] for eye in ('left','right')),
                                     'camera_warnings':quality.warnings() if quality is not None else (),
                                     'squint':squint.tolist(),'active':self.active}
                        self.stats['processed'] += 1
        except Exception as error:
            self.error = repr(error)
            self.stop_event.set()

    def stop(self):
        self.stop_event.set()
        deadline = time.monotonic() + 8.
        for thread in self.threads:
            if thread.ident is not None:
                thread.join(timeout=max(0., deadline-time.monotonic()))
        if any(t.is_alive() for t in self.threads):
            raise RuntimeError('Eye tracking did not stop. Try Stop tracking again or restart ViewBeyond.')
        with self.lock:
            self.slot = self.camera_frame = self.face = self.latest = self.face_time = None
            self.calibrated = False
        self.settings_store.publish({})
        if self.stats['calibrations'] and self.stats['calibrations'][-1]['status']=='in_progress':
            self.stats['calibrations'][-1]['status']='interrupted'


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--seconds', type=float, default=0, help='Auto-exit this many seconds after SPACE')
    parser.add_argument('--no-speech', action='store_true')
    parser.add_argument('--controls-only',action='store_true',help='Open desktop range/filter controls; no camera or SteamVR')
    parser.add_argument('--controls-profile',type=Path,default=ROOT/'configs/controls.json')
    args = parser.parse_args()
    settings=SettingsStore(args.controls_profile)
    if args.controls_only:
        from .controls_panel import ControlsPanel
        ControlsPanel(settings).root.mainloop()
        return
    import openvr
    if not openvr.isHmdPresent():
        parser.error('Start SteamVR first')
    config = load_config(ROOT/'configs/capture.yaml')
    config['record_eye_trace'] = True  # The standalone preview writes its own diagnostic trace.
    mirror = vr = speech = pipeline = panel = None
    diagnostic = {'camera_images_saved': False, 'preview_started': False,'controls_at_start':settings.snapshot()[1]}
    output = ROOT/'outputs'/('live-social-'+utc_stamp())
    output.mkdir(parents=True)
    try:
        speech = Speech(not args.no_speech)
        mirror = GLMirror(config)
        pygame = mirror.pygame
        pygame.display.set_caption('ViewBeyond preview | SPACE cameras | F2 controls | R calibrate | ESC exit')
        vr = openvr.init(openvr.VRApplication_Scene)
        compositor = openvr.VRCompositor()
        compositor.setTrackingSpace(openvr.TrackingUniverseStanding)
        projections = [np.array(vr.getProjectionMatrix(e,.05,100).m,float) for e in range(2)]
        eyes = [transform34(vr.getEyeToHeadTransform(e).m) for e in range(2)]
        poses = (openvr.TrackedDevicePose_t*openvr.k_unMaxTrackedDeviceCount)()
        speech.say('Avatar preview ready. Press space, then follow the calibration prompts.')
        running = True
        started = None
        last_prompt = None
        while running:
            compositor.waitGetPoses(poses,None)
            active = bool(poses[0].bPoseIsValid and poses[0].bDeviceIsConnected and compositor.canRenderScene())
            event = openvr.VREvent_t()
            while vr.pollNextEvent(event):
                if event.eventType == openvr.VREvent_Quit:
                    running = False
            for event in pygame.event.get():
                if event.type == pygame.QUIT or event.type == pygame.KEYDOWN and event.key == pygame.K_ESCAPE:
                    running = False
                if event.type == pygame.KEYDOWN and event.key == pygame.K_SPACE and pipeline is None:
                    if active:
                        pipeline = LivePipeline(config,settings)
                        pipeline.start()
                        started = time.perf_counter()
                        diagnostic['preview_started'] = True
                    else:
                        speech.say('Waiting for headset tracking and scene focus')
                if event.type == pygame.KEYDOWN and event.key == pygame.K_r and pipeline:
                    pipeline.reset_event.set()
                    last_prompt = None
                if event.type == pygame.KEYDOWN and event.key == pygame.K_F2:
                    if panel is None:
                        from .controls_panel import ControlsPanel
                        panel=ControlsPanel(settings,embedded=True)
                    else:panel.show()
            if not running:
                break
            now = time.perf_counter()
            face = None
            if pipeline:
                pipeline.active = active
                pipeline.manual_cross = bool(pygame.key.get_pressed()[pygame.K_c])
                if pipeline.error:
                    raise RuntimeError(pipeline.error)
                with pipeline.lock:
                    if pipeline.face_time is not None and now-pipeline.face_time < .3:
                        face = pipeline.face
                prompt = pipeline.prompt
                if prompt and prompt != last_prompt:
                    speech.say(prompt)
                    last_prompt = prompt
            if face is None:
                face = np.full((500,800,3),30,np.uint8)
                text = 'SPACE to start camera preview' if pipeline is None else 'Waiting for fresh camera tracking'
                cv2.putText(face,text,(50,240),cv2.FONT_HERSHEY_SIMPLEX,.7,(225,225,225),1,cv2.LINE_AA)
            r = config['render']
            mirror.upload([project_face(face,eyes[e],projections[e],r['eye_width'],r['eye_height']) for e in range(2)])
            if compositor.canRenderScene():
                for eye in range(2):
                    texture = openvr.Texture_t(ctypes.c_void_p(mirror.ids[eye]),openvr.TextureType_OpenGL,openvr.ColorSpace_Gamma)
                    compositor.submit(eye,texture)
                mirror.gl.glFlush()
            mirror.mirror()
            if panel:
                panel.pump()
                if panel.exit_requested:running=False
            if started is not None and args.seconds and now-started >= args.seconds:
                speech.say('Preview complete. You can relax.')
                speech.wait_until_idle(timeout=4)
                break
    except Exception as error:
        diagnostic['error'] = repr(error)
        raise
    finally:
        try:
            if pipeline:
                pipeline.stop()
                diagnostic.update(pipeline.stats)
                with (output/'control-trace.jsonl').open('w',encoding='utf-8') as f:
                    for row in pipeline.trace:f.write(json.dumps(row,allow_nan=False)+'\n')
        finally:
            if vr:
                openvr.shutdown()
            if mirror:
                mirror.close()
            if speech:
                speech.close()
            if panel:panel.dispose()
            diagnostic['controls_at_end']=settings.snapshot()[1]
            json_write(output/'summary.json',diagnostic)
            print('Preview summary:',output,diagnostic,flush=True)


if __name__ == '__main__':
    main()
