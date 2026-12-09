import json
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

import numpy as np
import pytest

from viewbeyond.bigscreen_tracking import BigscreenTracking
from viewbeyond.desktop_app import DesktopApp
from viewbeyond.expression_runtime import ExpressionRuntime
from viewbeyond.live_social import LivePipeline
from viewbeyond.preview_calibration import PreviewCalibration
from viewbeyond.saved_fit import restore_fit, save_fit
from viewbeyond.social import SocialOutputs


def fit_parts():
    return (SimpleNamespace(reference=None), SimpleNamespace(reference=None),
            PreviewCalibration(np.ones(1792), continuous_convergence=True), SocialOutputs())


def test_start_preference_persists_without_changing_the_current_fit(tmp_path):
    app=DesktopApp.__new__(DesktopApp)
    app.eye_config={'reuse_fit':False}
    app.fit_preference_path=tmp_path/'eyes/fit-preference.json'
    app.reuse_fit=Mock()
    app.reuse_fit.get.return_value=True
    app.status=Mock()
    app.change_fit_preference()
    assert json.loads(app.fit_preference_path.read_text()) is True and app.eye_config['reuse_fit'] is True
    app.reuse_fit.get.return_value=False
    with patch('viewbeyond.desktop_app.save_camera_data',side_effect=OSError('read only')):
        app.change_fit_preference()
    app.reuse_fit.set.assert_called_once_with(True)
    assert app.eye_config['reuse_fit'] is True


def test_snapshot_round_trip_and_invalid_cache_is_atomic(tmp_path):
    path = tmp_path/'fit.json'
    tracker, expressions, calibration, social = fit_parts()
    tracker.reference = np.array([[-13, 7], [11, 5]])
    expressions.reference = np.linspace(-1, 1, 1792)
    social.pupils['left']['reference'] = .64
    calibration.lid_references = {'left':None, 'right':dict(rest=.12, squint=.35, recovery=.14, blink_peaks=[.96,.98])}
    calibration.complete = True
    wide = calibration.wide
    wide.accepted[1] = True
    wide.reasons[0] = 'Overlapping poses'
    wide.eyes[1].reference = np.linspace(.10,.25,896)
    wide.eyes[1].direction = np.ones(896)/896
    wide.offset[1], wide.span[1] = .35, .6
    save_fit(path, 'identity', tracker, expressions, calibration, social)
    incoming = fit_parts()
    restore_fit(path, 'identity', *incoming)
    new_tracker, new_expressions, new_cal, new_social = incoming
    np.testing.assert_array_equal(new_tracker.reference,tracker.reference)
    np.testing.assert_array_equal(new_expressions.reference,expressions.reference)
    samples=np.random.default_rng(235).normal(size=(6,1792))
    np.testing.assert_array_equal(new_cal.wide.predict(samples),wide.predict(samples))
    assert new_cal.wide.reasons == wide.reasons and new_cal.lid_references == calibration.lid_references
    assert new_social.pupils['left']['reference']==.64 and new_social.pupils['right']['reference'] is None
    assert new_cal.update(0,samples[:1])[0]=='live'
    with pytest.raises(ValueError): restore_fit(path,'other camera',*fit_parts())
    original=json.loads(path.read_text())
    original['eyes'][1]['direction']=[float('nan')]*896
    path.write_text(json.dumps(original))
    fresh=fit_parts()
    with pytest.raises(ValueError): restore_fit(path,'identity',*fresh)
    assert fresh[0].reference is None and fresh[1].reference is None and not fresh[2].complete
    assert fresh[3].pupils['left']['reference'] is None


def test_tracking_worker_saves_reuses_and_can_recalibrate(tmp_path):
    from viewbeyond import live_social as live
    scale=np.ones(1792)
    device={'name':'test camera','path':'test-1'}
    cache=tmp_path/'data/eyes/last-fit.json'
    provenance=tmp_path/'outputs/social-intent-model-v2-centered/provenance.json'
    provenance.parent.mkdir(parents=True)
    provenance.write_text(json.dumps(dict(model_sha256='cross',baseline_checkpoint_sha256='encoder')))

    class Expressions:
        cross=SimpleNamespace(model={'scale':scale})
        brow_lower_candidate=None
        calibrate=ExpressionRuntime.calibrate
        def load_brow_lower_candidate(self, _): pass
        def features(self, _,encoded): return encoded
        def predict_features(self,_): return [dict(brow_raise=0.,brow_lower=.1,cross_intent=0.)]

    def run(reuse, seconds, *, repeat=False, record_trace=False, preview_on_demand=False):
        config=dict(bigscreen_bin='fixture',camera=dict(device=device,width=800,height=400),
                    reuse_fit=reuse,fit_cache_path=cache,record_eye_trace=record_trace)
        worker=LivePipeline(config,preview_on_demand=preview_on_demand)
        gray=np.zeros((1,1),np.uint8)
        worker.slot=(1,100.,gray)

        class TrackerFixture(BigscreenTracking):
            def __init__(self,*_):
                self.backend=SimpleNamespace(model_path=Path('et-generic-v6-dml.model'),geometry=np.zeros((2,14)))
                self.reset()
            def update(self,gray,timestamp,elapsed,active):
                index=worker.slot[0]
                self.sampled_center=self.reference is None and 2.7<=elapsed<=7.7
                if self.reference is None and elapsed>=7.7: self.reference=np.array([[3.,1.],[-3.,1.]])
                self.last_images=None
                self.last_encoded=np.full((1,1792),2. if 41.5<=elapsed<48 else .1)
                closure=.06
                if 21<=elapsed<27:closure=.4
                if 36.8<=elapsed<37 or 39.4<=elapsed<39.6:closure=.97
                eyes={e:dict(raw_gaze=[0.,0.],fully_closed_score=closure,original_openness=1.-closure,
                             stock_pupil_size=.6,boundary_supported=True,source='bigscreen',continuous_lid=True)
                      for e in ('left','right')}
                gaze={e:dict(fresh=self.reference is not None,gaze=[0.,0.]) for e in eyes}
                if repeat and index==2:worker.reset_event.set()
                if index>=seconds*20:worker.stop_event.set()
                else:worker.slot=(index+1,100.+index/20,gray)
                return dict(timestamp=timestamp,eyes=eyes,gaze=gaze,relative_vergence_deg=0.)

        with patch.object(live,'ROOT',tmp_path),patch('viewbeyond.expression_runtime.ExpressionRuntime',return_value=Expressions()), \
                patch('viewbeyond.bigscreen_tracking.BigscreenTracking',TrackerFixture), \
                patch.object(live,'draw_face',return_value=None),patch.object(live,'EyeCameraQuality'):
            worker.process()
        assert worker.error is None, worker.error
        return worker

    first=run(True,54)
    assert cache.exists() and first.calibrated and first.stats['calibration_attempts']==1
    assert first.stats['calibrations'][0]['wide_accepted']==[True,True]
    assert first.stats['calibrations'][0]['lid_references']['left'] is not None
    frozen=cache.read_bytes()
    resumed=run(True,.05)  # One frame is enough to start live with the saved fit.
    assert resumed.stats['calibration_attempts']==0 and resumed.stats['calibrations'][0]['status']=='reused'
    assert resumed.trace is None and resumed.latest['phase']=='live' and resumed.latest['gaze_fresh']
    assert resumed.latest['avatar']['measured_pupil'] is not None
    hidden=run(True,.05,preview_on_demand=True)
    assert hidden.face is None and hidden.face_time is None
    assert hidden.stats['processed']==resumed.stats['processed']>0
    assert hidden.latest['avatar']==resumed.latest['avatar']
    assert cache.read_bytes()==frozen
    traced=run(True,.05,record_trace=True)
    assert traced.trace.maxlen==20000 and traced.trace[0]['phase']=='live'
    retry=run(True,1,repeat=True)
    assert [r['status'] for r in retry.stats['calibrations']]==['reused','in_progress']
    assert retry.latest['phase']=='neutral' and not retry.calibrated and cache.read_bytes()==frozen
    assert run(False,1).latest['phase']=='neutral'
    device['path']='another-camera'
    assert run(True,1).latest['phase']=='neutral' and cache.read_bytes()==frozen
    cache.write_text('{')
    assert run(True,1).latest['phase']=='neutral'
