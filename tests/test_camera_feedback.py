import json
from types import SimpleNamespace
from unittest.mock import Mock,patch

import cv2
import numpy as np

from viewbeyond.bigscreen_tracking import BigscreenTracking
from viewbeyond.camera_quality import EyeCameraQuality
from viewbeyond.desktop_app import DesktopApp
from viewbeyond.eye_camera import find_camera,identity,load_camera_preference,save_camera_data
from viewbeyond.osc_output import OscOutput
from viewbeyond.live_social import LivePipeline


def test_device_identity_survives_index_change_and_refuses_substitution(tmp_path):
    device=SimpleNamespace(name='Bigeye',index=1,path='UsbA')
    pref=tmp_path/'device.json'
    assert find_camera([device],load_camera_preference(pref,'Bigeye')) is device
    save_camera_data(pref,identity(device))
    saved=load_camera_preference(pref,'Bigeye')
    other=SimpleNamespace(name='Bigeye',index=1,path='different')
    moved=SimpleNamespace(name='Bigeye',index=0,path='usba')
    assert find_camera([other,moved],saved) is moved
    assert find_camera([other],saved) is None
    assert find_camera([other,moved],{'name':'Bigeye'}) is None
    worker=LivePipeline({'camera':{'index':1,'device':saved}})
    with patch('viewbeyond.live_social.cameras',return_value=[other]),patch('viewbeyond.live_social.cv2.VideoCapture') as capture:
        worker.read()
        capture.assert_not_called()
        assert 'missing' in worker.error


def test_quality_uses_open_frames_per_side_and_recovers(tmp_path):
    path=tmp_path/'clarity.json'
    monitor=EyeCameraQuality(path)
    rng=np.random.default_rng(7)
    eye=rng.integers(25,215,size=(100,100),dtype=np.uint8)
    sharp=np.hstack([eye,eye])
    hazy=np.hstack([cv2.GaussianBlur(eye,(0,0),2),eye])
    def feed(start,n,image,closure=(0.,0.),neutral=False,active=True):
        for i in range(n):
            monitor.update((start+i)*.25,image,closure,neutral=neutral,live=not neutral,active=active)
    feed(0,12,sharp,neutral=True)
    assert np.asarray(json.loads(path.read_text())).shape==(2,2)
    monitor=EyeCameraQuality(path)
    feed(12,30,hazy,(1.,0.))
    assert not monitor.warnings()
    feed(42,12,hazy)
    feed(54,20,hazy,active=False)
    feed(74,12,hazy)
    assert not monitor.warnings()
    feed(86,12,hazy)
    assert monitor.warnings()==(('Left',1),)
    feed(98,8,sharp)
    assert not monitor.warnings()
    feed(106,23,hazy)
    assert monitor.warnings()==(('Left',2),)


def test_dismissal_applies_only_to_current_eye_and_episode():
    app=DesktopApp.__new__(DesktopApp)
    app.dismissed_warnings=set()
    app.visible_warnings=()
    app.view_deck=Mock()
    app.quality_text=Mock()
    app.quality_notice=Mock()
    app.show_camera_warnings((('Left',1),))
    app.dismiss_camera_warning()
    app.show_camera_warnings((('Left',1),('Right',1)))
    assert app.visible_warnings==(('Right',1),)
    app.show_camera_warnings((('Left',2),))
    assert app.visible_warnings==(('Left',2),)


def test_missed_center_window_recovers_before_other_gestures():
    tracker=BigscreenTracking.__new__(BigscreenTracking)
    tracker.reset()
    angles=np.zeros((2,2))
    reading=SimpleNamespace(closure=np.ones(2),uncalibrated_driver_angles=angles,pupil_size_signal=np.ones(2))
    tracker.backend=Mock(predict_resized=Mock(return_value=reading))
    tracker.network=Mock()
    with patch('viewbeyond.bigscreen_tracking.image_features'),patch('viewbeyond.bigscreen_tracking.eye_images',return_value=np.ones((2,4,4))):
        def frame(t,active=True):
            return tracker.update(None,t,t,active)
        for t in range(60):
            frame(t)
        assert tracker.reference is None and tracker.calibration_elapsed(60)==7.7
        reading.closure[:]=0.
        angles[0,0]=np.nan
        frame(60.)
        angles[0,0]=5.
        frame(60.01,False)
        assert not tracker.samples
        for i in range(20):
            t=61+i*.04
            prediction=frame(t)
        assert prediction['gaze']['left']['fresh']
        assert len(tracker.samples)==20
        assert abs(tracker.calibration_elapsed(t)-7.7)<1e-9
        frame(t+1)
        assert abs(tracker.calibration_elapsed(t+1)-8.7)<1e-9
        assert len(tracker.samples)==20


def test_bridge_headline_tracks_avatar_events_and_keeps_mode_through_other_logs():
    output=OscOutput({},None,None)
    log='info: Baballonia.Services.IntegratedVrcft.IntegratedVrcftOutputService[0] '
    output.state='Built-in bridge active'
    assert output.headline=='Waiting for avatar'
    for mode,label in [('native full-face v1','Native face tracking'),('legacy/Unified parameters','Legacy VRCFT')]:
        output.observe_bridge_line(log+'Avatar output mode: '+mode)
        output.observe_bridge_line(log+'Active avatar Someone: mapped 5 VRCFT parameters')
        assert output.headline==label
    output.observe_bridge_line(log+'Live VRChat avatar unavailable; cleared old avatar mappings')
    assert output.headline=='Waiting for avatar'
    output.integrated=False
    assert output.headline=='Sending Babble OSC'
