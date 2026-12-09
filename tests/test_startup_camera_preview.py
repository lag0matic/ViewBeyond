import threading
from types import SimpleNamespace
from unittest.mock import Mock, patch

import numpy as np
import pytest

from viewbeyond.desktop_app import DesktopApp
from viewbeyond.face_capture import FaceCapture
from viewbeyond.face_profile import transform
from viewbeyond.live_social import LivePipeline


@pytest.mark.parametrize('factory',[LivePipeline,FaceCapture])
def test_promoting_preview_keeps_reader_and_starts_processing_on_fresh_frames(factory):
    opened=threading.Event()
    processed=threading.Event()
    frames_at_start=[]
    def read(worker):
        with worker.lock:
            worker.slot=(11,1.,object())
            worker.stats['read']=11
        opened.set()
        worker.stop_event.wait(3)
    def process(worker):
        with worker.lock:
            frames_at_start.append((worker.slot,worker.stats['read']))
        processed.set()
    with patch.object(factory,'read',read),patch.object(factory,'process',process):
        worker=factory({})
        try:
            worker.start_preview()
            assert opened.wait(2)
            reader=worker.threads[0].ident
            assert not processed.is_set() and worker.latest is None
            worker.start()
            assert processed.wait(2) and worker.threads[0].ident==reader
            assert frames_at_start==[(None,0)]
        finally:
            worker.stop()
        assert all(not thread.is_alive() for thread in worker.threads)


@pytest.fixture
def gui(tmp_path,monkeypatch):
    app=DesktopApp.__new__(DesktopApp);app.session_views={};app.preview_layout=Mock()
    app.eyes=app.face=app.speech=app.output=None
    app.closing=app.auto_output_pending=False
    app.camera_previews={}
    app.eye_config={'camera':{'index':1}}
    app.face_profile={'camera_address':'COM6','camera_transform':
                      {'Roi':{'X':1,'Y':1,'Width':4,'Height':3},'Gamma':1.5,'UseHorizontalFlip':True}}
    app.serial=Mock(get=Mock(return_value='COM6'))
    app.use_eyes=Mock(get=Mock(return_value=True))
    app.use_face=Mock(get=Mock(return_value=True))
    app.eye_device=SimpleNamespace(index=1,name='Bigeye',path='device-a')
    monkeypatch.setattr('viewbeyond.desktop_app.cameras',lambda:[app.eye_device])
    app.camera_preference_path=tmp_path/'camera.json'
    app.camera_preference={'name':'Bigeye','path':''}
    app.camera_picker=Mock()
    app.dismissed_warnings=set()
    app.profile_path=tmp_path/'profile.json'
    app.settings=Mock(snapshot=Mock(return_value=(0,{})))
    app.photos={}
    app.preview_frames={}
    app.preview_enabled={key:Mock(get=Mock(return_value=True)) for key in ('eyes','face','eye_camera')}
    for name in ('diagnostics','status','eyes_toggle','face_toggle','face_camera_picker','eye_camera',
                 'face_preview','eye_state','face_state','eye_preview','eye_instruction','bridge_toggle'):
        setattr(app,name,Mock())
    app.performance={}
    app.mouth_training=Mock(capture_started=None)
    app.show_image=Mock()
    return app


def test_startup_displays_selected_feeds_then_promotes_without_output_or_repeat_open(gui):
    raw=np.arange(64,dtype=np.uint8).reshape(8,8)
    eye=Mock(error=None,lock=threading.Lock(),slot=(1,1.,raw))
    mouth=Mock(error=None,lock=threading.Lock(),slot=(1,1.,raw))
    with patch('viewbeyond.desktop_app.LivePipeline',return_value=eye) as eyes, \
         patch('viewbeyond.desktop_app.FaceCapture',return_value=mouth) as face, \
         patch('viewbeyond.desktop_app.Speech') as speech:
        gui.start_camera_previews()
        eye.start_preview.assert_called_once()
        mouth.start_preview.assert_called_once()
        eye.start.assert_not_called()
        mouth.start.assert_not_called()
        speech.assert_not_called()
        gui.diagnostics.start.assert_not_called()
        assert gui.output is None and not gui.output_ready() and not gui.auto_output_pending
        assert gui.show_camera_preview('eyes') is raw
        assert gui.show_image.call_args.args[-1] is raw
        assert gui.show_camera_preview('face') is raw
        np.testing.assert_array_equal(gui.show_image.call_args.args[-1],transform(raw,gui.face_profile['camera_transform']))
        gui.start()
        assert gui.eyes is eye and gui.face is mouth and not gui.camera_previews
        eyes.assert_called_once()
        face.assert_called_once()
        eye.start.assert_called_once()
        mouth.start.assert_called_once()
        assert gui.auto_output_pending and gui.output is None


def test_preview_source_changes_and_failed_reader_retry(gui):
    first,second,third=(Mock(error=None) for _ in range(3))
    with patch('viewbeyond.desktop_app.LivePipeline',side_effect=[first,second,third]) as create, \
         patch('viewbeyond.desktop_app.FaceCapture') as face,patch('viewbeyond.desktop_app.Speech'):
        gui.use_face.get.return_value=False
        gui.start_camera_previews()
        face.assert_not_called()
        gui.update_preview('eyes')
        gui.eye_device=SimpleNamespace(index=2,name='Bigeye',path='device-b')
        gui.update_preview('eyes')
        first.stop.assert_called_once()
        assert create.call_count==2 and gui.camera_previews['eyes']==(('Bigeye','device-b'),second)
        second.error='Camera busy'
        gui.start()
        second.stop.assert_called_once()
        assert gui.eyes is third and third.start.called


def test_disabled_or_closed_preview_releases_devices_without_starting_session(gui):
    with patch('viewbeyond.desktop_app.LivePipeline') as eyes,patch('viewbeyond.desktop_app.FaceCapture') as face:
        gui.start_camera_previews()
        gui.use_face.get.return_value=False
        gui.update_preview('face')
        face.return_value.stop.assert_called_once()
        assert tuple(gui.camera_previews)==('eyes',)
        assert not gui.stop() and not gui.camera_previews
        eyes.return_value.stop.assert_called_once()
        gui.diagnostics.summary.assert_not_called()
        gui.closing=True
        gui.start_camera_previews()
        assert not gui.camera_previews

@pytest.mark.parametrize('off,visible',[(True,True),(False,False)])
def test_hidden_mouth_feed_skips_display_transform_but_keeps_sensor_frame(gui,off,visible):
    raw=np.zeros((8,8),dtype='uint8')
    gui.camera_previews['face']=(None,Mock(lock=threading.Lock(),error=None,slot=(1,1.,raw)))
    gui.preview_enabled['face'].get.return_value=not off
    gui.face_preview.winfo_viewable.return_value=visible
    with patch('viewbeyond.desktop_app.transform') as convert:
        assert gui.show_camera_preview('face') is raw
    convert.assert_not_called()
    gui.show_image.assert_not_called()
