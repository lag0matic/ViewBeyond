import unittest
from unittest.mock import Mock, patch

from viewbeyond.desktop_app import DesktopApp


class DesktopLifecycleTests(unittest.TestCase):
    def test_optional_audio_and_diagnostics_do_not_block_eye_start(self):
        app=DesktopApp.__new__(DesktopApp);app.session_views={};app.preview_layout=Mock()
        app.eyes=app.face=app.speech=None
        app.camera_previews={}
        app.use_eyes=Mock()
        app.use_eyes.get.return_value=True
        app.use_face=Mock()
        app.use_face.get.return_value=False
        app.save_face_source=Mock()
        app.eye_config={'camera':{}}
        app.eye_device=Mock(index=1,path='device-a')
        app.dismissed_warnings=set()
        app.performance={}
        app.settings=Mock()
        app.settings.snapshot.return_value=(0,{})
        app.diagnostics=Mock()
        app.diagnostics.start.side_effect=OSError('Disk full')
        app.eyes_toggle=Mock()
        app.face_toggle=Mock()
        app.status=Mock()
        with patch('viewbeyond.desktop_app.Speech',side_effect=RuntimeError('Missing cache')), patch('viewbeyond.desktop_app.LivePipeline') as pipeline:
            app.start()
        pipeline.return_value.start.assert_called_once()
        self.assertTrue(app.auto_output_pending)
        self.assertIn('Voice guidance unavailable',app.status.set.call_args.args[0])

    def test_start_output_can_retry_a_failed_worker(self):
        app=DesktopApp.__new__(DesktopApp);app.session_views={};app.preview_layout=Mock()
        failed=Mock(error='Bridge failed',stats={})
        app.output=failed
        app.bridge_toggle=Mock()
        app.diagnostics=Mock()
        app.status=Mock()
        app.output_ready=Mock(return_value=True)
        app.save_output=Mock(return_value=True)
        app.face_profile={'output':{}}
        app.integrated=Mock()
        app.profile_path=Mock()
        app.share_build=False
        with patch('viewbeyond.desktop_app.OscOutput') as factory:
            app.start_output()
            failed.stop.assert_called_once()
            factory.return_value.start.assert_called_once()
            self.assertIs(app.output,factory.return_value)

    def test_diagnostics_failure_does_not_keep_stopped_workers_attached(self):
        app=DesktopApp.__new__(DesktopApp);app.session_views={};app.preview_layout=Mock()
        app.camera_previews={}
        app.mouth_training=Mock(capture_started=None)
        eyes=Mock()
        app.eyes=eyes
        app.face=None
        app.output=None
        app.speech=None
        app.bridge_toggle=Mock()
        app.eye_camera=Mock()
        app.eye_preview=Mock()
        app.eye_instruction=Mock()
        app.eyes_toggle=Mock()
        app.face_toggle=Mock()
        app.photos={}
        app.preview_frames={}
        app.preview_enabled={key:Mock(get=Mock(return_value=True)) for key in ('eyes','face','eye_camera')}
        app.status=Mock()
        app.settings=Mock()
        app.settings.snapshot.return_value=(0,{})
        app.diagnostics=Mock()
        app.diagnostics.summary.side_effect=OSError('Disk full')
        app.stop()
        eyes.stop.assert_called_once()
        self.assertIsNone(app.eyes)
        app.eye_camera.configure.assert_called_once_with(image='',text='Eye cameras stopped')
        app.eye_preview.configure.assert_called_once_with(image='',text='Eye preview stopped')
        app.eyes_toggle.configure.assert_called_with(state='normal')

    def test_output_detaches_even_when_its_diagnostic_write_fails(self):
        app=DesktopApp.__new__(DesktopApp);app.session_views={};app.preview_layout=Mock()
        output=Mock(stats={})
        app.output=output
        app.bridge_toggle=Mock()
        app.status=Mock()
        app.diagnostics=Mock()
        app.diagnostics.summary.side_effect=OSError('Disk full')
        app.stop_output()
        output.stop.assert_called_once()
        self.assertIsNone(app.output)
        self.assertFalse(app.auto_output_pending)
