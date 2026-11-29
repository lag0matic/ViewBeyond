from unittest.mock import Mock, patch

import pytest

from viewbeyond.face_capture import FaceCapture
from viewbeyond.live_social import LivePipeline


@pytest.mark.parametrize('factory', [FaceCapture, LivePipeline])
def test_partial_start_is_safe_to_stop(factory):
    worker = factory({})
    worker.threads[0] = Mock(ident=1, is_alive=Mock(return_value=False))
    with patch.object(worker.threads[1], 'start', side_effect=RuntimeError('Could not start thread')):
        with pytest.raises(RuntimeError, match='Could not start thread'):
            worker.start()
    assert worker.stop_event.is_set()
    worker.slot = worker.latest = object()
    worker.stop()
    worker.threads[0].join.assert_called_once()
    assert worker.slot is None and worker.latest is None


@pytest.mark.parametrize(
    ('factory', 'config', 'module', 'released_key'),
    [
        (FaceCapture, {'camera_address': '0'}, 'face_capture', 'released'),
        (
            LivePipeline, {'camera': dict(index=0, width=800, height=400, fps=90)},
            'live_social', 'camera_released',
        ),
    ],
)
def test_camera_release_failure_is_recorded(factory, config, module, released_key):
    worker = factory(config)
    camera = Mock()
    camera.isOpened.return_value = True
    camera.release.side_effect = RuntimeError('Camera release failed')
    worker.stop_event.set()
    with patch(f'viewbeyond.{module}.cv2.VideoCapture', return_value=camera):
        worker.read()
    camera.release.assert_called_once()
    assert 'Camera release failed' in worker.error
    assert not worker.stats[released_key]
