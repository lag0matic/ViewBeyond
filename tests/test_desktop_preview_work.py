from unittest.mock import MagicMock, Mock, patch

from viewbeyond.desktop_app import DesktopApp
from viewbeyond.live_social import LivePipeline


def test_display_requests_coalesce_without_changing_vr_preview():
    desktop = LivePipeline({}, preview_on_demand=True)
    vr = LivePipeline({})
    args = ({}, {}, "Ready", "")
    with patch("viewbeyond.live_social.draw_face", return_value=object()) as draw:
        assert desktop.render_preview(*args) is None
        desktop.preview_requested.set()
        desktop.preview_requested.set()
        assert desktop.render_preview(*args) is draw.return_value
        assert desktop.render_preview(*args) is None
        desktop.preview_requested.set()
        assert desktop.render_preview(*args) is draw.return_value
        for _ in range(3):
            assert vr.render_preview(*args) is draw.return_value
        assert draw.call_count == 5


def test_refresh_only_updates_button_appearance_and_state():
    # Assigning a callable to a Tk command option here leaks a new Tcl command every poll.
    app = MagicMock()
    app.closing = app.auto_output_pending = False
    app.eyes = app.face = app.framing = app.mouth_controls = None
    app.camera_previews = {}
    app.get_face.return_value = None
    for output in (None, Mock(error=None), Mock(error="disconnected")):
        app.output = output
        DesktopApp.poll(app)
    for button in (app.track_button, app.output_button):
        assert button.configure.call_count == 3
        assert all("command" not in call.kwargs for call in button.configure.call_args_list)


def test_tracking_and_output_buttons_follow_current_state():
    app = Mock(eyes=None, face=None, output=None)
    DesktopApp.toggle_tracking(app)
    app.start.assert_called_once()
    app.face = object()
    DesktopApp.toggle_tracking(app)
    app.stop.assert_called_once()
    DesktopApp.toggle_output(app)
    app.output = Mock(error=None)
    DesktopApp.toggle_output(app)
    app.output.error = "disconnected"
    DesktopApp.toggle_output(app)
    assert app.start_output.call_count == 2
    app.stop_output.assert_called_once()
