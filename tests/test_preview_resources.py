"""Display choices affect desktop drawing only."""
import sys
import subprocess
import tkinter as tk
from unittest.mock import Mock,patch

import numpy as np
import pytest

from viewbeyond.desktop_app import DesktopApp,load_preview_options
from viewbeyond.desktop_theme import update_photo
from viewbeyond.preview_calibration import PreviewCalibration


def test_startup_defers_inference_libraries():
    subprocess.run([sys.executable,'-c',
        "import sys; import viewbeyond.desktop_app; assert not {'torch','onnxruntime'}.intersection(sys.modules)"],
        check=True)


def test_preview_options_default_on_and_ignore_malformed_values(tmp_path):
    p=tmp_path/'options.json'
    for value in (None,'[1]','corrupt','{"eyes":0,"face":"false"}'):
        if value is not None:p.write_text(value)
        assert all(load_preview_options(p).values())
    p.write_text('{"eye_camera":false,"face":true}')
    assert load_preview_options(p)==dict(eye_camera=False,face=True,eyes=True)


def test_display_choice_persists_without_restarting_tracking(tmp_path):
    app=DesktopApp.__new__(DesktopApp)
    app.preview_path=tmp_path/'data/desktop/previews.json'
    app.preview_enabled={key:Mock(get=Mock(return_value=key!='eye_camera')) for key in ('eyes','face','eye_camera')}
    app.icons={"eye":"visible","eye-off":"hidden"};app.session_views={};app.eyes=Mock();app.face=None;app.source_rows={};app.avatar_idle=Mock()
    keys=('eye_camera','eyes','face')
    app.preview_widgets={k:Mock() for k in keys}
    app.view_bodies={k:Mock() for k in keys};app.view_heads={k:Mock() for k in keys}
    app.view_buttons={k:Mock() for k in keys};app.view_deck=Mock()
    keep=object()
    app.photos=dict(eye_camera=object(),face=keep)
    app.preview_frames=app.photos.copy()
    app.change_display('eye_camera')
    assert load_preview_options(app.preview_path)==dict(eye_camera=False,eyes=True,face=True)
    assert app.photos==app.preview_frames==dict(face=keep)
    app.preview_widgets['eye_camera'].configure.assert_called_once_with(image='',text='Preview hidden')


def test_tk_grayscale_color_and_resize_reuse_one_image():
    try:
        root=tk.Tk()
    except tk.TclError as e:
        pytest.skip(str(e))
    try:
        root.withdraw()
        gray=np.arange(24,dtype=np.uint8).reshape(4,6)[:,::2]
        photo=update_photo(gray)
        def pixel(image,x=0,y=0):
            return tuple(map(int,root.tk.splitlist(root.tk.call(str(image),'get',x,y))))
        assert pixel(photo,2,1)==(10,10,10)
        frames=root.tk.call('image','names')
        assert update_photo(gray+1,photo) is photo
        assert pixel(photo,2,1)==(11,11,11)
        assert root.tk.call('image','names')==frames
        bgr=np.array([[[11,29,93],[1,2,3]]],dtype='uint8')
        color=update_photo(bgr,photo)
        assert (color.width(),color.height())==(2,1) and pixel(color)==(93,29,11)
        assert update_photo(bgr+1,color) is color and pixel(color)==(94,30,12)
    finally:
        root.destroy()


@pytest.mark.parametrize('continuous',[True,False])
def test_completed_calibration_discards_only_collection_buffers(continuous):
    fit=PreviewCalibration(np.ones(1792),continuous_convergence=continuous)
    for name in ('neutral','ordinary','positive','recovery','wide_samples'):
        getattr(fit,name).extend([np.zeros(1792,np.float32)]*12)
    with patch.object(fit.wide,'fit') as wide:
        assert fit.update(65,None)[0]=='live'
        assert fit.update(66,None)[0]=='live'
        wide.assert_called_once()
    assert fit.complete
    assert not any(getattr(fit,k) for k in ('neutral','ordinary','positive','recovery','wide_samples'))
    if continuous:
        assert not fit.startup_lids.samples
        assert set(fit.lid_references)=={'left','right'}
