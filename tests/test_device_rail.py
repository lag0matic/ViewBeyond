"""Exercise the actual Tk layout and the same ready packets used by the desktop worker."""
import threading
import time
import tkinter as tk
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from viewbeyond import desktop_app as desktop


@pytest.fixture(scope="module")
def rail_window(tmp_path_factory):
    tmp_path=tmp_path_factory.mktemp("rail")
    root=Path(desktop.__file__).resolve().parents[1]
    folder=tmp_path/'data/face/profile-bigscreen'
    folder.mkdir(parents=True);(tmp_path/'configs').mkdir()
    (folder/'profile.json').write_bytes((root/'configs/mouth-profile.example.json').read_bytes())
    (tmp_path/'configs/capture.yaml').write_bytes((root/'configs/capture.example.yaml').read_bytes())
    (tmp_path/'ViewBeyond-icon.png').write_bytes((root/'ViewBeyond-icon.png').read_bytes())
    def unexpected(*args):pytest.fail('camera access in a desktop fixture')
    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(desktop,'ROOT',tmp_path)
        patch.setattr(desktop,'cameras',unexpected)
        patch.setattr(desktop,'face_serial_ports',unexpected)
        try:app=desktop.DesktopApp(bigscreen_bin='fixture',preview_on_start=False)
        except tk.TclError as e:
            if 'display' in str(e).lower():pytest.skip(str(e))
            raise
    for timer in app.root.tk.call('after','info'):app.root.after_cancel(timer)
    app.root.geometry('1000x650');app.root.update()
    yield app
    app.root.destroy()


@pytest.fixture
def ui(rail_window,tmp_path):
    app=rail_window
    app.eyes=app.face=app.output=None
    app.fold_pending=False;app.session_views.clear()
    app.preview_path=tmp_path/'data/desktop/previews.json'
    for var in app.preview_enabled.values():var.set(True)
    app.preview_layout();app.select_page('Tracking');app.root.update_idletasks()
    return app


def fake_eyes(phase='neutral',active=True):
    return SimpleNamespace(error=None,lock=threading.Lock(),reset_event=threading.Event(),
        latest={'phase':phase,'timestamp':time.perf_counter(),'active':active},calibrated=phase=='live')


def fake_mouth():
    return SimpleNamespace(error=None,stalled=False,lock=threading.Lock(),latest={'timestamp':time.perf_counter()})


def finish_eye(ui):
    ui.eyes.calibrated=True
    ui.eyes.latest.update(phase='live',active=True,timestamp=time.perf_counter())
    ui.fold_ready_views();ui.root.update_idletasks()


def test_fold_waits_for_eyes_and_keeps_manual_show_across_pause_and_pages(ui,tmp_path):
    ui.eyes=fake_eyes();ui.face=fake_mouth();ui.reset_session_views(await_ready=True)
    ui.root.update_idletasks()
    frame=np.full((12,24),91,np.uint8)
    for k,w in ui.preview_widgets.items():ui.show_image(k,w,frame)
    assert set(ui.photos)=={'eyes','face','eye_camera'}
    ui.fold_ready_views()
    assert ui.fold_pending and not ui.session_views
    ui.eyes.calibrated=True
    ui.eyes.latest.update(phase='live',active=False)
    ui.fold_ready_views();assert ui.fold_pending
    ui.eyes.latest.update(active=True,timestamp=time.perf_counter()-1)
    ui.fold_ready_views();assert ui.fold_pending
    finish_eye(ui)
    assert not ui.fold_pending and set(ui.photos)=={'eyes'}
    for key in ('eye_camera','face'):
        assert ui.view_buttons[key]['text']=='Show' and not ui.view_bodies[key].winfo_viewable()
        ui.show_image(key,ui.preview_widgets[key],frame)
        assert key not in ui.photos
    assert ui.view_buttons['eyes']['text']=='Hide' and ui.eye_preview.winfo_viewable()
    ui.view_buttons['face'].invoke()
    for page in ('Output','Calibration','Mouth','Tracking'):
        ui.select_page(page);ui.root.update_idletasks()
        assert ui.pages[page].winfo_viewable() and sum(w.winfo_viewable() for w in ui.pages.values())==1
        ui.fold_ready_views()
    assert ui.enabled_view('face') and not ui.enabled_view('eye_camera')
    ui.stop_output();ui.fold_ready_views()
    assert ui.enabled_view('face') and not ui.enabled_view('eye_camera')
    assert not (tmp_path/'data/desktop/previews.json').exists()
    ui.recalibrate()
    assert ui.fold_pending and ui.enabled_view('eye_camera') and ui.enabled_view('face')
    ui.fold_ready_views();assert ui.fold_pending # reset still pending, old live packet is ignored
    ui.eyes.reset_event.clear();finish_eye(ui)
    assert not ui.enabled_view('eye_camera') and not ui.enabled_view('face')


def test_saved_fit_first_live_update_and_saved_setup_preferences(ui):
    ui.view_buttons['eyes'].invoke();ui.view_buttons['face'].invoke()
    prefs=ui.preview_path.read_bytes()
    ui.eyes=fake_eyes('live');ui.reset_session_views(await_ready=True)
    ui.fold_ready_views()
    assert not any(ui.enabled_view(k) for k in ui.preview_widgets)
    ui.view_buttons['face'].invoke()
    assert ui.enabled_view('face') and not ui.enabled_view('eyes')
    ui.reset_session_views(await_ready=False)
    assert ui.enabled_view('eye_camera') and not ui.enabled_view('face') and not ui.enabled_view('eyes')
    assert ui.preview_path.read_bytes()==prefs


def test_mouth_only_first_live_packet_and_error_handling(ui):
    ui.face=fake_mouth();ui.reset_session_views(await_ready=True)
    ui.face.stalled=True
    ui.fold_ready_views();assert ui.fold_pending
    ui.face.stalled=False
    ui.eyes=fake_eyes();ui.eyes.error='Unavailable'
    ui.fold_ready_views();assert ui.fold_pending
    ui.eyes=None
    ui.fold_ready_views()
    assert not ui.fold_pending and not ui.enabled_view('face')
    assert ui.view_buttons['face']['text']=='Show' and ui.enabled_view('eyes')
    ui.quality_notice.pack_forget();ui.show_camera_warnings((('Left',1),))
    ui.root.update_idletasks()
    assert ui.quality_notice.winfo_viewable()


def test_brightness_drag_previews_then_saves_once(ui,monkeypatch):
    from unittest.mock import Mock
    import json
    slider=ui.brightness_slider
    ui.root.update()
    assert slider.winfo_class()=='TScale'
    assert float(slider['from'])==.1 and float(slider['to'])==5.
    lo,hi=slider.coords(.1)[0],slider.coords(5.)[0]
    assert slider.paint.coords(slider.base)[::2]==[lo,hi] and hi-lo>90
    assert slider.winfo_height()>=18
    original=ui.profile_path.read_bytes()
    save=Mock(wraps=ui.save_profile)
    monkeypatch.setattr(ui,'save_profile',save)
    x,y=map(int,slider.coords(2.))
    slider.event_generate('<Button-1>',x=x,y=y)
    x2,_=map(int,slider.coords(3.))
    slider.event_generate('<B1-Motion>',x=x2,y=y)
    assert abs(ui.face_profile['camera_transform']['Gamma']-3)<.05
    assert ui.brightness_text.get()==f'{slider.get():.2f}' and ui.brightness_dirty
    assert ui.profile_path.read_bytes()==original
    assert all(c.kwargs.get('persist') is False for c in save.call_args_list)
    slider.event_generate('<ButtonRelease-1>',x=x2,y=y)
    slider.event_generate('<FocusOut>')
    assert sum(c.kwargs.get('persist',True) for c in save.call_args_list)==1
    assert json_load_gamma(ui.profile_path)==slider.get() and not ui.brightness_dirty
    last=slider.get()
    slider.key(.01);assert json_load_gamma(ui.profile_path)==round(last+.01,2)
    slider.key(-5);assert json_load_gamma(ui.profile_path)==.1
    slider.key(5);assert json_load_gamma(ui.profile_path)==5.
    slider.state(['disabled']);slider.key(-.01)
    slider.event_generate('<Button-1>',x=x,y=y);assert slider.get()==5.
    slider.state(['!disabled'])
    slider.set(json.loads(original)['camera_transform']['Gamma']);ui.save_brightness()


def json_load_gamma(path):
    import json
    return json.loads(path.read_bytes())['camera_transform']['Gamma']


def test_theme_icons_controls_and_navigation_fit(ui):
    from tkinter import ttk
    style=ttk.Style(ui.root)
    assert 'shell' in style.layout('TButton')[0][0]
    assert len({str(b['image']) for b in ui.nav_buttons.values()})==4
    assert all(b['image'] for b in ui.nav_buttons.values())
    assert ui.face_transform_widgets[-1]['image']
    child=tk.Toplevel(ui.root)
    try:
        # Opening the eye ranges panel reapplies the shared theme to a child window.
        desktop.apply_theme(child)
        assert desktop.apply_theme(child).layout('Current.Nav.TButton')
    finally:child.destroy()
    initial=str(ui.view_buttons['eye_camera']['image'])
    ui.view_buttons['eye_camera'].invoke()
    assert ui.view_buttons['eye_camera']['text']=='Show' and str(ui.view_buttons['eye_camera']['image'])!=initial
    ui.view_buttons['eye_camera'].invoke()
    for width,height in ((1000,650),(1180,760)):
        ui.root.geometry(f'{width}x{height}');ui.root.update()
        for w in [*ui.nav_buttons.values(),*ui.view_buttons.values(),*ui.face_transform_widgets,ui.track_button]:
            x=w.winfo_rootx()-ui.root.winfo_rootx()
            y=w.winfo_rooty()-ui.root.winfo_rooty()
            assert w.winfo_viewable() and x>=0 and y>=0
            assert x+w.winfo_width()<=width and y+w.winfo_height()<=height
        assert ui.brightness_slider.winfo_width()>=100
    ui.root.geometry('1000x650')


def test_range_and_smoothing_edit_independently(ui,tmp_path):
    from viewbeyond.controls_panel import ControlsPanel
    from viewbeyond.control_filters import SettingsStore
    store=SettingsStore(tmp_path/'controls.json')
    panel=ControlsPanel(store,embedded=True,continuous_convergence=True,master=ui.root)
    try:
        panel.tree.selection_set('squint_left');ui.root.update()
        original=store.snapshot()[1]['channels']['squint_right']['input_min']
        panel.bar.move_handle(.24);panel.save()
        panel.filter_name.set(next(k for k,v in panel.groups.items() if v=='squint_left'))
        panel.show_filter();panel.mode.set('One Euro');panel.change_mode()
        cfg=store.snapshot()[1]['channels']
        assert cfg['squint_left']['input_min']==.24 and cfg['squint_right']['input_min']==original
        assert cfg['squint_left']['mode']==cfg['squint_right']['mode']=='one_euro'
        panel.slide('beta',.123);panel.save_filter()
        assert SettingsStore(tmp_path/'controls.json').snapshot()[1]['channels']['squint_right']['beta']==.123
        panel.preset.set('One Euro - steady');panel.apply_preset()
        assert SettingsStore(tmp_path/'controls.json').snapshot()[1]['channels']['squint_left']['input_min']==.24
        panel.tree.selection_set('gaze_horizontal');ui.root.update()
        panel.bar.active=1;panel.bar.move_handle(-45)
        assert panel.bar.ends[1].get()>panel.bar.center
    finally:panel.dispose()


def test_live_dot_and_fill_share_the_track(ui):
    from viewbeyond.live_scale import RangeBar
    a,b=tk.DoubleVar(ui.root,value=.2),tk.DoubleVar(ui.root,value=.8)
    bar=RangeBar(ui.root,a,b,lambda:None,lambda:None)
    bar.place(x=0,y=0,width=300,height=67)
    try:
        ui.root.update();ids=bar.find_all()
        for v in (-.3,.2,.6,.8,1.5):
            bar.set_live(v)
            l,t,r,h=bar.coords('live_dot')
            x0,y0,x1,y1=bar.coords('live_fill')
            assert (l+r)/2==x1==bar.x(v) and (t+h)/2==y0==y1==36 and x0==12
            assert ids==bar.find_all() and (a.get(),b.get())==(.2,.8)
        for missing in (None,float('nan')):
            bar.set_live(missing)
            assert all(bar.itemcget(tag,'state')=='hidden' for tag in ('live_dot','live_fill'))
    finally:bar.destroy()
