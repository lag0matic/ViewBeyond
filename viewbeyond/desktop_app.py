"""Combined ViewBeyond desktop with imported Baballonia face tracking."""
from __future__ import annotations
import argparse,copy,ipaddress,json,math,re,shutil,subprocess,time,tkinter as tk
from datetime import date
from pathlib import Path
from tkinter import filedialog,ttk
import cv2
from .common import ROOT,config_hash,load_config,json_write
from .control_filters import CHANNELS, SettingsStore, bigscreen_control_profile, validate as validate_controls
from .lid_range_calibration import EXPRESSION_CHANNELS
from .desktop_theme import BrightnessScale,apply_theme,update_photo,PANEL,TEXT,MUTED,CYAN,LINE
from .face_profile import FaceRunner,transform,validate_profile,FACE_NAMES
from .face_framing import MouthFraming
from .face_capture import FaceCapture,face_serial_ports
from .eye_camera import cameras, find_camera, identity, load_camera_preference, save_camera_data
from .mouth_training_job import MouthTrainingJob
from .live_social import LivePipeline
from .osc_output import BUNDLED_BRIDGE, OscOutput
from .app_audio import CachedSpeech as Speech
from .run_diagnostics import RunDiagnostics


PREVIEW_LABELS = {'eye_camera':'Eye cameras','face':'Mouth camera','eyes':'Avatar eyes'}


def load_preview_options(path):
    try:
        saved=json.loads(path.read_text(encoding='utf-8'))
    except (OSError,ValueError):
        saved={}
    if not isinstance(saved,dict):
        saved={}
    return {name:saved.get(name) is not False for name in PREVIEW_LABELS}


MOUTH_BASIC_CHANNELS = {
    'jawOpen': 'Jaw open',
    'mouthSmileLeft': 'Smile left',
    'mouthSmileRight': 'Smile right',
    'mouthFrownLeft': 'Frown left',
    'mouthFrownRight': 'Frown right',
    'mouthPucker': 'Pucker',
    'tongueOut': 'Tongue out',
}


class DesktopApp:
    def __init__(self,lid_model='current',cross_reference='existing',wide_reference='strict',bigscreen_bin=None,*,preview_on_start=True,eye_trace=False):
        face_folder = 'profile-bigscreen' if bigscreen_bin else 'profile'
        self.profile_path=ROOT/'data/face'/face_folder/'profile.json'
        self.face_profile=validate_profile(json.loads(self.profile_path.read_text()))
        self.framing = None
        self.share_build = (ROOT/'SHARE-PACKAGE.json').is_file()
        self.legacy_share_build = self.share_build and not BUNDLED_BRIDGE.is_file()
        self.face_model_label = 'Stock Babble face model' if self.face_profile['model'] == 'faceModel.onnx' else 'Personal face model'
        self.eye_config=load_config(ROOT/'configs/capture.yaml')
        self.eye_config['record_eye_trace']=eye_trace
        profile_name = 'controls-bigscreen.json' if bigscreen_bin else (
            'controls-acquisition.json' if lid_model == 'acquisition' else 'controls.json')
        profile_path = ROOT/'configs'/profile_name
        self.settings=SettingsStore(profile_path)
        if bigscreen_bin:
            self.eye_config['bigscreen_bin'] = str(bigscreen_bin)
            self.eye_config['fit_cache_path'] = ROOT/'data/eyes/last-fit.json'
            self.fit_preference_path = ROOT/'data/eyes/fit-preference.json'
            try:
                self.eye_config['reuse_fit'] = json.loads(self.fit_preference_path.read_text()) is True
            except (OSError, ValueError):
                self.eye_config['reuse_fit'] = False
            self.tuned_profiles = ROOT/'configs/eye-tunes'
            if not profile_path.exists():
                self.settings.replace(bigscreen_control_profile())
        elif lid_model=='acquisition' and not profile_path.exists():
            from .acquisition_runtime import candidate_control_profile
            existing=SettingsStore(ROOT/'configs/controls.json').snapshot()[1]
            self.settings.replace(candidate_control_profile(existing))
            self.settings.save()
        self.lid_model=lid_model
        lid_directories={'current':'lid-expression-v2','augmented':'lid-expression-v3-augmented','acquisition':'lid-expression-v2'}
        self.eye_config['lid_model_directory']=str(ROOT/'outputs'/lid_directories[lid_model])
        if lid_model=='acquisition' and not bigscreen_bin:
            self.eye_config.update(acquisition_lid_candidate=str(ROOT/'outputs/eye-candidate-20261103-v1'),
                                   aperture_gap_model=str(ROOT/'outputs/eye-aperture-landmark-study-20261103-v3'))
        self.eye_config.update(cross_reference=cross_reference,wide_reference=wide_reference)
        self.eyes=None;self.face=None;self.output=None;self.speech=None;self.controls=None;self.last_prompt=None
        self.camera_previews = {}
        self.auto_output_pending = False
        self.fold_pending = False
        self.session_views = {}
        self.mouth_controls = None
        self.lid_tune_start_ranges = None
        self.root=tk.Tk();self.root.title('ViewBeyond');self.root.geometry('1180x760');self.root.minsize(1000,650)
        if (ROOT/'ViewBeyond.ico').is_file():
            self.root.iconbitmap(default=str(ROOT/'ViewBeyond.ico'))
        elif (ROOT/'ViewBeyond-icon.png').is_file():
            self.app_icon = tk.PhotoImage(file=str(ROOT/'ViewBeyond-icon.png'))
            self.root.iconphoto(True,self.app_icon)
        apply_theme(self.root);self.icons=self.root.ui_icons;self.root.protocol('WM_DELETE_WINDOW',self.close);self.root.bind('<F2>',lambda e:self.eye_controls())
        self.root.bind('<Escape>',lambda e:self.close());self.closing=False
        self.root.option_add('*Menu.background',PANEL);self.root.option_add('*Menu.foreground',TEXT)
        self.status=tk.StringVar()
        self.eye_state=tk.StringVar(value='Eyes stopped')
        self.eye_instruction=tk.StringVar()
        self.dismissed_warnings=set()
        self.visible_warnings=()
        self.face_state=tk.StringVar(value='Mouth stopped')
        self.output_state=tk.StringVar(value='Output stopped')
        self.use_eyes=tk.BooleanVar(value=True);self.use_face=tk.BooleanVar(value=bool(self.face_profile['camera_address']))
        self.integrated=tk.BooleanVar(value=not self.legacy_share_build and self.face_profile['output']['integrated_bridge'])
        self.serial=tk.StringVar(value=self.face_profile['camera_address'])
        self.camera_preference_path=ROOT/'data/eyes/camera.json'
        self.camera_preference=load_camera_preference(self.camera_preference_path,self.eye_config['camera'].get('expected_name','Bigeye'))
        self.eye_devices=[]
        self.eye_device=None
        self.face_expression=tk.StringVar(value='jawOpen');self.face_fields={};self.photos={}
        self.preview_frames={}
        self.preview_path=ROOT/'data/desktop/previews.json'
        self.preview_enabled={key:tk.BooleanVar(value=value) for key,value in load_preview_options(self.preview_path).items()}
        shell=ttk.Frame(self.root);shell.pack(fill='both',expand=True)
        rail=ttk.Frame(shell,style='Rail.TFrame',padding=(10,19),width=154)
        rail.pack(side='left',fill='y');rail.pack_propagate(False)
        brand=ttk.Frame(rail,style='Rail.TFrame');brand.pack(fill='x',padx=4,pady=(0,24))
        icon=ROOT/'ViewBeyond-icon.png'
        if icon.is_file():
            source=tk.PhotoImage(master=self.root,file=str(icon))
            self.brand_icon=source.subsample(max(1,math.ceil(source.width()/28)))
            ttk.Label(brand,image=self.brand_icon,style='RailBrand.TLabel').pack(side='left',padx=(0,5))
        ttk.Label(brand,text='ViewBeyond',style='RailBrand.TLabel').pack(side='left')
        brand_text=int(self.root.tk.call('font','measure',ttk.Style(self.root).lookup('RailBrand.TLabel','font'),'ViewBeyond'))
        rail.configure(width=max(160,brand_text+(self.brand_icon.width() if icon.is_file() else 0)+48))
        ttk.Separator(shell,orient='vertical').pack(side='left',fill='y')
        outer=ttk.Frame(shell,padding=(19,15));outer.pack(side='left',fill='both',expand=True)
        footer=ttk.Frame(outer);footer.pack(side='bottom',fill='x',pady=(8,0))
        ttk.Separator(footer).pack(fill='x')
        status_line=ttk.Label(footer,textvariable=self.status,style='Muted.TLabel')
        status_line.pack(fill='x',pady=(6,0))
        footer.bind('<Configure>',lambda event:status_line.configure(wraplength=max(1,event.width)))
        content=ttk.Frame(outer);content.pack(fill='both',expand=True)
        content.rowconfigure(0,weight=1);content.columnconfigure(0,weight=1)
        self.pages={};self.nav_buttons={};self.page=None
        for name in ('Tracking','Calibration','Mouth','Output'):
            self.pages[name]=ttk.Frame(content)
            button=ttk.Button(rail,text=name,image=self.icons[name],compound='left',style='Nav.TButton',command=lambda n=name:self.select_page(n))
            button.pack(fill='x',pady=2);self.nav_buttons[name]=button
        ttk.Separator(rail).pack(fill='x',pady=(20,10))
        ttk.Label(rail,text='DEVICES',style='RailCaption.TLabel').pack(anchor='w',padx=9,pady=(0,5))
        self.eyes_toggle=ttk.Checkbutton(rail,text='Eyes',style='Rail.TCheckbutton',variable=self.use_eyes,
                                         command=lambda:self.update_preview('eyes'))
        self.face_toggle=ttk.Checkbutton(rail,text='Mouth',style='Rail.TCheckbutton',variable=self.use_face,
                                         command=lambda:self.update_preview('face'))
        for button in (self.eyes_toggle,self.face_toggle):button.pack(fill='x',pady=2)
        self.tracking_page();self.eyes_page();self.mouth_page();self.output_page();self.select_page('Tracking')
        self.diagnostics=RunDiagnostics(ROOT/'outputs/desktop-latest/tracking.json')
        self.settings.on_change=self.log_settings
        if preview_on_start:
            self.root.after_idle(self.start_camera_previews)
        self.root.after(50,self.poll)

    def title(self,parent,text,description=''):
        ttk.Label(parent,text=text,font=('Segoe UI',15,'bold')).pack(anchor='w',pady=(0,8))
        if description:ttk.Label(parent,text=description,style='Muted.TLabel',wraplength=1000).pack(anchor='w',pady=(0,15))

    def select_page(self,name):
        if self.page==name:return
        if self.page is not None:
            self.pages[self.page].grid_remove()
            self.nav_buttons[self.page].configure(style='Nav.TButton')
        self.page=name;self.pages[name].grid(row=0,column=0,sticky='nsew')
        self.nav_buttons[name].configure(style='Current.Nav.TButton')

    def tracking_page(self):
        p=self.pages['Tracking']
        top=ttk.Frame(p);top.pack(fill='x',pady=(0,10))
        self.session_title=tk.StringVar(value='Camera check');self.session_note=tk.StringVar(value='Cameras stopped')
        title=ttk.Frame(top);title.pack(side='left',fill='x',expand=True)
        self.session_marker=ttk.Label(title,textvariable=self.session_note,style='Session.TLabel',
                                      image=self.icons['status-idle'],compound='left')
        self.session_marker.pack(anchor='w')
        ttk.Label(title,textvariable=self.session_title,style='Title.TLabel').pack(anchor='w')
        self.track_button=ttk.Button(top,text='Start tracking',image=self.icons['play'],compound='left',style='Accent.TButton',command=self.toggle_tracking)
        self.track_button.pack(side='right')
        self.output_button=ttk.Button(top,text='Resume output',image=self.icons['play'],compound='left',command=self.toggle_output)
        self.output_button_visible=False
        settings=ttk.Frame(p);settings.pack(side='bottom',fill='x',pady=(10,0))
        ttk.Separator(settings).pack(fill='x',pady=(0,7))
        self.face_camera_controls(settings)
        self.quality_notice=ttk.Frame(p);self.quality_notice.pack(fill='x',pady=(0,5))
        self.quality_text=ttk.Label(self.quality_notice,wraplength=570)
        self.quality_text.pack(side='left',fill='x',expand=True)
        ttk.Button(self.quality_notice,text='Dismiss',command=self.dismiss_camera_warning).pack(side='right')
        self.quality_notice.pack_forget()
        deck=self.view_deck=ttk.Frame(p);deck.pack(fill='both',expand=True)
        deck.columnconfigure(0,weight=2,uniform='source');deck.columnconfigure(1,weight=1,uniform='source')
        self.view_buttons={};self.preview_widgets={};self.view_bodies={};self.view_heads={}
        self.source_rows={};self.source_tags={};self.camera_name=tk.StringVar()
        for key,col in [('eye_camera',0),('face',1),('eyes',0)]:
            avatar=key=='eyes'
            pad=(0,8) if col==0 else (0,0)
            h=ttk.Frame(deck,padding=(12,9),style='Paneltop.TFrame')
            h.grid(row=2 if avatar else 0,column=col,sticky='nsew',padx=pad,pady=(8 if avatar else 0,0))
            self.view_heads[key]=h
            first=ttk.Frame(h,style='Card.TFrame');first.pack(fill='x')
            ttk.Label(first,text=PREVIEW_LABELS[key],style='Card.TLabel').pack(side='left')
            button=ttk.Button(first,style='View.TButton',compound='left',command=lambda k=key:self.toggle_view(k))
            button.pack(side='right');self.view_buttons[key]=button
            if avatar:
                self.avatar_idle=ttk.Label(first,text='Available when tracking starts',style='CardNote.TLabel')
            else:
                self.source_tags[key]=ttk.Label(first,style='CardNote.TLabel',
                    textvariable=self.camera_name if key=='eye_camera' else self.serial)
                row=ttk.Frame(h,style='Card.TFrame');row.pack(fill='x',pady=(4,0));self.source_rows[key]=row
                if key=='eye_camera':
                    self.refresh_camera_button=ttk.Button(row,text='Refresh',image=self.icons['refresh'],compound='left',style='View.TButton',command=self.refresh_eye_camera)
                    self.refresh_camera_button.pack(side='right',padx=(6,0))
                    self.camera_picker=ttk.Combobox(row,width=15,state='readonly',textvariable=self.camera_name)
                    self.camera_picker.pack(side='left',fill='x',expand=True)
                    self.camera_picker.bind('<<ComboboxSelected>>',self.select_eye_camera)
                else:
                    ttk.Label(row,text='Port',style='CardNote.TLabel').pack(side='left',padx=(0,6))
                    self.face_camera_picker=ttk.Combobox(row,textvariable=self.serial,width=9,postcommand=self.refresh_face_ports)
                    self.face_camera_picker.pack(side='left',fill='x',expand=True)
                    for event in ('<<ComboboxSelected>>','<Return>','<FocusOut>'):
                        self.face_camera_picker.bind(event,self.save_face_source)
            body=ttk.Frame(deck,padding=(2,0,2,10),style='Panelbottom.TFrame')
            body.grid(row=3 if avatar else 1,column=col,sticky='nsew',padx=pad)
            body.columnconfigure(0,weight=1);body.rowconfigure(0,weight=1)
            self.view_bodies[key]=body
            self.preview_widgets[key]=self.camera_view(body,0,0,PREVIEW_LABELS[key]+' stopped')
            if key=='eye_camera':
                labels=ttk.Frame(body,style='Card.TFrame');labels.grid(row=1,column=0,sticky='ew')
                for i,text in enumerate(('Left eye','Right eye')):
                    labels.columnconfigure(i,weight=1,uniform='eyes')
                    ttk.Label(labels,text=text,anchor='center',style='CardNote.TLabel').grid(row=0,column=i,sticky='ew')
        self.eye_camera=self.preview_widgets['eye_camera'];self.face_preview=self.preview_widgets['face']
        self.eye_preview=self.preview_widgets['eyes']
        self.prompt_label=ttk.Label(p,textvariable=self.eye_instruction,foreground=CYAN,wraplength=700)
        self.preview_layout()

    def enabled_view(self,key):
        if key in self.session_views:return self.session_views[key]
        return self.preview_enabled[key].get()

    def toggle_view(self,key):
        value=not self.enabled_view(key)
        if key in self.session_views:
            self.session_views[key]=value
            self.preview_layout()
        else:
            self.preview_enabled[key].set(value);self.change_display(key)

    def preview_layout(self):
        visible={key:self.enabled_view(key) for key in PREVIEW_LABELS}
        # The inactive avatar needs only its header. Device names replace locked
        # camera pickers in a session. All three visibility controls stay reachable.
        tracking=bool(self.eyes or self.face)
        for key,row in self.source_rows.items():
            if tracking:
                row.pack_forget();self.source_tags[key].pack(side='left',padx=8)
            else:
                self.source_tags[key].pack_forget();row.pack(fill='x',pady=(4,0))
        if not self.eyes and visible['eyes']:
            self.avatar_idle.pack(side='left',padx=10)
        else:self.avatar_idle.pack_forget()
        for key,shown in visible.items():
            self.view_buttons[key].configure(text='Hide' if shown else 'Show',image=self.icons['eye' if shown else 'eye-off'])
            self.view_heads[key].configure(style='Paneltop.TFrame' if shown and (key!='eyes' or self.eyes) else 'Panelboth.TFrame')
            if shown and (key!='eyes' or self.eyes):
                widget=self.preview_widgets[key]
                if widget.cget('text')=='Preview hidden':
                    worker=self.eyes if key!='face' else self.face
                    reader='face' if key=='face' else 'eyes'
                    waiting=worker is not None or (key!='eyes' and reader in self.camera_previews)
                    widget.configure(text='Waiting for frames' if waiting else PREVIEW_LABELS[key]+' stopped')
                self.view_bodies[key].grid()
            else:
                if not shown or key in self.photos:self.clear_image(key,self.preview_widgets[key],'Preview hidden')
                self.view_bodies[key].grid_remove()
        raw=visible['eye_camera'] or visible['face']
        avatar=bool(visible['eyes'] and self.eyes)
        self.view_deck.rowconfigure(1,weight=3 if raw else 0)
        self.view_deck.rowconfigure(3,weight=2 if raw and avatar else 0,minsize=205 if avatar and not raw else 0)
        self.view_deck.rowconfigure(4,weight=0 if raw else 1)
        for widget in (self.view_heads['eyes'],self.view_bodies['eyes']):
            if widget is self.view_bodies['eyes'] and not avatar:continue
            widget.grid_configure(columnspan=1 if raw else 2,padx=(0,8 if raw else 0))

    def change_display(self,key):
        self.preview_layout()
        try:
            save_camera_data(self.preview_path,{k:var.get() for k,var in self.preview_enabled.items()})
        except OSError as error:
            self.status.set(f'Preview changed. Could not save the preference. {error}')

    def reset_session_views(self,*,await_ready):
        self.fold_pending=await_ready
        self.session_views.clear()
        self.preview_layout()

    def fold_ready_views(self):
        if not self.fold_pending:return
        # With eyes enabled, a ready mouth or bridge cannot finish eye calibration.
        packet=self.get_eye() if self.eyes else self.get_face()
        if not packet or not packet.get('active',True) or time.perf_counter()-packet['timestamp']>.25:return
        self.fold_pending=False
        self.session_views.update(eye_camera=False,face=False)
        self.preview_layout()

    def display_visible(self,key,widget):
        return self.enabled_view(key) and widget.winfo_viewable()

    def camera_view(self,parent,row,column,empty_text):
        frame=tk.Frame(parent,bg=PANEL,highlightbackground=LINE,highlightthickness=1)
        frame.grid(row=row,column=column,sticky='nsew')
        preview=tk.Label(frame,text=empty_text,bg=PANEL,fg=MUTED,borderwidth=0)
        preview.place(x=1,y=1,relwidth=1,relheight=1,width=-2,height=-2)
        return preview

    def eyes_page(self):
        page=self.pages['Calibration']
        ttk.Label(page,text='Eye calibration',style='Title.TLabel').pack(anchor='w',pady=(0,12))
        style=ttk.Style(page)
        style.configure('Fit.TCheckbutton',background=PANEL)
        style.map('Fit.TCheckbutton',background=[('active',PANEL)])
        def section(title,description,action,callback,icon):
            card=ttk.Frame(page,style='Panelboth.TFrame',padding=(16,13))
            card.pack(fill='x',pady=(0,10))
            card.columnconfigure(0,weight=1)
            ttk.Label(card,text=title,style='Card.TLabel').grid(row=0,column=0,sticky='w')
            ttk.Label(card,text=description,style='CardNote.TLabel',wraplength=435).grid(row=1,column=0,sticky='w',pady=(3,0))
            ttk.Button(card,text=action,image=self.icons[icon],compound='left',command=callback).grid(
                row=0,column=1,rowspan=2,sticky='e',padx=(12,0))
            ttk.Separator(card).grid(row=2,column=0,columnspan=2,sticky='ew',pady=10)
            return card
        def message(parent,row,var,color):
            label=ttk.Label(parent,textvariable=var,style='CardNote.TLabel',foreground=color,wraplength=660)
            def update(*_):
                if var.get():
                    if not label.grid_info():label.grid(row=row,column=0,columnspan=2,sticky='w',pady=(5,0))
                elif label.grid_info():label.grid_remove()
            var.trace_add('write',update)
            update()
        big=bool(self.eye_config.get('bigscreen_bin'))
        fit=section('Headset fit',f'Align tracking after re-seating the headset. Allow about {53 if big else 59} seconds.',
                    'Repeat calibration',self.recalibrate,'Tracking')
        ttk.Label(fit,text='Turn off native Beyond eye tracking before calibrating.',style='CardNote.TLabel').grid(
            row=3,column=0,columnspan=2,sticky='w')
        if big:
            self.reuse_fit=tk.BooleanVar(value=self.eye_config['reuse_fit'])
            ttk.Checkbutton(fit,text='Use last fit at startup',style='Fit.TCheckbutton',variable=self.reuse_fit,
                            command=self.change_fit_preference).grid(row=4,column=0,columnspan=2,sticky='w',pady=(5,0))
            self.fit_note=tk.StringVar()
            message(fit,5,self.fit_note,MUTED)
        if self.eye_config['cross_reference']!='existing' or self.eye_config['wide_reference']!='strict':
            ttk.Label(fit,text=f"Experimental references: {self.eye_config['cross_reference']} crossing, {self.eye_config['wide_reference']} widening.",
                      style='CardNote.TLabel').grid(row=6,column=0,columnspan=2,sticky='w')
        message(fit,7,self.eye_instruction,CYAN)
        if big:
            gestures=section('Eye gestures','Measure your expression ranges and save them as a dated profile.',
                             'Tune eye gestures',self.auto_tune_ranges,'Calibration')
            profiles=ttk.Frame(gestures,style='Card.TFrame')
            profiles.grid(row=3,column=0,sticky='w')
            ttk.Label(profiles,text='Active profile',style='CardNote.TLabel').pack(side='left',padx=(0,8))
            self.eye_range_profile=tk.StringVar(value='Current settings')
            self.eye_profile_picker=ttk.Combobox(profiles,textvariable=self.eye_range_profile,state='readonly',width=21)
            self.eye_profile_picker.pack(side='left')
            self.eye_profile_picker.bind('<<ComboboxSelected>>',self.select_eye_profile)
            self.refresh_eye_profiles()
            self.show_active_eye_profile()
            self.lid_check_text=tk.StringVar()
            message(fit,8,self.lid_check_text,MUTED)
            ttk.Button(gestures,text='Ranges and smoothing',command=self.eye_controls).grid(row=3,column=1,sticky='e')
        else:
            ttk.Button(page,text='Eye ranges and smoothing',command=self.eye_controls).pack(anchor='w')


    def face_camera_controls(self,parent):
        t=self.face_profile['camera_transform']
        self.brightness=tk.DoubleVar(value=t['Gamma'])
        self.rotation=tk.DoubleVar(value=round(math.degrees(t['RotationRadians']),5))
        self.hflip=tk.BooleanVar(value=t['UseHorizontalFlip'])
        self.vflip=tk.BooleanVar(value=t['UseVerticalFlip'])
        row=ttk.Frame(parent);row.pack(fill='x')
        row.columnconfigure(1,weight=1)
        # Two short rows stay readable at the smallest supported window size.
        ttk.Label(row,text='Mouth camera',style='PanelHeading.TLabel').grid(row=0,column=0,sticky='w',pady=(0,4))
        toolbar=ttk.Frame(row);toolbar.grid(row=1,column=0,columnspan=2,sticky='ew')
        toolbar.columnconfigure(1,weight=1,minsize=100)
        toolbar.columnconfigure(8,weight=8)
        ttk.Label(toolbar,text='Brightness',style='Muted.TLabel').grid(row=0,column=0,sticky='w',padx=(0,7))
        self.brightness_dirty=False
        self.brightness_slider=BrightnessScale(toolbar,self.brightness,self.save_brightness)
        self.brightness_slider.grid(row=0,column=1,sticky='ew')
        self.brightness_text=tk.StringVar(value=f'{self.brightness.get():.2f}')
        ttk.Label(toolbar,textvariable=self.brightness_text,style='Value.TLabel',width=5).grid(row=0,column=2,padx=(5,12))
        ttk.Label(toolbar,text='Rotation (°)',style='Muted.TLabel').grid(row=0,column=3)
        rotation=ttk.Combobox(toolbar,values=(0,90,180,270),textvariable=self.rotation,width=5)
        rotation.grid(row=0,column=4,padx=(6,12))
        self.face_transform_widgets=[self.brightness_slider,rotation]
        for col,label,icon,var in [(5,'Flip horizontal','flip-h',self.hflip),(6,'Flip vertical','flip-v',self.vflip)]:
            field=ttk.Checkbutton(toolbar,text=label,image=self.icons[icon],compound='left',variable=var,style='Option.Toolbutton')
            field.grid(row=0,column=col,padx=(0,6))
            self.face_transform_widgets.append(field)
        framing=ttk.Button(toolbar,text='Adjust framing',image=self.icons['framing'],compound='left',command=self.open_framing)
        framing.grid(row=0,column=7,padx=(3,0));self.face_transform_widgets.append(framing)
        self.brightness.trace_add('write',self.preview_brightness)
        for var in (self.rotation,self.hflip,self.vflip):
            var.trace_add('write',self.apply_face_transform)

    def preview_brightness(self,*_):
        self.brightness_text.set(f'{self.brightness.get():.2f}')
        self.apply_face_transform(persist=False)

    def save_brightness(self):
        if self.brightness_dirty:
            try:self.save_profile(self.face_profile)
            except (OSError,ValueError) as error:self.status.set(str(error))
            else:self.brightness_dirty=False

    def open_framing(self):
        if self.mouth_training.capture_started is not None:
            return
        if self.framing and self.framing.window.winfo_exists():
            self.framing.window.lift()
        else:
            self.framing=MouthFraming(self.root,self.apply_crop)

    def apply_crop(self, roi, persist):
        if self.mouth_training.capture_started is not None:
            return
        profile=copy.deepcopy(self.face_profile)
        if roi is not None:
            profile['camera_transform']['Roi']=roi
        try:
            self.save_profile(profile,persist=persist)
        except (OSError,ValueError) as error:
            self.status.set(f'Could not save mouth framing. {error}')

    def mouth_page(self):
        p=self.pages['Mouth']
        self.title(p,'Mouth training')
        self.face_model_title=tk.StringVar(value=self.face_model_label)
        ttk.Label(p,textvariable=self.face_model_title,style='Muted.TLabel').pack(anchor='w',pady=(0,6))
        self.use_personal_face=tk.BooleanVar(value=self.face_profile['model']!='faceModel.onnx')
        row=ttk.Frame(p);row.pack(fill='x',pady=(4,0))
        ttk.Button(row,text='Capture and train',image=self.icons['play'],compound='left',style='Accent.TButton',command=self.start_mouth_training).pack(side='left')
        ttk.Button(row,text='Train from saved capture…',command=self.train_saved_mouth).pack(side='left',padx=8)
        ttk.Button(row,text='Cancel training',command=self.cancel_mouth_training).pack(side='left')
        ttk.Checkbutton(row,text='Use personal model',variable=self.use_personal_face,
                        command=self.toggle_personal_face).pack(side='left',padx=12)
        self.mouth_training_status=tk.StringVar(value='Start mouth tracking to capture the eight training poses.')
        ttk.Label(p,textvariable=self.mouth_training_status,wraplength=950).pack(anchor='w',pady=12)
        self.mouth_training=MouthTrainingJob(self.profile_path.parent,self.stock_face_model,
                                            self.select_personal_face_model,self.mouth_training_status.set,
                                            self.speak_mouth_prompt)
        ttk.Separator(p).pack(fill='x',pady=(8,14))
        ttk.Button(p,text='Mouth ranges and smoothing…',image=self.icons['Calibration'],compound='left',command=self.show_mouth_controls).pack(anchor='w')

    def show_mouth_controls(self):
        if self.mouth_controls is not None:
            self.mouth_controls.deiconify()
            self.mouth_controls.lift()
            return
        window=tk.Toplevel(self.root)
        self.loading_mouth_controls=True
        self.mouth_controls=window
        window.title('ViewBeyond - Mouth controls')
        window.geometry('1040x690')
        window.minsize(960,650)
        window.protocol('WM_DELETE_WINDOW',window.withdraw)
        window.bind('<Escape>',lambda _event:window.withdraw())
        outer=ttk.Frame(window,padding=18);outer.pack(fill='both',expand=True)
        from .live_scale import RangeBar
        self.title(outer,'Mouth controls')
        tabs=ttk.Notebook(outer);tabs.pack(fill='both',expand=True)
        body=ttk.Frame(tabs,padding=12);filters=ttk.Frame(tabs,padding=12)
        tabs.add(body,text='Range');tabs.add(filters,text='Mouth smoothing')
        left=ttk.Frame(body);left.pack(side='left',fill='y',padx=(0,18))
        self.show_advanced_mouth=tk.BooleanVar(value=False)
        ttk.Checkbutton(left,text='Advanced expressions',variable=self.show_advanced_mouth,
                        command=self.toggle_advanced_mouth).pack(anchor='w',pady=(0,8))
        expressions=ttk.Frame(left);expressions.pack(fill='x')
        self.face_tree=ttk.Treeview(expressions,columns=('input','output'),height=len(MOUTH_BASIC_CHANNELS),selectmode='browse')
        self.face_tree.heading('#0',text='Expression');self.face_tree.column('#0',width=175,stretch=False)
        for key,label in [('input','Input'),('output','Output')]:
            self.face_tree.heading(key,text=label);self.face_tree.column(key,width=65,anchor='e',stretch=False)
        self.mouth_advanced_channels = tuple(name for name in FACE_NAMES if name not in MOUTH_BASIC_CHANNELS)
        for name in (*MOUTH_BASIC_CHANNELS, *self.mouth_advanced_channels):
            label=MOUTH_BASIC_CHANNELS.get(name) or re.sub(r'(?<=[a-z])(?=[A-Z])',' ',name).capitalize()
            self.face_tree.insert('',tk.END,iid=name,text=label,values=('--','--'))
        self.face_tree.detach(*self.mouth_advanced_channels)
        self.face_tree.pack(side='left',fill='y')
        self.face_scroll=ttk.Scrollbar(expressions,orient='vertical',command=self.face_tree.yview)
        self.face_tree.configure(yscrollcommand=self.face_scroll.set)
        self.face_tree.bind('<<TreeviewSelect>>',self.select_mouth_channel)
        right=ttk.Frame(body);right.pack(side='left',fill='both',expand=True)
        self.face_heading=ttk.Label(right,font=('Segoe UI',12,'bold'));self.face_heading.pack(anchor='w',pady=(0,8))
        sliders=ttk.LabelFrame(right,text='Range',padding=10);sliders.pack(fill='x')
        self.face_fields={k:tk.DoubleVar(window) for k in ('Lower','Upper','Min','Max')}
        self.face_input=RangeBar(sliders,self.face_fields['Lower'],self.face_fields['Upper'],self.apply_mouth_controls,self.save_mouth_controls)
        self.face_input.pack(fill='x')
        self.face_output=RangeBar(sliders,self.face_fields['Min'],self.face_fields['Max'],self.apply_mouth_controls,self.save_mouth_controls)
        self.face_output.limits(0,1,labels=('Avatar at rest','Avatar at full pose'))
        def toggle_output_limits():
            if self.face_output.winfo_manager():self.face_output.pack_forget()
            else:self.face_output.pack(fill='x')
        ttk.Checkbutton(sliders,text='Adjust avatar output limits',command=toggle_output_limits).pack(anchor='w')
        row=ttk.Frame(right);row.pack(fill='x',pady=7)
        ttk.Button(row,text='Set min from live',command=lambda:self.capture_face('Lower')).pack(side='left')
        ttk.Button(row,text='Set max from live',command=lambda:self.capture_face('Upper')).pack(side='left',padx=8)
        f=self.face_profile['filter']
        self.face_filter=tk.BooleanVar(value=f['enabled'])
        smoothing=ttk.LabelFrame(filters,text='All mouth expressions',padding=10);smoothing.pack(fill='x')
        row=ttk.Frame(smoothing);row.pack(fill='x')
        ttk.Checkbutton(row,text='Smooth mouth movement',variable=self.face_filter,command=self.save_mouth_controls).pack(side='left')
        self.face_cutoff,_=self.mouth_slider(smoothing,'Min cutoff (Hz)',.01,max(20.,f['min_cutoff']),f['min_cutoff'])
        self.face_beta,_=self.mouth_slider(smoothing,'Fast response (Beta)',0.,max(20.,f['beta']),f['beta'])
        self.mouth_calibration_status=tk.StringVar(value='Changes apply live and save when you release a slider.')
        ttk.Label(outer,textvariable=self.mouth_calibration_status,wraplength=980).pack(anchor='w',pady=(8,0))
        self.face_tree.selection_set(self.face_expression.get())
        self.select_face_expression()

    def toggle_advanced_mouth(self):
        if self.show_advanced_mouth.get():
            for name in self.mouth_advanced_channels:
                self.face_tree.move(name,'',tk.END)
            self.face_tree.configure(height=11)
            self.face_scroll.pack(side='right',fill='y')
        else:
            if any(name in self.mouth_advanced_channels for name in self.face_tree.selection()):
                self.face_tree.selection_set('jawOpen')
                self.face_tree.focus('jawOpen')
                self.select_mouth_channel()
            self.face_tree.detach(*self.mouth_advanced_channels)
            self.face_tree.configure(height=len(MOUTH_BASIC_CHANNELS))
            self.face_scroll.pack_forget()
            self.face_tree.see(self.face_expression.get())

    def mouth_slider(self,parent,label,low,high,initial):
        row=ttk.Frame(parent);row.pack(fill='x',pady=2)
        ttk.Label(row,text=label,width=24).pack(side='left')
        value=tk.DoubleVar(value=initial)
        display=tk.StringVar(value=f'{initial:.3f}')
        value.trace_add('write',lambda *_:display.set(f'{value.get():.3f}'))
        slider=BrightnessScale(row,value,self.save_mouth_controls,low=low,high=high)
        value.trace_add('write',lambda *_:self.apply_mouth_controls())
        slider.pack(side='left',fill='x',expand=True,padx=(0,10))
        ttk.Label(row,textvariable=display,width=8).pack(side='left')
        return value,slider

    def output_page(self):
        p=self.pages['Output'];self.title(p,'VRChat output')
        self.bridge_toggle=ttk.Checkbutton(p,text='Use the built-in VRChat bridge',variable=self.integrated,
                                          command=self.refresh_direct_gaze_toggle);self.bridge_toggle.pack(anchor='w',pady=10)
        if self.legacy_share_build:self.bridge_toggle.pack_forget()
        o=self.face_profile['output']
        self.direct_gaze=tk.BooleanVar(value=o.get('direct_gaze',False))
        self.direct_gaze_toggle=ttk.Checkbutton(p,text='Direct gaze for native avatars',
            variable=self.direct_gaze,command=self.change_direct_gaze)
        if not self.legacy_share_build:
            self.direct_gaze_toggle.pack(anchor='w',pady=(0,4))
        self.refresh_direct_gaze_toggle()
        ttk.Label(p,textvariable=self.output_state,foreground=CYAN).pack(anchor='w',pady=(4,8))
        help_text = ('Start VRCFaceTracking with the Baballonia module before starting tracking.' if self.legacy_share_build
                     else 'Built-in mode: close other Baballonia copies and standalone VRCFaceTracking first.\nRaw mode: use your existing VRCFT Babble module.')
        ttk.Label(p,text=help_text,style='Muted.TLabel').pack(anchor='w',pady=(0,10))
        self.output_detail=tk.StringVar();ttk.Label(p,textvariable=self.output_detail,wraplength=920).pack(anchor='w')
        self.osc_fields={};row=ttk.Frame(p);row.pack(anchor='w',pady=8)
        for key,label in [('address','Address'),('port','Port'),('prefix','Prefix')]:
            var=tk.StringVar(value=str(o[key]));self.osc_fields[key]=var;ttk.Label(row,text=label).pack(side='left');ttk.Entry(row,textvariable=var,width=20 if key!='port' else 8).pack(side='left',padx=(6,16))
        ttk.Button(p,text='Save output settings',command=self.save_output).pack(anchor='w',pady=8)

    def refresh_direct_gaze_toggle(self):
        self.direct_gaze_toggle.state(['!disabled' if self.integrated.get() else 'disabled'])

    def change_direct_gaze(self):
        profile=copy.deepcopy(self.face_profile)
        enabled=self.direct_gaze.get()
        profile['output']['direct_gaze']=enabled
        try:
            self.save_profile(profile)
        except (OSError,ValueError) as error:
            self.direct_gaze.set(self.face_profile['output'].get('direct_gaze',False))
            self.status.set(f'Could not save direct gaze. {error}')
            return
        if self.output:
            self.output.direct_gaze=enabled
        self.status.set('Direct gaze enabled for native avatars.' if enabled else
                        'Direct gaze off. Allow 10 seconds for VRChat to release the eye override.')

    def save_output(self):
        try:
            if self.output:raise ValueError('Pause output before changing its destination')
            address=self.osc_fields['address'].get().strip();ipaddress.ip_address(address)
            if ':' in address:raise ValueError('This bridge currently uses IPv4 addresses')
            port=int(self.osc_fields['port'].get());prefix=self.osc_fields['prefix'].get()
            if not 1<=port<=65535 or '\0' in prefix or (prefix and not prefix.startswith('/')):raise ValueError('Invalid OSC port or prefix')
            p=copy.deepcopy(self.face_profile);p['output'].update(address=address,port=port,prefix=prefix,integrated_bridge=self.integrated.get())
            self.save_profile(p);self.status.set('Output settings saved.')
            return True
        except Exception as error:self.status.set(str(error));return False

    def save_profile(self,new,*,persist=True):
        validate_profile(new)
        if persist:
            temporary = self.profile_path.with_suffix('.tmp')
            json_write(temporary,new)
            temporary.replace(self.profile_path)
        self.face_profile=new
        if self.face:
            with self.face.lock:
                if self.face.profile['model_sha256'] != new['model_sha256']:
                    self.face.latest = None
                self.face.profile=new

    def refresh_face_ports(self):
        try:
            ports=face_serial_ports()
        except (ImportError,OSError) as error:
            ports=[]
            self.status.set(f'Could not list COM ports. Enter the camera address manually. {error}')
        self.face_camera_picker.configure(values=ports)

    def save_face_source(self,event=None):
        address=self.serial.get().strip()
        if self.face or address==self.face_profile['camera_address']:
            return
        profile=copy.deepcopy(self.face_profile)
        profile['camera_address']=address
        try:
            self.save_profile(profile)
        except (OSError,ValueError) as error:
            self.status.set(str(error))
            if event is None:
                raise
        else:
            if not self.eyes:
                self.use_face.set(bool(address))
                self.update_preview('face')

    def apply_face_transform(self,*_,persist=True):
        if self.mouth_training.capture_started is not None:
            return
        try:
            brightness=self.brightness.get()
            rotation=self.rotation.get()
        except tk.TclError:
            return
        if not .1<=brightness<=5 or not -360<=rotation<=360:
            return
        profile=copy.deepcopy(self.face_profile)
        transform=profile['camera_transform']
        transform.update(Gamma=brightness,RotationRadians=math.radians(rotation),
                         UseHorizontalFlip=self.hflip.get(),UseVerticalFlip=self.vflip.get())
        if transform!=self.face_profile['camera_transform']:
            try:
                self.save_profile(profile,persist=persist)
                self.brightness_dirty=not persist
            except (OSError,ValueError) as error:self.status.set(str(error))

    def select_mouth_channel(self,_event=None):
        selection=self.face_tree.selection()
        if selection and selection[0]!=self.face_expression.get():
            self.face_expression.set(selection[0])
            self.select_face_expression()

    def select_face_expression(self):
        name=self.face_expression.get()
        self.face_heading.configure(text=self.face_tree.item(name,'text'))
        self.loading_mouth_controls=True
        try:
            c=self.face_profile['calibration'][name]
            for key in self.face_fields:self.face_fields[key].set(c[key])
            self.face_input.limits(min(0.,c['Lower']),max(1.,c['Upper']))
            self.face_input.set_live(None);self.face_output.set_live(None);self.face_output.draw()
        finally:
            self.loading_mouth_controls=False

    def apply_mouth_controls(self,*,persist=False):
        if self.loading_mouth_controls:
            return
        try:
            p=copy.deepcopy(self.face_profile);p['calibration'][self.face_expression.get()]={k:v.get() for k,v in self.face_fields.items()}
            p['filter'].update(enabled=self.face_filter.get(),min_cutoff=self.face_cutoff.get(),beta=self.face_beta.get())
            self.save_profile(p,persist=persist)
            self.mouth_calibration_status.set('Saved for next launch.' if persist else 'Applied live.')
        except Exception as error:self.mouth_calibration_status.set(str(error))

    def save_mouth_controls(self,_event=None):
        self.apply_mouth_controls(persist=True)

    def capture_face(self,key):
        packet=self.get_face()
        if not packet or time.perf_counter()-packet['timestamp'] > .5:
            self.mouth_calibration_status.set('Start mouth tracking before capturing a range endpoint.')
            return
        value = packet['filtered'][self.face_expression.get()]
        other=self.face_fields['Upper' if key=='Lower' else 'Lower'].get()
        if (key=='Lower' and value>=other) or (key=='Upper' and value<=other):
            self.mouth_calibration_status.set('Rest must be below full pose.');return
        self.face_input.limits(min(self.face_input.low,value),max(self.face_input.high,value))
        self.face_fields[key].set(value);self.face_input.draw()
        self.save_mouth_controls()

    def local_face_model(self, name, fallback):
        path = self.profile_path.parent/name
        if not path.is_file() and fallback.is_file():
            temporary = path.with_suffix('.tmp')
            shutil.copyfile(fallback, temporary)
            temporary.replace(path)
        if not path.is_file():
            raise ValueError('Capture and train a personal model first.' if name != 'faceModel.onnx'
                             else 'The stock Babble mouth model is missing.')
        return path

    def stock_face_model(self):
        return self.local_face_model('faceModel.onnx',ROOT/'data/face/profile-bigscreen/faceModel.onnx')

    def select_personal_face_model(self, path):
        self.select_face_model(path, personal=True)

    def select_face_model(self, path, *, personal):
        profile = copy.deepcopy(self.face_profile)
        if profile['model'] != 'faceModel.onnx':
            profile['personal_model'] = profile['model']
        if personal:
            profile['personal_model'] = path.name
        profile.update(model=path.name,model_sha256=config_hash(path))
        FaceRunner(self.profile_path.parent, profile)
        self.save_profile(profile)
        self.use_personal_face.set(personal)
        self.face_model_label = 'Personal face model' if personal else 'Stock Babble face model'
        self.face_model_title.set(self.face_model_label)

    def toggle_personal_face(self):
        personal = self.use_personal_face.get()
        try:
            if self.mouth_training.capture_started is not None:
                raise ValueError('Finish or cancel the capture before switching models.')
            if personal:
                name = self.face_profile.get('personal_model','personal_face_model.onnx')
                fallback = ROOT/'data/face/profile'/name
                path = self.local_face_model(name,fallback)
            else:
                path = self.stock_face_model()
            self.select_face_model(path, personal=personal)
            self.status.set(self.face_model_label+' selected.')
        except Exception as error:
            self.use_personal_face.set(self.face_profile['model']!='faceModel.onnx')
            self.status.set(str(error))

    def start_mouth_training(self):
        try:
            if self.framing and self.framing.window.winfo_exists():
                self.framing.close()
            self.mouth_training.start_capture(self.get_face())
        except (OSError, ValueError) as error:
            self.mouth_training_status.set(str(error))

    def cancel_mouth_training(self):
        try:
            self.mouth_training.cancel()
        except (OSError,subprocess.SubprocessError) as error:
            self.mouth_training_status.set(f'Could not cancel mouth training. {error}')

    def speak_mouth_prompt(self, prompt):
        if self.speech is None:
            try:
                self.speech = Speech(True)
            except (OSError, RuntimeError):
                # Keep showing timed pose instructions when audio is unavailable.
                self.speech = Speech(False)
        if self.speech.say(prompt):
            return self.speech.clips[prompt][1]
        return None

    def train_saved_mouth(self):
        if self.mouth_training.busy:
            self.mouth_training_status.set('Finish or cancel the current mouth training job first.')
            return
        folder = filedialog.askdirectory(parent=self.root,title='Choose a saved mouth capture')
        if folder:
            try:
                self.mouth_training.train(Path(folder))
            except (OSError, ValueError) as error:
                self.mouth_training_status.set(str(error))

    def eye_controls(self):
        if self.controls:self.controls.show();return
        from .controls_panel import ControlsPanel
        self.controls=ControlsPanel(self.settings,embedded=True,
                                    continuous_convergence=bool(self.eye_config.get('bigscreen_bin')),master=self.root)

    def start_camera_previews(self):
        if self.closing or self.eyes or self.face:
            return
        self.status.set('Check your headset fit, then click Start tracking.')
        self.refresh_eye_camera()
        self.update_preview('face')

    def dismiss_camera_warning(self):
        self.dismissed_warnings.update(self.visible_warnings)
        self.show_camera_warnings(())

    def show_camera_warnings(self,warnings):
        visible=tuple(w for w in warnings if w not in self.dismissed_warnings)
        if visible==self.visible_warnings:
            return
        self.visible_warnings=visible
        if visible:
            subject=visible[0][0]+' eye camera looks' if len(visible)==1 else 'Both eye cameras look'
            self.quality_text.configure(text=subject+' hazy. Check the headset fit and camera window'+('s.' if len(visible)>1 else '.'))
            self.quality_notice.pack(before=self.view_deck,fill='x',pady=(0,5))
        else:
            self.quality_notice.pack_forget()

    def refresh_eye_camera(self):
        if self.eyes or self.face or self.closing:
            return
        error=None
        try:
            devices=cameras()
        except (OSError,ImportError,RuntimeError) as exc:
            devices=[]
            error=f'Could not list eye cameras. {exc}'
        self.eye_devices=devices
        self.camera_picker.configure(values=[f'{d.name} ({d.index})' for d in devices])
        self.eye_device=find_camera(devices,self.camera_preference)
        if self.eye_device:
            self.camera_picker.current(devices.index(self.eye_device))
            self.remember_eye_camera(self.eye_device)
        else:
            self.camera_picker.set(f"{self.camera_preference['name']} unavailable")
        self.update_preview('eyes')
        if error:
            self.status.set(error)

    def remember_eye_camera(self,device):
        selected=identity(device)
        if selected!=self.camera_preference or not self.camera_preference_path.is_file():
            self.camera_preference=selected
            try:
                save_camera_data(self.camera_preference_path,selected)
            except OSError as error:
                self.status.set(f'Could not remember this eye camera. {error}')

    def select_eye_camera(self,event=None):
        index=self.camera_picker.current()
        if self.eyes or self.face or index<0:
            return
        selected=self.eye_devices[index]
        if find_camera(self.eye_devices,identity(selected)) is None:
            self.status.set('These cameras have the same name and no unique device path. Connect only the one you want, then refresh.')
            self.refresh_eye_camera()
            return
        self.eye_device=selected
        self.remember_eye_camera(selected)
        self.update_preview('eyes')

    def release_preview(self, kind):
        entry = self.camera_previews.get(kind)
        if entry is None:
            return
        entry[1].stop()
        del self.camera_previews[kind]
        if kind == 'eyes':
            self.clear_image('eye_camera',self.eye_camera,'Eye cameras stopped')
        else:
            self.clear_image('face',self.face_preview,'Mouth camera stopped')

    def prepare_preview(self, kind, *, retry=False):
        """Keep one reader per selected device, including during handoff to tracking."""
        if kind == 'eyes':
            device=self.eye_device if self.use_eyes.get() else None
            source=(device.name,device.path or '') if device else None
        else:
            source = self.face_profile['camera_address'] if self.use_face.get() else None
            source = source or None
        entry = self.camera_previews.get(kind)
        if entry and entry[0] == source and not (retry and entry[1].error):
            return
        self.release_preview(kind)
        if source is None:
            if kind=='eyes' and self.use_eyes.get():
                self.clear_image('eye_camera',self.eye_camera,'Eye camera missing. Connect it and click Refresh, or choose a camera above.')
            return
        if kind == 'eyes':
            config=copy.deepcopy(self.eye_config)
            config['camera'].update(index=device.index,device=identity(device))
            worker=LivePipeline(config,self.settings,preview_on_demand=True)
        else:
            worker=FaceCapture(self.face_profile,self.profile_path.parent)
        self.camera_previews[kind]=(source,worker)
        try:
            worker.start_preview()
        except RuntimeError:
            self.release_preview(kind)
            raise

    def update_preview(self, kind):
        if self.closing or self.eyes or self.face:
            return
        try:
            self.prepare_preview(kind)
        except (OSError,RuntimeError,ValueError,tk.TclError) as error:
            self.status.set(f'Could not change camera preview. {error}')

    def show_camera_preview(self, kind):
        entry=self.camera_previews.get(kind)
        if entry is None:
            return None
        worker=entry[1]
        if kind == 'eyes':
            key,widget,state,label='eye_camera',self.eye_camera,self.eye_state,'Eye cameras'
        else:
            key,widget,state,label='face',self.face_preview,self.face_state,'Mouth camera'
        with worker.lock:
            slot=worker.slot
        if worker.error or slot is None:
            message = str(worker.error) if worker.error else 'Waiting for frames'
            state.set(f'{label} unavailable' if worker.error else f'{label} waiting')
            if self.enabled_view(key) and (key in self.photos or widget.cget('text') != message):
                self.clear_image(key,widget,message)
            return None
        state.set('Eye preview' if kind=='eyes' else 'Mouth preview')
        raw=slot[2]
        if self.display_visible(key,widget):
            image=raw if kind=='eyes' else transform(raw,self.face_profile['camera_transform'])
            self.show_image(key,widget,image)
        return raw

    def toggle_tracking(self):
        if self.eyes or self.face:
            self.stop()
        else:
            self.start()

    def toggle_output(self):
        if self.output and not self.output.error:
            self.stop_output()
        else:
            self.start_output()

    def start(self):
        starting_session=not self.eyes and not self.face
        try:
            self.save_face_source()
            if self.use_face.get() and self.face is None:
                if not self.serial.get().strip():raise ValueError('Choose a mouth camera or COM port on the Tracking page.')
            warnings=[]
            if self.use_eyes.get() and not self.eye_device:
                raise ValueError('Choose an available eye camera, or clear Eyes for mouth-only tracking.')
            if starting_session and (self.use_eyes.get() or self.use_face.get()):
                try:self.diagnostics.start(*self.settings.snapshot())
                except OSError as error:warnings.append(f'Could not start diagnostics. {error}')
            if self.use_eyes.get() and self.eyes is None:
                self.dismissed_warnings.clear()
                if self.speech is None:
                    try:self.speech=Speech(True)
                    except (OSError,RuntimeError) as error:warnings.append(f'Voice guidance unavailable. {error}')
                self.prepare_preview('eyes',retry=True)
                _,self.eyes=self.camera_previews.pop('eyes')
                if self.eye_config.get('bigscreen_bin'):
                    self.eyes.config['reuse_fit']=self.eye_config['reuse_fit']
                    self.fit_note.set('Starting eye tracking…')
                self.eyes.start();self.last_prompt=None
            if self.use_face.get() and self.face is None:
                self.prepare_preview('face',retry=True)
                _,self.face=self.camera_previews.pop('face')
                self.face.profile=self.face_profile
                self.face.start()
            if self.eyes or self.face:
                self.eyes_toggle.configure(state='disabled');self.face_toggle.configure(state='disabled')
                if self.face:self.face_camera_picker.configure(state='disabled')
                if starting_session:
                    self.auto_output_pending=True
                    self.reset_session_views(await_ready=True)
                message=('Checking the saved eye fit.' if self.eye_config.get('reuse_fit') else
                         'Follow the eye calibration prompts.') if self.eyes else 'Waiting for the mouth camera.'
                self.status.set(' '.join([message,*warnings]))
        except Exception as error:
            cleanup_errors=self.stop() if starting_session and (self.eyes or self.face or self.speech) else []
            self.status.set(' '.join([f'Could not start tracking. {error}',*cleanup_errors]))

    def stop(self):
        errors=[]
        if self.mouth_training.capture_started is not None:
            try:self.mouth_training.cancel()
            except Exception as error:errors.append(str(error))
        had_workers=bool(self.eyes or self.face)
        try:self.stop_output()
        except Exception as error:errors.append(str(error))
        for kind in tuple(self.camera_previews):
            try:self.release_preview(kind)
            except Exception as error:errors.append(str(error))
        for attribute,kind in [('eyes','eye'),('face','face')]:
            worker=getattr(self,attribute)
            if worker:
                try:
                    worker.stop()
                except Exception as error:
                    errors.append(str(error))
                    continue
                setattr(self,attribute,None)
                if attribute=='eyes':
                    self.eye_instruction.set('')
                    self.clear_image('eye_camera',self.eye_camera,'Eye cameras stopped')
                    self.clear_image('eyes',self.eye_preview,'Eye preview stopped')
                else:
                    self.face_camera_picker.configure(state='normal')
                    self.clear_image('face',self.face_preview,'Mouth camera stopped')
                try:
                    self.diagnostics.summary(kind,worker.stats)
                    if attribute=='eyes' and worker.trace is not None:
                        self.diagnostics.trace(worker.trace)
                except OSError as error:errors.append('Control diagnostics: '+str(error))
        if self.speech:
            try:self.speech.close();self.speech=None
            except Exception as error:errors.append(str(error))
        if not self.eyes and not self.face:
            self.reset_session_views(await_ready=False)
            self.eyes_toggle.configure(state='normal');self.face_toggle.configure(state='normal')
        if had_workers:
            try:self.diagnostics.finish(*self.settings.snapshot())
            except OSError as error:errors.append('Control diagnostics: '+str(error))
        self.status.set(' '.join(errors) if errors else 'Tracking stopped.')
        return errors

    def change_fit_preference(self):
        enabled=self.reuse_fit.get()
        try:
            save_camera_data(self.fit_preference_path,enabled)
        except OSError as error:
            self.reuse_fit.set(self.eye_config['reuse_fit'])
            self.status.set(f'Could not save the startup preference. {error}')
            return
        self.eye_config['reuse_fit']=enabled
        self.status.set('Next start will use the last compatible fit.' if enabled else 'Next start will run eye calibration.')

    def recalibrate(self):
        if self.eyes:
            self.lid_tune_start_ranges = None
            self.eyes.reset_event.set();self.last_prompt=None
            self.reset_session_views(await_ready=True)
        else:self.status.set('Start eye tracking first.')

    def auto_tune_ranges(self):
        if not self.eyes or self.eyes.error or self.eyes.reset_event.is_set() or not self.eyes.calibrated:
            self.status.set('Start eye tracking and finish the opening calibration first.')
            return
        if self.lid_tune_start_ranges is not None:
            return
        _, config = self.settings.snapshot()
        channels = ('closure_left', 'closure_right', *EXPRESSION_CHANNELS)
        self.lid_tune_start_ranges = {
            name: {key: config['channels'][name].get(key) for key in ('input_min', 'input_max','squint_midpoint')}
            for name in channels}
        self.eyes.lid_tune_requested.set()
        self.status.set('Follow the prompts for about 52 seconds. Wink once at each tone.')

    def apply_range_tune(self, suggestions):
        original = self.lid_tune_start_ranges
        self.lid_tune_start_ranges = None
        if original is None:
            return
        _, config = self.settings.snapshot()
        applied, uncertain, unclear_winks = [], [], []
        for name, suggestion in suggestions.items():
            channel = config['channels'][name]
            if name not in original or any(channel.get(key) != value for key, value in original[name].items()):
                continue
            if suggestion is None:
                uncertain.append(CHANNELS[name][0])
                continue
            if name.startswith('closure_') and 'input_max' not in suggestion:
                unclear_winks.append(name.removeprefix('closure_'))
            channel.update(suggestion)
            applied.append(name)
        if applied:
            self.settings.replace(config)
            if self.controls and self.controls.selected in applied:
                self.controls.show_channel()
        message = 'No ranges applied.'
        if applied:
            try:
                name = self.save_tuned_profile()
                message = f'Applied {len(applied)} ranges and saved {name}.'
            except OSError as error:
                message = f'Applied {len(applied)} ranges. Profile save could not finish. {error}'
        if uncertain:
            message += ' Insufficient separation for ' + ', '.join(uncertain) + '.'
        if unclear_winks:
            message += ' Unclear wink. Kept the full-closure limit for ' + ' and '.join(unclear_winks) + '.'
        self.status.set(message)

    def refresh_eye_profiles(self):
        paths = sorted(self.tuned_profiles.glob('Tuned *.json'), key=lambda path:path.stat().st_mtime, reverse=True)
        self.eye_profile_picker.configure(values=['Baseline', *(path.stem for path in paths)])

    def show_active_eye_profile(self):
        _, current = self.settings.snapshot()
        self.eye_range_profile.set('Current settings')
        for name in self.eye_profile_picker['values'][1:]:
            try:
                saved = validate_controls(json.loads((self.tuned_profiles / (name + '.json')).read_text(encoding='utf-8-sig')))
            except (OSError, ValueError):
                continue
            if saved == current:
                self.eye_range_profile.set(name)
                return
        if current == bigscreen_control_profile():
            self.eye_range_profile.set('Baseline')

    def save_tuned_profile(self):
        base_name = date.today().strftime('Tuned %d-%m-%y')
        name = base_name
        index = 2
        while (self.tuned_profiles / (name + '.json')).exists():
            name = f'{base_name} ({index})'
            index += 1
        self.settings.save(self.tuned_profiles / (name + '.json'))
        self.refresh_eye_profiles()
        self.eye_range_profile.set(name)
        self.settings.save()
        return name

    def select_eye_profile(self, _event=None):
        name = self.eye_range_profile.get()
        try:
            if name == 'Baseline':
                config = bigscreen_control_profile()
            else:
                path = self.tuned_profiles / (name + '.json')
                config = json.loads(path.read_text(encoding='utf-8-sig'))
            self.lid_tune_start_ranges = None
            self.settings.replace(config)
            if self.controls:
                self.controls.show_channel()
            self.settings.save()
            self.eye_range_profile.set(name)
            self.status.set(f'{name} applied and saved for startup.')
        except (OSError, ValueError) as error:
            self.eye_range_profile.set('Current settings')
            self.status.set(f'Could not switch eye profile. {error}')

    def log_settings(self,revision,config):
        if hasattr(self,'eye_range_profile'):
            self.eye_range_profile.set('Current settings')

    def start_output(self):
        if self.output:
            if not self.output.error:return
            try:self.stop_output()
            except (OSError,RuntimeError) as error:
                self.status.set(f'Could not restart output. {error}')
                return
        if not self.output_ready():
            self.status.set('Output starts when eye calibration is complete or the mouth camera is ready.')
            return
        self.auto_output_pending=False
        if not self.save_output():return
        try:
            output=OscOutput(self.face_profile['output'],self.get_eye,self.get_face,self.integrated.get(),
                             profile_folder=self.profile_path.parent,babble_module=self.share_build and not self.integrated.get())
            output.start()
        except (OSError,RuntimeError) as error:
            self.status.set(f'Could not start output. {error}')
            return
        self.output=output
        self.bridge_toggle.configure(state='disabled')
        self.status.set('')

    def stop_output(self):
        self.auto_output_pending=False
        if self.output:
            output=self.output
            output.stop()
            self.output=None
            try:
                self.diagnostics.summary('output',dict(output.stats,bridge_status=output.bridge_status,error=output.error))
            except OSError as error:self.status.set(f'Output stopped. Could not save diagnostics. {error}')
        self.bridge_toggle.configure(state='normal')

    def output_ready(self):
        packet=self.get_eye() if self.eyes and not self.eyes.error else self.get_face()
        return bool(packet and packet.get('active',True) and time.perf_counter()-packet['timestamp']<=.25)

    def get_eye(self):
        eyes = self.eyes
        if not eyes or eyes.error:return None
        with eyes.lock:
            packet=eyes.latest
            if eyes.calibrated and not eyes.reset_event.is_set() and packet and packet['phase']=='live':
                return packet

    def get_face(self):
        face = self.face
        if not face or face.error:return None
        with face.lock:return None if face.stalled else face.latest

    def clear_image(self,key,widget,text):
        widget.configure(image='',text=text if self.enabled_view(key) else 'Preview hidden')
        self.preview_frames.pop(key,None)
        self.photos.pop(key,None)

    def show_image(self,key,widget,image):
        if not self.display_visible(key,widget):return
        height,width=image.shape[:2]
        available_width,available_height=widget.winfo_width(),widget.winfo_height()
        if min(available_width,available_height)<=1:return
        scale=min(available_width/width,available_height/height,2.)
        size=(max(1,round(width*scale)),max(1,round(height*scale)))
        previous=self.preview_frames.get(key)
        if previous is not None and previous[0] is image and previous[1]==size:return
        resized=cv2.resize(image,size)
        previous_photo=self.photos.get(key)
        self.photos[key]=update_photo(resized,previous_photo)
        if self.photos[key] is not previous_photo:
            widget.configure(image=self.photos[key],text='')
        self.preview_frames[key]=(image,size)

    def poll(self):
        if self.closing:return
        self.fold_ready_views()
        for key in tuple(self.photos):
            widget=self.preview_widgets[key]
            if not self.display_visible(key,widget):
                self.clear_image(key,widget,'')
        warnings=()
        if self.eyes:
            self.eye_state.set('Eye camera error' if self.eyes.error else 'Eyes tracking')
            if self.eyes.error:self.status.set('Eye tracking: '+self.eyes.error)
            if self.eye_config.get('bigscreen_bin'):
                note=self.eyes.fit_message or 'Calibrating the current fit.'
                if self.fit_note.get()!=note:self.fit_note.set(note)
            prompt = self.eyes.prompt
            if prompt:
                packet=self.eyes.latest
                waiting=packet and packet['phase']=='neutral_retry'
                self.eye_instruction.set('Waiting for a gaze center. Look straight ahead with both eyes open.' if waiting else prompt)
                if self.speech and self.last_prompt != prompt:
                    if self.mouth_training.capture_started is None:
                        self.speech.say(prompt)
                    self.last_prompt = prompt
            if self.speech and self.speech.error:self.status.set(self.speech.error)
            draw=self.display_visible('eyes',self.eye_preview)
            if draw:
                self.eyes.preview_requested.set()
            with self.eyes.lock:
                if not draw:
                    self.eyes.preview_requested.clear()
                    self.eyes.face=None
                camera_frame=self.eyes.camera_frame
                eye_preview=self.eyes.face
                lid_tune_result=self.eyes.lid_tune_result
                self.eyes.lid_tune_result=None
                packet=self.eyes.latest
                if packet and not self.eyes.error and packet['active'] and time.perf_counter()-packet['timestamp']<=.5:
                    warnings=packet.get('camera_warnings',())
            if hasattr(self,'lid_check_text'):
                attempts=self.eyes.stats['calibrations']
                refs=attempts[-1].get('lid_references',{}) if attempts else {}
                missed=[eye for eye,reference in refs.items() if reference is None]
                self.lid_check_text.set(('Repeat eye calibration to tune the '+ ' and '.join(missed)+' eyelid.'
                                         if missed else 'Squint and both blinks sampled for each eye.') if refs else '')
            if lid_tune_result is not None:self.apply_range_tune(lid_tune_result)
            if camera_frame is not None:self.show_image('eye_camera',self.eye_camera,camera_frame)
            if eye_preview is not None:self.show_image('eyes',self.eye_preview,eye_preview)
        else:
            self.lid_tune_start_ranges = None
            if hasattr(self,'lid_check_text'):self.lid_check_text.set('')
            if 'eyes' in self.camera_previews:self.show_camera_preview('eyes')
            else:self.eye_state.set('Eyes stopped')
        self.show_camera_warnings(warnings)
        face=self.get_face()
        source_frame=face.get('source_frame') if face else None
        if 'face' in self.camera_previews:
            source_frame=self.show_camera_preview('face')
        if self.framing:
            if self.framing.window.winfo_exists():
                if self.framing.window.winfo_viewable():
                    self.framing.draw(source_frame,self.face_profile['camera_transform'])
            else:
                self.framing=None
        self.mouth_training.tick(face)
        capture_state='disabled' if self.mouth_training.capture_started is not None else '!disabled'
        for field in self.face_transform_widgets:field.state([capture_state])
        if self.face:
            if self.face.stalled and not self.face.error:
                self.face_state.set('Mouth camera stalled')
                if 'face' in self.preview_frames:
                    self.clear_image('face',self.face_preview,'Waiting for mouth camera frames')
            else:
                self.face_state.set('Mouth camera error' if self.face.error else 'Mouth tracking')
            if self.face.error:self.status.set('Face tracking: '+self.face.error)
        elif 'face' not in self.camera_previews:self.face_state.set('Mouth stopped')
        if face:self.show_image('face',self.face_preview,face['preview'])
        if self.mouth_controls and self.mouth_controls.winfo_viewable():
            for bar,signal in ((self.face_input,'filtered'),(self.face_output,'output')):
                if bar.winfo_viewable():bar.set_live(face[signal][self.face_expression.get()] if face else None)
            for name in self.face_tree.get_children():
                values=(f"{face['filtered'][name]:.3f}",f"{face['output'][name]:.3f}") if face else ('--','--')
                self.face_tree.item(name,values=values)
        if self.auto_output_pending and self.output_ready():self.start_output()
        tracking=bool(self.eyes or self.face)
        self.camera_picker.configure(state='disabled' if tracking else 'readonly')
        self.refresh_camera_button.state(['disabled' if tracking else '!disabled'])
        self.track_button.configure(text='Stop tracking' if tracking else 'Start tracking',
                                    style='TButton' if tracking else 'Accent.TButton',image=self.icons['stop' if tracking else 'play'])
        if self.output and not self.output.error:
            self.output_state.set(self.output.headline)
            self.output_detail.set(self.output.bridge_status)
            self.output_button.configure(text='Pause output',state='normal',image=self.icons['pause'])
        else:
            error=self.output.error if self.output else None
            if error:
                self.output_state.set('Output error')
            elif self.auto_output_pending:
                self.output_state.set('Output waiting')
            else:
                self.output_state.set('Output paused' if tracking else 'Output stopped')
            self.output_detail.set(error or '')
            self.output_button.configure(text='Retry output' if error else 'Resume output',image=self.icons['refresh' if error else 'play'],
                                         state='normal' if tracking and self.output_ready() else 'disabled')
            if error:self.status.set(error)
        self.refresh_session_header(tracking)
        self.root.after(66,self.poll)

    def refresh_session_header(self,tracking):
        eye=self.eye_state.get();mouth=self.face_state.get()
        calibrating=bool(self.eyes and not self.eyes.error and
                         (not self.eyes.calibrated or self.eyes.reset_event.is_set()))
        title='Fit calibration' if calibrating else 'Tracking' if tracking else 'Camera check'
        if self.eyes and self.eyes.error:note='Eye camera unavailable'
        elif self.face and (self.face.error or self.face.stalled):note=mouth
        elif tracking:note='Follow the fit prompts' if calibrating else self.output_state.get()
        elif self.use_eyes.get() and not self.eye_device:note='Select an eye camera'
        elif 'unavailable' in eye or 'waiting' in eye:note=eye
        elif 'unavailable' in mouth or 'waiting' in mouth:note=mouth
        elif self.camera_previews:note='Cameras ready'
        else:note='Cameras stopped'
        if title!=self.session_title.get():self.session_title.set(title)
        if note!=self.session_note.get():
            self.session_note.set(note)
            hold=calibrating or any(word in note.lower() for word in ('unavailable','paused','error','waiting','stalled'))
            icon='status-hold' if hold else 'status-ready' if tracking or self.camera_previews else 'status-idle'
            self.session_marker.configure(image=self.icons[icon])
        show_output=bool(tracking and (self.output or not self.auto_output_pending))
        if show_output!=self.output_button_visible:
            self.output_button_visible=show_output
            if show_output:self.output_button.pack(side='right',padx=(0,8))
            else:self.output_button.pack_forget()
        prompt=self.eye_instruction.get()
        if prompt and not self.prompt_label.winfo_manager():
            self.prompt_label.pack(before=self.view_deck,fill='x',pady=(0,6))
        elif not prompt and self.prompt_label.winfo_manager():self.prompt_label.pack_forget()


    def close(self):
        if self.closing:return
        self.closing=True
        self.save_brightness()
        try:
            if self.framing and self.framing.window.winfo_exists():
                self.framing.close()
            try:self.mouth_training.cancel()
            finally:self.stop()
        finally:
            try:
                if self.controls:self.controls.dispose()
            finally:self.root.destroy()


def main():
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--seconds',type=float,help='Auto-close a camera-free UI review')
    parser.add_argument('--lid-model',choices=['current','augmented','acquisition'],default='current',help='Select current tracking or an opt-in lid experiment')
    parser.add_argument('--cross-reference',choices=['existing','directional'],default='existing',help='Optional offline directional crossing experiment')
    parser.add_argument('--wide-reference',choices=['strict','gap'],default='strict',help='Optional calibrated-gap widening experiment')
    parser.add_argument('--bigscreen-bin', type=Path, help='Opt in to the locally inspected Bigscreen v6 backend')
    parser.add_argument('--eye-trace',action='store_true',help='Save the most recent 20,000 eye frames as numeric diagnostics')
    args=parser.parse_args()
    if args.bigscreen_bin and args.lid_model != 'current':
        parser.error('--bigscreen-bin cannot be combined with an experimental lid model')
    app=DesktopApp(args.lid_model,args.cross_reference,args.wide_reference,args.bigscreen_bin,
                   preview_on_start=args.seconds is None,eye_trace=args.eye_trace)
    if args.seconds:app.root.after(round(args.seconds*1000),app.close)
    app.root.mainloop()

if __name__=='__main__':main()
