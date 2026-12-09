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
from .desktop_theme import apply_theme,update_photo,PANEL,TEXT,MUTED,CYAN,LINE
from .face_profile import FaceRunner,transform,validate_profile,FACE_NAMES
from .face_framing import MouthFraming
from .face_capture import FaceCapture,face_serial_ports
from .eye_camera import cameras, find_camera, identity, load_camera_preference, save_camera_data
from .mouth_training_job import MouthTrainingJob
from .live_social import LivePipeline
from .osc_output import BUNDLED_BRIDGE, OscOutput
from .app_audio import CachedSpeech as Speech
from .run_diagnostics import RunDiagnostics


PREVIEW_LABELS = {'eye_camera':'Eye cameras','face':'Mouth camera','eyes':'Eye preview'}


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
        self.mouth_controls = None
        self.lid_tune_start_ranges = None
        self.root=tk.Tk();self.root.title('ViewBeyond');self.root.geometry('1180x760');self.root.minsize(1000,650)
        if (ROOT/'ViewBeyond.ico').is_file():
            self.root.iconbitmap(default=str(ROOT/'ViewBeyond.ico'))
        elif (ROOT/'ViewBeyond-icon.png').is_file():
            self.app_icon = tk.PhotoImage(file=str(ROOT/'ViewBeyond-icon.png'))
            self.root.iconphoto(True,self.app_icon)
        apply_theme(self.root);self.root.protocol('WM_DELETE_WINDOW',self.close);self.root.bind('<F2>',lambda e:self.eye_controls())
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
        self.performance={'eyes':(time.perf_counter(),0,0.),'face':(time.perf_counter(),0,0.)}
        outer=ttk.Frame(self.root,padding=(16,12));outer.pack(fill='both',expand=True)
        footer=ttk.Frame(outer);footer.pack(side='bottom',fill='x',pady=(8,0))
        ttk.Separator(footer).pack(fill='x')
        status_line=ttk.Label(footer,textvariable=self.status,style='Muted.TLabel')
        status_line.pack(fill='x',pady=(6,0))
        footer.bind('<Configure>',lambda event:status_line.configure(wraplength=event.width))
        self.tabs=ttk.Notebook(outer);self.tabs.pack(fill='both',expand=True)
        self.pages={}
        for name in ['Tracking','Calibration','Mouth','Output']:
            page=ttk.Frame(self.tabs,padding=(0,12));self.pages[name]=page;self.tabs.add(page,text=name)
        self.tracking_page();self.eyes_page();self.mouth_page();self.output_page()
        self.diagnostics=RunDiagnostics(ROOT/'outputs/desktop-latest/tracking.json')
        self.settings.on_change=self.log_settings
        if preview_on_start:
            self.root.after_idle(self.start_camera_previews)
        self.root.after(50,self.poll)

    def title(self,parent,text,description=''):
        ttk.Label(parent,text=text,font=('Segoe UI',15,'bold')).pack(anchor='w',pady=(0,8))
        if description:ttk.Label(parent,text=description,style='Muted.TLabel',wraplength=1000).pack(anchor='w',pady=(0,15))

    def tracking_page(self):
        p=self.pages['Tracking']
        toolbar=ttk.Frame(p);toolbar.pack(fill='x',pady=(0,12))
        self.eyes_toggle=ttk.Checkbutton(toolbar,text='Eyes',variable=self.use_eyes,command=lambda:self.update_preview('eyes'))
        self.eyes_toggle.pack(side='left')
        self.face_toggle=ttk.Checkbutton(toolbar,text='Mouth',variable=self.use_face,command=lambda:self.update_preview('face'))
        self.face_toggle.pack(side='left',padx=(10,14))
        ttk.Separator(toolbar,orient='vertical').pack(side='left',fill='y',padx=(0,12))
        for state in (self.eye_state,self.face_state,self.output_state):
            ttk.Label(toolbar,textvariable=state,foreground=CYAN).pack(side='left',padx=(0,12))
        self.track_button=ttk.Button(toolbar,text='Start tracking',style='Accent.TButton',command=self.toggle_tracking)
        self.track_button.pack(side='right')
        self.output_button=ttk.Button(toolbar,text='Resume output',command=self.toggle_output,state='disabled')
        self.output_button.pack(side='right',padx=(0,8))
        split=ttk.Frame(p);split.pack(fill='both',expand=True)
        split.columnconfigure(0,weight=2,uniform='camera')
        split.columnconfigure(1,weight=1,uniform='camera')
        split.rowconfigure(1,weight=1)
        eyes=ttk.Frame(split);eyes.grid(row=0,column=0,rowspan=3,sticky='nsew',padx=(0,12))
        eyes.columnconfigure(0,weight=1)
        eyes.rowconfigure(1,weight=3,uniform='eye view')
        eyes.rowconfigure(4,weight=2,uniform='eye view')
        camera_header=ttk.Frame(eyes)
        camera_header.grid(row=0,column=0,sticky='ew',pady=(0,8))
        ttk.Label(camera_header,text='Eye cameras',style='PanelHeading.TLabel').pack(side='left')
        self.camera_picker=ttk.Combobox(camera_header,width=24,state='readonly')
        self.camera_picker.pack(side='left',padx=10)
        self.camera_picker.bind('<<ComboboxSelected>>',self.select_eye_camera)
        self.refresh_camera_button=ttk.Button(camera_header,text='Refresh',command=self.refresh_eye_camera)
        self.refresh_camera_button.pack(side='left')
        self.preview_switch(camera_header,'eye_camera')
        mouth_header=ttk.Frame(split)
        mouth_header.grid(row=0,column=1,sticky='ew',pady=(0,8))
        ttk.Label(mouth_header,text='Mouth camera',style='PanelHeading.TLabel').pack(side='left')
        self.preview_switch(mouth_header,'face')
        self.eye_camera=self.camera_view(eyes,1,0,'Eye cameras stopped')
        self.face_preview=self.camera_view(split,1,1,'Mouth camera stopped')
        eye_labels=ttk.Frame(eyes);eye_labels.grid(row=2,column=0,sticky='ew',pady=(4,10))
        for column,label in enumerate(('Left eye','Right eye')):
            eye_labels.columnconfigure(column,weight=1,uniform='eye')
            ttk.Label(eye_labels,text=label,style='Muted.TLabel',anchor='center').grid(row=0,column=column,sticky='ew')
        self.quality_notice=ttk.Frame(eye_labels)
        self.quality_notice.grid(row=1,column=0,columnspan=2,sticky='ew')
        self.quality_text=ttk.Label(self.quality_notice,wraplength=415)
        self.quality_text.pack(side='left',fill='x',expand=True)
        ttk.Button(self.quality_notice,text='Dismiss',command=self.dismiss_camera_warning).pack(side='right')
        self.quality_notice.grid_remove()
        preview_header=ttk.Frame(eyes);preview_header.grid(row=3,column=0,sticky='ew',pady=(0,8))
        heading=ttk.Label(preview_header,text='Eye preview',style='PanelHeading.TLabel')
        heading.pack(side='left',padx=(0,12))
        switch=self.preview_switch(preview_header,'eyes')
        instruction=ttk.Label(preview_header,textvariable=self.eye_instruction,foreground=CYAN)
        instruction.pack(side='left',fill='x',expand=True)
        preview_header.bind('<Configure>',lambda event:instruction.configure(
            wraplength=max(1,event.width-heading.winfo_reqwidth()-switch.winfo_reqwidth()-18)))
        self.eye_preview=self.camera_view(eyes,4,0,'Eye preview stopped')
        self.preview_widgets={'eye_camera':self.eye_camera,'eyes':self.eye_preview,'face':self.face_preview}
        for key,widget in self.preview_widgets.items():
            if not self.preview_enabled[key].get():
                self.clear_image(key,widget,'')
        settings=ttk.LabelFrame(split,text='Mouth camera settings',padding=(10,4))
        settings.grid(row=2,column=1,sticky='ew',pady=(8,0))
        self.face_camera_controls(settings)

    def preview_switch(self,parent,key):
        switch=ttk.Checkbutton(parent,text='Show preview' if key=='eyes' else 'Show feed',
            variable=self.preview_enabled[key],command=lambda:self.change_display(key))
        switch.pack(side='right',padx=(6,0))
        return switch

    def change_display(self,key):
        self.clear_image(key,self.preview_widgets[key],PREVIEW_LABELS[key]+' stopped')
        try:
            save_camera_data(self.preview_path,{k:var.get() for k,var in self.preview_enabled.items()})
        except OSError as error:
            self.status.set(f'Preview changed. Could not save the preference. {error}')

    def display_visible(self,key,widget):
        return self.preview_enabled[key].get() and widget.winfo_viewable()

    def camera_view(self,parent,row,column,empty_text):
        frame=tk.Frame(parent,bg=PANEL,highlightbackground=LINE,highlightthickness=1)
        frame.grid(row=row,column=column,sticky='nsew')
        preview=tk.Label(frame,text=empty_text,bg=PANEL,fg=MUTED,borderwidth=0)
        preview.place(x=1,y=1,relwidth=1,relheight=1,width=-2,height=-2)
        return preview

    def eyes_page(self):
        p=self.pages['Calibration'];self.title(p,'Eye calibration')
        calibration = ('Fit calibration takes about 53 seconds, including squint, two quick blinks and widening.' if self.eye_config.get('bigscreen_bin')
                       else 'Fit calibration takes about 59 seconds, including widening and deliberate crossing.')
        ttk.Label(p,text='Disable native Beyond eye tracking first. '+calibration,style='Muted.TLabel').pack(anchor='w',pady=10)
        if self.eye_config['cross_reference']!='existing' or self.eye_config['wide_reference']!='strict':
            ttk.Label(p,text='Experimental calibration: crossing '+self.eye_config['cross_reference']+', widening '+self.eye_config['wide_reference'],style='Muted.TLabel').pack(anchor='w')
        if self.eye_config.get('bigscreen_bin'):
            self.reuse_fit=tk.BooleanVar(value=self.eye_config['reuse_fit'])
            ttk.Checkbutton(p,text='Use last fit when starting tracking',variable=self.reuse_fit,
                            command=self.change_fit_preference).pack(anchor='w')
            self.fit_note=tk.StringVar(value='A completed calibration saves the fit. Repeat it if gaze feels off after re-seating the headset.')
            ttk.Label(p,textvariable=self.fit_note,style='Muted.TLabel').pack(anchor='w',pady=(3,0))
        ttk.Button(p,text='Repeat eye calibration',command=self.recalibrate).pack(anchor='w',pady=10)
        if self.eye_config.get('bigscreen_bin'):
            ttk.Button(p,text='Tune eye gestures',command=self.auto_tune_ranges).pack(anchor='w',pady=4)
            self.lid_check_text=tk.StringVar()
            ttk.Label(p,textvariable=self.lid_check_text,style='Muted.TLabel').pack(anchor='w')
            profiles = ttk.Frame(p);profiles.pack(anchor='w',pady=6)
            ttk.Label(profiles,text='Eye range profile').pack(side='left')
            self.eye_range_profile = tk.StringVar(value='Current settings')
            self.eye_profile_picker = ttk.Combobox(profiles,textvariable=self.eye_range_profile,
                                                   state='readonly',width=25)
            self.eye_profile_picker.pack(side='left',padx=8)
            self.eye_profile_picker.bind('<<ComboboxSelected>>',self.select_eye_profile)
            self.refresh_eye_profiles()
            self.show_active_eye_profile()
        ttk.Button(p,text='Manual eye ranges and smoothing',command=self.eye_controls).pack(anchor='w',pady=4)
        ttk.Label(p,textvariable=self.eye_instruction,foreground=CYAN,wraplength=950).pack(anchor='w',pady=22)

    def face_camera_controls(self,parent):
        row=ttk.Frame(parent);row.pack(anchor='w',pady=(8,4))
        ttk.Label(row,text='Camera / COM port').pack(side='left')
        self.face_camera_picker=ttk.Combobox(row,textvariable=self.serial,width=14,postcommand=self.refresh_face_ports)
        self.face_camera_picker.pack(side='left',padx=(8,0))
        for event in ('<<ComboboxSelected>>','<Return>','<FocusOut>'):
            self.face_camera_picker.bind(event,self.save_face_source)
        t=self.face_profile['camera_transform']
        self.brightness=tk.DoubleVar(value=t['Gamma'])
        self.rotation=tk.DoubleVar(value=round(math.degrees(t['RotationRadians']),5))
        self.hflip=tk.BooleanVar(value=t['UseHorizontalFlip'])
        self.vflip=tk.BooleanVar(value=t['UseVerticalFlip'])
        row=ttk.Frame(parent);row.pack(anchor='w',pady=4)
        self.face_transform_widgets=[]
        for label,var,low,high,step in (
            ('Brightness',self.brightness,.1,5,.05),('Rotation (°)',self.rotation,-360,360,1),
        ):
            ttk.Label(row,text=label).pack(side='left')
            field=ttk.Spinbox(row,from_=low,to=high,increment=step,textvariable=var,width=6)
            field.pack(side='left',padx=(6,12))
            self.face_transform_widgets.append(field)
        row=ttk.Frame(parent);row.pack(anchor='w',pady=4)
        for label,var in [('Flip horizontally',self.hflip),('Flip vertically',self.vflip)]:
            field=ttk.Checkbutton(row,text=label,variable=var)
            field.pack(side='left',padx=(0,12))
            self.face_transform_widgets.append(field)
        framing=ttk.Button(row,text='Adjust framing…',command=self.open_framing)
        framing.pack(side='left')
        self.face_transform_widgets.append(framing)
        for var in (self.brightness,self.rotation,self.hflip,self.vflip):
            var.trace_add('write',self.apply_face_transform)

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
        ttk.Button(row,text='Capture and train',command=self.start_mouth_training).pack(side='left')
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
        ttk.Button(p,text='Mouth ranges and smoothing…',command=self.show_mouth_controls).pack(anchor='w')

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
        self.title(outer,'Mouth controls','Smoothing applies to all mouth expressions.')
        body=ttk.Frame(outer);body.pack(fill='both',expand=True)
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
        self.face_sliders={}
        for key,label,low,high in (
            ('Lower','Input at rest',0.,1.), ('Upper','Input at full pose',0.,1.),
            ('Min','Avatar at rest',0.,1.), ('Max','Avatar at full pose',0.,1.),
        ):
            variable, slider = self.mouth_slider(sliders,label,low,high,0.)
            self.face_fields[key]=variable
            self.face_sliders[key]=slider
        row=ttk.Frame(right);row.pack(fill='x',pady=7)
        ttk.Button(row,text='Set min from live',command=lambda:self.capture_face('Lower')).pack(side='left')
        ttk.Button(row,text='Set max from live',command=lambda:self.capture_face('Upper')).pack(side='left',padx=8)
        f=self.face_profile['filter']
        self.face_filter=tk.BooleanVar(value=f['enabled'])
        smoothing=ttk.LabelFrame(right,text='Smoothing',padding=10);smoothing.pack(fill='x')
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
        slider=ttk.Scale(row,variable=value,from_=low,to=high,command=lambda _value:self.apply_mouth_controls())
        slider.bind('<ButtonRelease-1>',self.save_mouth_controls)
        slider.bind('<KeyRelease>',self.save_mouth_controls)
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

    def apply_face_transform(self,*_):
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
            try:self.save_profile(profile)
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
            for key,value in self.face_profile['calibration'][name].items():
                if key in ('Lower','Upper'):
                    self.face_sliders[key].configure(from_=min(0.,value),to=max(1.,value))
                self.face_fields[key].set(value)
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
        self.face_sliders[key].configure(from_=min(0.,value),to=max(1.,value))
        self.face_fields[key].set(value)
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
            self.quality_notice.grid()
        else:
            self.quality_notice.grid_remove()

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
            if self.preview_enabled[key].get() and (key in self.photos or widget.cget('text') != message):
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
                self.performance['eyes']=(time.perf_counter(),0,0.)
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
                self.performance['face']=(time.perf_counter(),0,0.)
                self.prepare_preview('face',retry=True)
                _,self.face=self.camera_previews.pop('face')
                self.face.profile=self.face_profile
                self.face.start()
            if self.eyes or self.face:
                self.eyes_toggle.configure(state='disabled');self.face_toggle.configure(state='disabled')
                if self.face:self.face_camera_picker.configure(state='disabled')
                if starting_session:self.auto_output_pending=True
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
            self.eyes_toggle.configure(state='normal');self.face_toggle.configure(state='normal')
        if had_workers:
            try:self.diagnostics.finish(*self.settings.snapshot())
            except OSError as error:errors.append('Control diagnostics: '+str(error))
        self.status.set(' '.join(errors) if errors else 'Tracking stopped. Camera workers released.')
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
        self.status.set('Tracking live. Starting avatar output.')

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
        widget.configure(image='',text=text if self.preview_enabled[key].get() else 'Preview hidden')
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
        for key in tuple(self.photos):
            widget=self.preview_widgets[key]
            if not self.display_visible(key,widget):
                self.clear_image(key,widget,'')
        warnings=()
        if self.eyes:
            self.eye_state.set('Eye camera error' if self.eyes.error else f"Eyes {self.fps('eyes',self.eyes.stats['processed']):.0f} FPS")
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
                self.face_state.set('Mouth camera error' if self.face.error else f"Mouth {self.fps('face',self.face.stats['processed']):.0f} FPS")
            if self.face.error:self.status.set('Face tracking: '+self.face.error)
        elif 'face' not in self.camera_previews:self.face_state.set('Mouth stopped')
        if face:self.show_image('face',self.face_preview,face['preview'])
        if self.mouth_controls and self.mouth_controls.winfo_viewable():
            for name in self.face_tree.get_children():
                values=(f"{face['filtered'][name]:.3f}",f"{face['output'][name]:.3f}") if face else ('--','--')
                self.face_tree.item(name,values=values)
        if self.auto_output_pending and self.output_ready():self.start_output()
        tracking=bool(self.eyes or self.face)
        self.camera_picker.configure(state='disabled' if tracking else 'readonly')
        self.refresh_camera_button.state(['disabled' if tracking else '!disabled'])
        self.track_button.configure(text='Stop tracking' if tracking else 'Start tracking',
                                    style='TButton' if tracking else 'Accent.TButton')
        if self.output and not self.output.error:
            self.output_state.set(self.output.headline)
            self.output_detail.set(self.output.bridge_status)
            self.output_button.configure(text='Pause output',state='normal')
        else:
            error=self.output.error if self.output else None
            if error:
                self.output_state.set('Output error')
            elif self.auto_output_pending:
                self.output_state.set('Output waiting')
            else:
                self.output_state.set('Output paused' if tracking else 'Output stopped')
            self.output_detail.set(error or '')
            self.output_button.configure(text='Retry output' if error else 'Resume output',
                                         state='normal' if tracking and self.output_ready() else 'disabled')
            if error:self.status.set(error)
        self.root.after(66,self.poll)

    def fps(self,name,count):
        previous,old_count,value=self.performance[name];now=time.perf_counter()
        if now-previous>=1:
            value=max(0,count-old_count)/(now-previous);self.performance[name]=(now,count,value)
        return value

    def close(self):
        if self.closing:return
        self.closing=True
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
