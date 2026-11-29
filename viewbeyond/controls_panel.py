"""Native desktop controls for live range mapping and smoothing presets."""
import json
import tkinter as tk
from tkinter import ttk,filedialog
from .control_filters import CHANNELS,SMOOTHING_KEYS,defaults,preset,smoothing_channels
from .live_scale import LiveScale


class ControlsPanel:
    def __init__(self,store,embedded=False,continuous_convergence=False,master=None):
        self.store=store;self.loading=False;self.embedded=embedded;self.exit_requested=False
        self.selected='brow_lower' if continuous_convergence else 'brow_raise'
        self.labels={name:channel[0] for name,channel in CHANNELS.items()}
        self.continuous_convergence = continuous_convergence
        self.master=master
        if continuous_convergence:
            self.labels.pop('cross_detection')
            self.labels.pop('brow_raise')
            self.labels['cross_strength']='Convergence strength'
        self.root=tk.Toplevel(master) if master is not None else tk.Tk()
        self.root.title('ViewBeyond - Tracking controls');self.root.geometry('1040x690');self.root.minsize(960,650)
        self.disposed=False;self.poll_after=None
        from .desktop_theme import apply_theme
        apply_theme(self.root)
        self.root.protocol('WM_DELETE_WINDOW',self.root.withdraw if embedded else self.dispose)
        self.root.bind('<Escape>',self.escape)
        style=ttk.Style(self.root);style.configure('TLabel',font=('Segoe UI',10));style.configure('TButton',font=('Segoe UI',10))
        outer=ttk.Frame(self.root,padding=18);outer.pack(fill='both',expand=True)
        ttk.Label(outer,text='Tracking controls',font=('Segoe UI',16,'bold')).pack(anchor='w')
        ttk.Label(outer,text='Set the range you can comfortably produce, then adjust how smoothly it moves.').pack(anchor='w',pady=(3,14))
        toolbar=ttk.Frame(outer);toolbar.pack(fill='x',pady=(0,14))
        ttk.Label(toolbar,text='Smoothing preset').pack(side='left',padx=(0,8))
        self.preset=tk.StringVar(master=self.root,value='Tested baseline')
        preset_picker=ttk.Combobox(toolbar,textvariable=self.preset,values=['Tested baseline','One Euro - balanced','One Euro - steady'],state='readonly',width=23)
        preset_picker.pack(side='left')
        preset_picker.bind('<<ComboboxSelected>>',lambda _event:self.apply_preset())
        ttk.Button(toolbar,text='Load...',command=self.load).pack(side='right')
        ttk.Button(toolbar,text='Export...',command=self.export).pack(side='right',padx=6)
        body=ttk.Frame(outer);body.pack(fill='both',expand=True)
        left=ttk.Frame(body);left.pack(side='left',fill='y',padx=(0,18))
        treebox=ttk.Frame(left);treebox.pack(fill='x')
        self.tree=ttk.Treeview(treebox,columns=('input','output'),height=min(11,len(CHANNELS)),selectmode='browse')
        self.tree.heading('#0',text='Control');self.tree.column('#0',width=160,stretch=False)
        for key,label in [('input','Input'),('output','Output')]:
            self.tree.heading(key,text=label);self.tree.column(key,width=65,anchor='e',stretch=False)
        for name,label in self.labels.items():self.tree.insert('',tk.END,iid=name,text=label,values=('--','--'))
        self.tree.pack(side='left',fill='both',expand=True);self.tree.bind('<<TreeviewSelect>>',self.select)
        scroll=ttk.Scrollbar(treebox,orient='vertical',command=self.tree.yview);scroll.pack(side='right',fill='y')
        self.tree.configure(yscrollcommand=scroll.set)
        ttk.Label(left,text='The cyan dot shows the live input.\nDrag the handle to set a limit.',justify='left',wraplength=290).pack(anchor='w',pady=16)
        crossing_help = ('Raise the convergence input maximum to reduce inward eye movement.'
                         if continuous_convergence else 'Crossing strength changes only after\ndeliberate-cross detection. Blinks keep\ntheir fast closing response.')
        ttk.Label(left,text=crossing_help,justify='left',wraplength=290).pack(anchor='w')
        right=ttk.Frame(body);right.pack(side='left',fill='both',expand=True)
        self.heading=ttk.Label(right,text='',font=('Segoe UI',12,'bold'));self.heading.pack(anchor='w',pady=(0,8))
        self.range_frame=ttk.LabelFrame(right,text='Range',padding=10);self.range_frame.pack(fill='x')
        self.vars={};self.fields={};self.range_rows={}
        for row,(key,label) in enumerate([('input_min','Input minimum'),('input_center','Input center'),('input_max','Input maximum')]):
            self.range_rows[key]=self.field(self.range_frame,row,key,label,-45,45,.001)
        capture=ttk.Frame(right);capture.pack(fill='x',pady=7)
        self.center_button=None
        for key,label in [('input_min','Set min from live'),('input_center','Set center'),('input_max','Set max from live')]:
            button=ttk.Button(capture,text=label,command=lambda k=key:self.capture(k));button.pack(side='left',padx=(0,5))
            if key=='input_center':self.center_button=button
        ttk.Button(capture,text='Reset control',command=self.reset).pack(side='right')
        smoothing=ttk.LabelFrame(right,text='Smoothing',padding=10);smoothing.pack(fill='x')
        self.smoothing_frame=smoothing
        ttk.Label(smoothing,text='Method').grid(row=0,column=0,sticky='w')
        self.mode=tk.StringVar(master=self.root,value='Tested baseline')
        self.modes={'Tested baseline':'baseline','One Euro':'one_euro','Off':'off'}
        mode=ttk.Combobox(smoothing,textvariable=self.mode,values=list(self.modes),state='readonly',width=20)
        mode.grid(row=0,column=1,columnspan=2,sticky='w',padx=8,pady=3);mode.bind('<<ComboboxSelected>>',self.change_mode)
        for row,(key,label,low,high,step) in enumerate([
            ('min_cutoff','Min cutoff (Hz)',.05,30,.05),('beta','Fast response (Beta)',0,20,.001),
            ('derivative_cutoff','Speed estimate cutoff (Hz)',.05,20,.05)],1):
            self.field(smoothing,row,key,label,low,high,step)
        self.smoothing_help=tk.StringVar(master=self.root)
        ttk.Label(right,textvariable=self.smoothing_help,justify='left',wraplength=620).pack(anchor='w',pady=9)
        self.status=tk.StringVar(master=self.root,value='Changes apply live and save when you release a slider.')
        ttk.Label(outer,textvariable=self.status,wraplength=980).pack(anchor='w',pady=(8,0))
        self.tree.selection_set(self.selected);self.show_channel()
        self.poll_after=self.root.after(100,self.poll)

    def field(self,parent,row,key,label,low,high,step):
        var=tk.DoubleVar(master=self.root);self.vars[key]=var
        label_widget=ttk.Label(parent,text=label);label_widget.grid(row=row,column=0,sticky='w',pady=3)
        slider_type=LiveScale if key.startswith('input_') else ttk.Scale
        slider=slider_type(parent,from_=low,to=high,variable=var,command=lambda value,k=key:self.slide(k,value))
        slider.bind('<Button-1>',lambda event,k=key:self.pointer(k,event))
        slider.bind('<B1-Motion>',lambda event,k=key:self.pointer(k,event))
        slider.bind('<ButtonRelease-1>',lambda _event:self.save())
        slider.bind('<KeyRelease>',lambda _event:self.save())
        slider.grid(row=row,column=1,sticky='ew',padx=8,pady=3);parent.columnconfigure(1,weight=1)
        entry=ttk.Spinbox(parent,textvariable=var,from_=low,to=high,increment=step,width=9,format='%.3f',command=self.apply)
        entry.grid(row=row,column=2,sticky='e')
        entry.bind('<KeyRelease>',lambda _event:self.apply())
        entry.bind('<ButtonRelease-1>',lambda _event:self.save())
        entry.bind('<Return>',lambda _event:self.save())
        entry.bind('<FocusOut>',lambda _event:self.save())
        self.fields[key]=(slider,entry)
        return (label_widget,slider,entry)

    def slide(self,key,value):
        if self.loading:return
        self.vars[key].set(round(float(value),3));self.apply()

    def pointer(self,key,event):
        slider,_=self.fields[key]
        if slider.instate(['disabled']):return 'break'
        low,high=float(slider.cget('from')),float(slider.cget('to'))
        fraction=max(0.,min(1.,(event.x-8)/max(1,slider.winfo_width()-16)))
        self.slide(key,low+(high-low)*fraction)
        return 'break'

    def select(self,event=None):
        selected=self.tree.selection()
        if selected:self.selected=selected[0];self.show_channel()

    def backend_defaults(self):
        if self.continuous_convergence:
            from .bigscreen_tracking import bigscreen_control_profile
            return bigscreen_control_profile()
        return defaults()

    def show_channel(self):
        self.loading=True
        _,config=self.store.snapshot();c=config['channels'][self.selected]
        self.heading.configure(text=self.labels[self.selected])
        signed='input_center' in c
        for key,widgets in self.range_rows.items():
            for widget in widgets:widget.grid() if key!='input_center' or signed else widget.grid_remove()
        for key,var in self.vars.items():var.set(c.get(key,0.))
        for key in ['input_min','input_max','input_center']:
            if key not in c:continue
            if key.startswith('input'):lo,hi=(-45,45) if signed else (0,1)
            slider,entry=self.fields[key];slider.configure(from_=lo,to=hi);entry.configure(from_=lo,to=hi)
        self.mode.set(next(k for k,v in self.modes.items() if v==c['mode']))
        self.center_button.configure(state='normal' if signed else 'disabled')
        self.smoothing_state()
        self.update_markers()
        self.loading=False

    def update_markers(self):
        values=self.store.current_values().get(self.selected,{})
        for key,(slider,_) in self.fields.items():
            if isinstance(slider,LiveScale):
                slider.set_live(values.get('raw'))

    def smoothing_state(self):
        enabled=self.mode.get()=='One Euro'
        paired=len(smoothing_channels(self.selected))==2
        self.smoothing_frame.configure(text='Smoothing · both eyes' if paired else 'Smoothing')
        for key in ['min_cutoff','beta','derivative_cutoff']:
            for widget in self.fields[key]:widget.configure(state='normal' if enabled else 'disabled')
        if enabled:text='Lower min cutoff: steadier, slower. Higher Beta: quicker during fast movement.\nSpeed estimate cutoff is advanced; leave it at 1 Hz to start.'
        elif self.mode.get()=='Tested baseline':text='Keeps the smoothing from the tested preview. Select One Euro to tune these settings.'
        else:text='Smoothing is off for this control. Blink priority and eye coordination still apply.'
        if self.selected=='wink_isolation':text+='\nSoftens the companion eye after a confident wink.'
        if self.selected=='cross_detection':text+='\nDetection sensitivity before activation. Strength controls the later animation. Calibration guards still apply.'
        if self.selected.startswith('closure_'):text+='\nRaise input minimum to ignore weaker closure predictions. Keep smoothing Off for fast blinks.'
        if self.continuous_convergence and self.selected.startswith('squint_'):
            text+='\nTested baseline steadies partial eyelid motion. Full blinks still close and reopen immediately.'
        if paired:
            text+='\nSmoothing settings apply to both eyes for this control type. Each eye keeps its own range.'
        self.smoothing_help.set(text)

    def change_mode(self,event=None):self.smoothing_state();self.save()

    def apply(self):
        if self.loading:return False
        try:
            _,config=self.store.snapshot();c=config['channels'][self.selected]
            for key,var in self.vars.items():
                if key in c:c[key]=float(var.get())
            c['mode']=self.modes[self.mode.get()]
            for name in smoothing_channels(self.selected):
                config['channels'][name].update({key:c[key] for key in SMOOTHING_KEYS})
            self.store.replace(config)
            self.status.set('Applied live.')
            return True
        except (ValueError,tk.TclError) as error:
            self.status.set('Not applied: '+str(error));return False

    def capture(self,key):
        if key=='input_center' and not self.selected.startswith('gaze_'):
            self.status.set('Center is used for gaze. For expressions, set the relaxed value as input minimum.');return
        value=self.store.current_values().get(self.selected,{}).get('raw')
        if value is None:self.status.set('No live sample for this control yet.');return
        self.vars[key].set(round(value,3));self.save()

    def reset(self):
        _,config=self.store.snapshot()
        baseline=self.backend_defaults()['channels'][self.selected]
        config['channels'][self.selected]=baseline
        for name in smoothing_channels(self.selected):
            config['channels'][name].update({key:baseline[key] for key in SMOOTHING_KEYS})
        self.store.replace(config)
        self.show_channel()
        self.save()

    def apply_preset(self):
        name=self.preset.get()
        smoothing=self.backend_defaults() if name=='Tested baseline' else preset(name)
        _,config=self.store.snapshot()
        for channel,values in smoothing['channels'].items():
            config['channels'][channel].update({key:values[key] for key in SMOOTHING_KEYS})
        self.store.replace(config)
        self.show_channel()
        self.save()

    def save(self):
        if self.apply():
            try:self.store.save();self.status.set('Saved for next launch.')
            except (OSError,ValueError) as error:self.status.set('Could not save: '+str(error))

    def export(self):
        if not self.apply():return
        path=filedialog.asksaveasfilename(parent=self.root,title='Export control preset',defaultextension='.json',filetypes=[('Control preset','*.json')])
        if path:
            try:self.store.save(path);self.status.set('Preset exported: '+path)
            except OSError as error:self.status.set('Could not export: '+str(error))

    def load(self):
        path=filedialog.askopenfilename(parent=self.root,title='Load control preset',filetypes=[('Control preset','*.json')])
        if not path:return
        try:
            self.store.replace(json.loads(open(path,encoding='utf-8-sig').read()));self.show_channel()
            self.save()
        except (ValueError,OSError) as error:self.status.set('Could not load: '+str(error))

    def poll(self):
        if self.disposed:return
        telemetry=self.store.current_values()
        for name in self.labels:
            values=telemetry.get(name)
            self.tree.item(name,values=(f"{values['raw']:.3f}",f"{values['output']:.3f}") if values else ('--','--'))
        self.update_markers()
        self.poll_after=self.root.after(100,self.poll)

    def dispose(self):
        if self.disposed:return
        self.disposed=True
        if self.poll_after is not None:
            try:self.root.after_cancel(self.poll_after)
            except tk.TclError:pass
            self.poll_after=None
        self.root.destroy()

    def show(self):self.root.deiconify();self.root.lift()

    def pump(self):
        if self.master is None:
            self.root.update_idletasks();self.root.update()

    def escape(self,event=None):
        if self.embedded:self.root.withdraw()
        else:self.dispose()
