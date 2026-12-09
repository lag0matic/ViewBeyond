"""Native desktop controls for live range mapping and smoothing presets."""
import json
import tkinter as tk
from tkinter import ttk,filedialog
from .control_filters import CHANNELS,SMOOTHING_KEYS,defaults,preset,smoothing_channels
from .live_scale import RangeBar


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
        tabs=ttk.Notebook(outer);tabs.pack(fill='both',expand=True,pady=(10,0))
        body=ttk.Frame(tabs,padding=12);filters=ttk.Frame(tabs,padding=12)
        tabs.add(body,text='Range');tabs.add(filters,text='Smoothing')
        toolbar=ttk.Frame(filters);toolbar.pack(fill='x',pady=(0,12))
        ttk.Label(toolbar,text='Eye smoothing preset').pack(side='left',padx=(0,8))
        self.preset=tk.StringVar(master=self.root,value='Current settings')
        picker=ttk.Combobox(toolbar,textvariable=self.preset,values=['Tested baseline','One Euro - balanced','One Euro - steady'],state='readonly')
        picker.pack(side='left');picker.bind('<<ComboboxSelected>>',lambda _:self.apply_preset())
        files=ttk.Frame(outer);files.pack(side='bottom',fill='x')
        ttk.Button(files,text='Import settings',command=self.load).pack(side='right')
        ttk.Button(files,text='Export settings',command=self.export).pack(side='right',padx=5)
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
        right=ttk.Frame(body);right.pack(side='left',fill='both',expand=True)
        self.heading=ttk.Label(right,text='',font=('Segoe UI',12,'bold'));self.heading.pack(anchor='w',pady=(0,8))
        self.range_frame=ttk.LabelFrame(right,text='Range',padding=10);self.range_frame.pack(fill='x')
        self.fields={};self.vars={k:tk.DoubleVar(self.root) for k in ('input_min','input_max','input_center')}
        self.bar=RangeBar(self.range_frame,self.vars['input_min'],self.vars['input_max'],self.apply,self.save)
        self.bar.pack(fill='x')
        ttk.Label(self.range_frame,text='Cyan dot = live input.  Arrow keys adjust a handle. Space switches handles.').pack(anchor='w')
        capture=ttk.Frame(right);capture.pack(fill='x',pady=7)
        self.center_button=None
        for key,label in [('input_min','Set min from live'),('input_center','Set center'),('input_max','Set max from live')]:
            button=ttk.Button(capture,text=label,command=lambda k=key:self.capture(k));button.pack(side='left',padx=(0,5))
            if key=='input_center':self.center_button=button
        ttk.Button(capture,text='Reset range',command=self.reset).pack(side='right')
        self.groups={self.labels[k].replace('Left ','').capitalize():k for k in self.labels if not k.endswith('_right')}
        self.filter_name=tk.StringVar(self.root,value=next(iter(self.groups)))
        choices=ttk.Frame(filters);choices.pack(anchor='w',pady=(2,10))
        ttk.Label(choices,text='Movement override').pack(side='left',padx=(0,8))
        group=ttk.Combobox(choices,values=list(self.groups),textvariable=self.filter_name,state='readonly')
        group.pack(side='left');group.bind('<<ComboboxSelected>>',lambda _:self.show_filter())
        smoothing=ttk.LabelFrame(filters,text='Movement smoothing',padding=10);smoothing.pack(fill='x')
        self.smoothing_frame=smoothing
        ttk.Label(smoothing,text='Method').grid(row=0,column=0,sticky='w')
        self.mode=tk.StringVar(master=self.root,value='Tested baseline')
        self.modes={'Tested baseline':'baseline','One Euro':'one_euro','Off':'off'}
        mode=ttk.Combobox(smoothing,textvariable=self.mode,values=list(self.modes),state='readonly',width=20)
        mode.grid(row=0,column=1,columnspan=2,sticky='w',padx=8,pady=3);mode.bind('<<ComboboxSelected>>',self.change_mode)
        self.filter_widgets={}
        for row,(key,label,low,high,step) in enumerate([
            ('min_cutoff','Min cutoff (Hz)',.05,30,.05),('beta','Fast response (Beta)',0,20,.001),
            ('derivative_cutoff','Speed estimate cutoff (Hz)',.05,20,.05)],1):
            self.filter_widgets[row+1]=self.field(smoothing,row+1,key,label,low,high,step)
        self.filter_dirty=False
        self.advanced=tk.BooleanVar(self.root,value=False)
        ttk.Checkbutton(smoothing,text='Advanced filter settings',variable=self.advanced,command=self.smoothing_state).grid(row=1,column=0,columnspan=3,sticky='w')
        self.show_filter()
        self.status=tk.StringVar(master=self.root,value='Changes apply live and save when you release a slider.')
        ttk.Label(outer,textvariable=self.status,wraplength=980).pack(anchor='w',pady=(8,0))
        self.tree.selection_set(self.selected);self.show_channel()
        self.poll_after=self.root.after(100,self.poll)

    def field(self,parent,row,key,label,low,high,step):
        var=tk.DoubleVar(master=self.root);self.vars[key]=var
        label_widget=ttk.Label(parent,text=label);label_widget.grid(row=row,column=0,sticky='w',pady=3)
        slider_type=ttk.Scale
        slider=slider_type(parent,from_=low,to=high,variable=var,command=lambda value,k=key:self.slide(k,value))
        slider.bind('<Button-1>',lambda event,k=key:self.pointer(k,event))
        slider.bind('<B1-Motion>',lambda event,k=key:self.pointer(k,event))
        slider.bind('<ButtonRelease-1>',lambda _event:self.save_filter())
        slider.bind('<KeyRelease>',lambda _event:self.save_filter())
        slider.grid(row=row,column=1,sticky='ew',padx=8,pady=3);parent.columnconfigure(1,weight=1)
        entry=ttk.Spinbox(parent,textvariable=var,from_=low,to=high,increment=step,width=9,format='%.3f',command=self.apply_filter)
        entry.grid(row=row,column=2,sticky='e')
        entry.bind('<KeyRelease>',lambda _event:self.apply_filter())
        entry.bind('<ButtonRelease-1>',lambda _event:self.save_filter())
        entry.bind('<Return>',lambda _event:self.save_filter())
        entry.bind('<FocusOut>',lambda _event:self.save_filter())
        self.fields[key]=(slider,entry)
        return (label_widget,slider,entry)

    def slide(self,key,value):
        if self.loading:return
        self.vars[key].set(round(float(value),3));self.apply_filter()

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
            from .control_filters import bigscreen_control_profile
            return bigscreen_control_profile()
        return defaults()

    def show_channel(self):
        self.loading=True
        _,config=self.store.snapshot();c=config['channels'][self.selected]
        self.heading.configure(text=self.labels[self.selected])
        signed='input_center' in c
        for k in ('input_min','input_max','input_center'):self.vars[k].set(c.get(k,0.))
        self.bar.limits(-45 if signed else 0,45 if signed else 1,c.get('input_center'),
                        ('Low','High') if signed else ('Rest','Full'))
        if signed and not self.center_button.winfo_manager():self.center_button.pack(side='left',padx=(0,5))
        elif not signed:self.center_button.pack_forget()
        self.update_markers();self.loading=False

    def update_markers(self):
        self.bar.set_live(self.store.current_values().get(self.selected,{}).get('raw'))

    def show_filter(self):
        self.loading=True
        c=self.store.snapshot()[1]['channels'][self.groups[self.filter_name.get()]]
        self.mode.set(next(k for k,v in self.modes.items() if v==c['mode']))
        for k in self.fields:self.vars[k].set(c[k])
        self.smoothing_state();self.loading=False

    def smoothing_state(self):
        key=self.groups[self.filter_name.get()]
        self.smoothing_frame.configure(text=self.filter_name.get()+(' · both eyes' if len(smoothing_channels(key))==2 else ''))
        for row in (2,3,4):
            for w in self.filter_widgets[row]:
                if self.advanced.get() and self.mode.get()=='One Euro':w.grid()
                else:w.grid_remove()

    def change_mode(self,event=None):self.smoothing_state();self.save_filter()

    def apply_filter(self):
        if self.loading:return False
        try:
            _,config=self.store.snapshot()
            values={k:self.vars[k].get() for k in self.fields}
            values['mode']=self.modes[self.mode.get()]
            group=smoothing_channels(self.groups[self.filter_name.get()])
            if all(all(config['channels'][n][k]==v for k,v in values.items()) for n in group):return False
            for n in group:config['channels'][n].update(values)
            self.store.replace(config);self.filter_dirty=True;self.preset.set('Current settings');return True
        except (ValueError,tk.TclError) as e:self.status.set(str(e));return False

    def save_filter(self):
        self.apply_filter()
        if self.filter_dirty:self.persist()

    def apply(self):
        if self.loading:return False
        try:
            _,config=self.store.snapshot();c=config['channels'][self.selected]
            for k in ('input_min','input_max','input_center'):
                if k in c:c[k]=self.vars[k].get()
            self.store.replace(config);return True
        except (ValueError,tk.TclError) as e:self.status.set(str(e));return False

    def capture(self,key):
        if key=='input_center' and not self.selected.startswith('gaze_'):
            self.status.set('Center is used for gaze. For expressions, set the relaxed value as input minimum.');return
        value=self.store.current_values().get(self.selected,{}).get('raw')
        if value is None:self.status.set('No live sample for this control yet.');return
        self.vars[key].set(round(value,3));self.save();self.show_channel()

    def reset(self):
        _,config=self.store.snapshot()
        baseline=self.backend_defaults()['channels'][self.selected]
        for k in ('input_min','input_center','input_max'):
            if k in baseline:config['channels'][self.selected][k]=baseline[k]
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
        self.show_filter();self.persist()

    def save(self):
        if self.apply():self.persist()

    def persist(self):
        try:self.store.save();self.filter_dirty=False;self.status.set('Saved for next launch.')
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
            self.store.replace(json.loads(open(path,encoding='utf-8-sig').read()));self.show_channel();self.show_filter();self.preset.set('Current settings')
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
