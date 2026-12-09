"""Desktop controls and colors shared across ViewBeyond's native Tk windows."""
import tkinter as tk
from tkinter import ttk

import cv2
from PIL import Image, ImageDraw, ImageTk

BG='#0b101b'; PANEL='#121a29'; TEXT='#eff4ff'; MUTED='#9eafc7'
VIOLET='#7956d9'; CYAN='#76e4df'; LINE='#2a3549'; RAIL='#101725'


def _bitmap(root, size, painter):
    # Rasterize once at 4x for smooth edges. Tk stretches only the centers of shells.
    w,h=size
    image=Image.new('RGBA',(w*4,h*4))
    painter(ImageDraw.Draw(image),w*4,h*4)
    return ImageTk.PhotoImage(image.resize(size,Image.Resampling.LANCZOS),master=root)


def _shell(root, fill, edge, radius=8, cap='both', outside=BG):
    # Tk tiles the center. A useful tile size avoids thousands of tiny GDI draws on a wide panel.
    n=2*(radius+1)+(72 if radius>=10 else 30)
    def draw(d,w,h):
        d.rectangle((0,0,w-1,h-1),fill=outside)
        d.rounded_rectangle((0,0,w-1,h-1),radius=radius*4,fill=fill,outline=edge,width=4)
        if cap!='both':
            y0,y1=(h//2,h-1) if cap=='top' else (0,h//2)
            d.rectangle((0,y0,w-1,y1),fill=edge)
            d.rectangle((4,y0,w-5,y1),fill=fill)
    return _bitmap(root,(n,n),draw)


def _glyph(root,name,color,size):
    # Simple outline artwork in a shared 24-unit coordinate system.
    def draw(d,w,h):
        unit=h/24
        pts=lambda coords:tuple(round(v*unit) for v in coords)
        pen=max(4,round(1.7*unit))
        def line(*coords):d.line(pts(coords),fill=color,width=pen,joint='curve')
        def arc(box,start,end):d.arc(pts(box),start,end,fill=color,width=pen)
        def ring(box):d.ellipse(pts(box),outline=color,width=pen)
        def eye():
            line(2,12,4,9,7,7,10,6,14,6,17,7,20,9,22,12,20,15,17,17,14,18,10,18,7,17,4,15,2,12)
            ring((9,9,15,15))
        if name in ('eye','eye-off'):
            eye()
            if name=='eye-off':line(2,2,22,22)
        elif name=='Tracking':
            for x,y,dx,dy in [(2,2,1,1),(22,2,-1,1),(2,22,1,-1),(22,22,-1,-1)]:
                line(x,y+4*dy,x,y,x+4*dx,y)
            eye()
        elif name=='Calibration':
            for y,x in ((5,8),(12,16),(19,9)):
                line(2,y,x-2,y);line(x+2,y,22,y);ring((x-2,y-2,x+2,y+2))
        elif name=='Mouth':
            ring((2,2,22,22));arc((6,7,18,18),18,162)
            for x in (8,16):d.ellipse(pts((x-1,8,x+1,10)),fill=color)
        elif name=='Output':
            for r in (6,10):
                arc((12-r,12-r,12+r,12+r),-49,49);arc((12-r,12-r,12+r,12+r),131,229)
            d.ellipse(pts((10,10,14,14)),fill=color)
        elif name=='framing':
            line(6,2,6,18,22,18);line(2,6,18,6,18,22)
        elif name=='refresh':
            arc((3,3,21,21),-151,-30);arc((3,3,21,21),28,151)
            line(21,3,21,8,16,8);line(3,21,3,16,8,16)
        elif name=='play':line(6,3,21,12,6,21,6,3)
        elif name=='stop':d.rounded_rectangle(pts((5,5,19,19)),radius=unit,outline=color,width=pen)
        elif name=='pause':
            line(8,4,8,20);line(16,4,16,20)
        elif name=='flip-h':
            line(12,2,12,22);line(3,17,8,7,8,17,3,17);line(21,17,16,7,16,17,21,17)
        elif name=='flip-v':
            line(2,12,22,12);line(7,3,17,8,7,8,7,3);line(7,21,17,16,7,16,7,21)
        elif name.startswith('status'):
            d.ellipse(pts((7,7,17,17)),fill=color)
    return _bitmap(root,(size+4,size),draw)


def apply_theme(root):
    root.configure(bg=BG);style=ttk.Style(root)
    root=root._root()
    # Unique per Tcl interpreter; no per-frame icon creation.
    if hasattr(root,'_vb_art'):return style
    style.theme_use('clam')
    art=root._vb_art=[]
    px=max(14,round(root.winfo_fpixels('1i')/96*17))
    names=('Tracking','Calibration','Mouth','Output','framing','refresh','eye','eye-off',
           'play','stop','pause','flip-h','flip-v','status-ready','status-idle','status-hold')
    root.ui_icons={n:_glyph(root,n,{'status-ready':CYAN,'status-idle':MUTED,'status-hold':'#e8bd80',
                                   'play':'#ffffff'}.get(n,'#cedbec'),px) for n in names}
    style.configure('.',font=('Segoe UI',10),background=BG,foreground=TEXT)
    for name in ('TFrame','TLabel','TCheckbutton','TLabelframe','TLabelframe.Label'):
        style.configure(name,background=BG,foreground=TEXT)
    for name,opts in {
        'Muted.TLabel':dict(foreground=MUTED),'Title.TLabel':dict(font=('Segoe UI Semibold',21)),
        'PanelHeading.TLabel':dict(font=('Segoe UI Semibold',11)),
        'Session.TLabel':dict(foreground=MUTED,font=('Segoe UI',9)),
        'Rail.TFrame':dict(background=RAIL),'RailBrand.TLabel':dict(background=RAIL,font=('Segoe UI Semibold',13)),
        'RailCaption.TLabel':dict(background=RAIL,foreground=MUTED,font=('Segoe UI Semibold',9)),
        'Card.TFrame':dict(background=PANEL),'Card.TLabel':dict(background=PANEL,font=('Segoe UI Semibold',11)),
        'CardNote.TLabel':dict(background=PANEL,foreground=MUTED,font=('Segoe UI',9)),
        'Value.TLabel':dict(foreground='#d9e4f3',font=('Consolas',10)),
    }.items():style.configure(name,**opts)
    for cap in ('top','bottom','both'):
        element='Panel'+cap;img=_shell(root,PANEL,LINE,10,cap);art.append(img)
        style.element_create(element,'image',img,border=11,padding=0,width=22,height=22,sticky='nsew')
        style.layout(element+'.TFrame',[(element,{'sticky':'nsew','children':[('Frame.padding',{'sticky':'nsew'})]})])
    def button(name,normal,line,hover,pressed,padding,align='center',selected=None):
        family='Button' if name.endswith('TButton') else 'Toolbutton'
        element=name.replace('.','')+'.shell'
        def shell(fill,border):
            outside=RAIL if 'Nav.' in name else PANEL if name=='View.TButton' else BG
            image=_shell(root,fill,border,outside=outside);art.append(image);return image
        states=[('disabled',shell('#171e2c','#2a3141')),('pressed',shell(pressed,'#a98bea'))]
        if selected:
            states.extend([('selected','focus',shell(selected,'#ccbaff')),('selected',shell(selected,'#8470b8'))])
        states.extend([('focus',shell(hover,'#c9b6ff')),('active',shell(hover,'#51627a'))])
        style.element_create(element,'image',shell(normal,line),*states,border=9,padding=0,width=18,height=18,sticky='nsew')
        style.layout(name,[(element,{'sticky':'nsew','children':[(family+'.padding',{'sticky':'nsew','children':[
            (family+'.label',{'sticky':'nsew'})]})]})])
        style.configure(name,anchor=align,foreground=TEXT,padding=padding,font=('Segoe UI Semibold',10))
        style.map(name,foreground=[('disabled','#98a4b8')])
    button('TButton','#1a2537',LINE,'#25334a','#2a3650',(12,7))
    button('Accent.TButton',VIOLET,'#9b7df1','#8866e7','#6648bc',(15,8))
    button('View.TButton','#172233','#334057','#223148','#27374e',(8,4))
    button('Nav.TButton',RAIL,RAIL,'#1d293b','#28364c',(10,8),'w')
    button('Current.Nav.TButton','#253248','#40506b','#30405a','#263447',(10,8),'w')
    button('Option.Toolbutton','#182334',LINE,'#26344a','#302a47',(8,5),selected='#433657')
    style.configure('View.TButton',font=('Segoe UI',9))
    for name in ['TEntry','TSpinbox','TCombobox']:
        style.configure(name,fieldbackground='#182334',foreground=TEXT,background='#182334',insertcolor=CYAN,
                        bordercolor=LINE,lightcolor=LINE,darkcolor=LINE,arrowcolor=MUTED)
        style.map(name,fieldbackground=[('readonly','#182334')],foreground=[('readonly',TEXT)])
    style.configure('Treeview',background=PANEL,fieldbackground=PANEL,foreground=TEXT,bordercolor=LINE,rowheight=25)
    style.configure('Treeview.Heading',background=BG,foreground=MUTED,relief='flat')
    style.map('Treeview',background=[('selected','#21414e')],foreground=[('selected',CYAN)])
    style.configure('TScale',background=BG,troughcolor=PANEL)
    style.configure('Horizontal.TProgressbar',background=CYAN,troughcolor=PANEL,bordercolor=LINE)
    style.configure('TSeparator',background=LINE)
    style.configure('TNotebook',background=BG,bordercolor=LINE,lightcolor=LINE,darkcolor=LINE)
    style.configure('TNotebook.Tab',background=PANEL,foreground=MUTED,padding=(14,7),
                    bordercolor=LINE,lightcolor=LINE,darkcolor=LINE)
    style.map('TNotebook.Tab',background=[('selected','#253248'),('active','#1d293b')],
              foreground=[('selected',TEXT),('active',CYAN)])
    style.configure('TLabelframe',bordercolor=LINE,lightcolor=LINE,darkcolor=LINE)

    root.option_add('*TCombobox*Listbox.background',PANEL);root.option_add('*TCombobox*Listbox.foreground',TEXT)
    def switch(on,disabled):
        def draw(d,w,h):
            fill=('#474350' if on else '#373d49') if disabled else ('#65519e' if on else '#465169')
            d.rounded_rectangle((2,3,w-3,h-4),radius=h//2,fill=fill)
            x=w-h+10 if on else 12
            d.ellipse((x,13,x+h-27,h-14),fill='#a4a9b7' if disabled else '#f1eaff')
        return _bitmap(root,(32,18),draw)
    switches=[switch(on,disabled) for disabled in (False,True) for on in (False,True)]
    art.extend(switches)
    style.element_create('DeviceSwitch.indicator','image',switches[0],
                         ('disabled','selected',switches[3]),('disabled',switches[2]),('selected',switches[1]))
    for name,background,rail in [('Rail.TCheckbutton',RAIL,True),('TCheckbutton',BG,False)]:
        style.layout(name,[('Checkbutton.padding',{'sticky':'nsew','children':[
            ('DeviceSwitch.indicator',{'side':'right' if rail else 'left'}),
            ('Checkbutton.focus',{'side':'left','children':[('Checkbutton.label',{'sticky':'w'})]})]})])
        style.configure(name,background=background,padding=(8,6) if rail else (4,3))
        style.map(name,background=[('active',background)],foreground=[('disabled','#9aa9bf')])
    return style


class BrightnessScale(ttk.Scale):
    """A native scale with a filled track, absolute pointer input and fine keyboard steps."""
    def __init__(self,parent,variable,commit,*,low=.1,high=5.):
        self.low,self.high=low,high
        self.value=variable
        self.commit=commit
        root=parent.winfo_toplevel()
        # Native scale semantics provide limits, value, keyboard focus and coords.
        # One lightweight canvas paints the styled track and thumb at the native position.
        style=ttk.Style(parent)
        if 'Light.slider' not in style.element_names():
            spacer=tk.PhotoImage(master=root,width=20,height=24)
            root._vb_art.append(spacer)
            style.element_create('Light.slider','image',spacer)
            style.layout('Light.Horizontal.TScale',[('Horizontal.Scale.trough',{'sticky':'ew','children':[
                ('Light.slider',{'side':'left'})]})])
        super().__init__(parent,style='Light.Horizontal.TScale',orient='horizontal',length=160,
                         from_=low,to=high,variable=variable,takefocus=True)
        self.paint=tk.Canvas(self,bg=BG,height=22,highlightthickness=0,borderwidth=0,takefocus=False)
        self.paint.place(x=0,y=0,relwidth=1,relheight=1)
        self.base=self.paint.create_line(0,0,0,0,fill='#38475e',width=5,capstyle='round')
        self.fill=self.paint.create_line(0,0,0,0,fill='#a88bff',width=5,capstyle='round')
        self.thumbs=[_bitmap(root,(18,18),lambda d,w,h,c=c:d.ellipse((4,4,w-5,h-5),fill=c,outline='#d8caff',width=5))
                     for c in ('#ab8aff','#c8b6ff','#666a78')]
        self.thumb=self.paint.create_image(0,0,image=self.thumbs[0])
        self.last_track=None
        for w in (self,self.paint):
            w.bind('<Button-1>',self.pointer);w.bind('<B1-Motion>',self.pointer)
            w.bind('<ButtonRelease-1>',self.finish)
        # Layout events can arrive before Tk has positioned its native thumb.
        self.paint.bind('<Configure>',self.repaint)
        self.bind('<Map>',lambda e:self.after_idle(self.repaint))
        self.bind('<FocusIn>',self.repaint)
        self.bind('<FocusOut>',self.finish)
        for key,delta in [('Left',-.01),('Right',.01),('Down',-.01),('Up',.01),
                          ('Prior',.1),('Next',-.1),('Home',low-high),('End',high-low)]:
            self.bind('<'+key+'>',lambda e,d=delta:self.key(d))
        self._watch=variable.trace_add('write',self.repaint)
        self.bind('<Destroy>',lambda e:variable.trace_remove('write',self._watch))
    def state(self,statespec=None):
        changed=super().state(statespec)
        if statespec and changed:self.repaint()
        return changed
    def repaint(self,*_):
        if self.winfo_width()<20:return
        # The native element above is 20 px wide and the trough has no padding.
        lo,hi=10,self.winfo_width()-10
        fraction=max(0.,min(1.,(self.value.get()-self.low)/(self.high-self.low)))
        x=lo+round(fraction*(hi-lo));y=self.winfo_height()//2
        variant=2 if self.instate(['disabled']) else int(self.instate(['focus']))
        if hi<=lo or self.last_track==(lo,hi,x,y,variant):return
        self.last_track=lo,hi,x,y,variant
        self.paint.coords(self.base,lo,y,hi,y)
        self.paint.coords(self.fill,lo,y,x,y)
        self.paint.itemconfigure(self.fill,fill='#797589' if variant==2 else '#a88bff')
        self.paint.coords(self.thumb,x,y)
        self.paint.itemconfigure(self.thumb,image=self.thumbs[variant])
    def pointer(self,event):
        if not self.instate(['disabled']):
            self.focus_set()
            self.set(round(self.get(event.x,event.y),2))
        return 'break'
    def key(self,delta):
        if not self.instate(['disabled']):
            self.set(round(min(self.high,max(self.low,self.get()+delta)),2));self.commit()
        return 'break'
    def finish(self,event):
        self.commit()
        self.repaint()
        if event.type==tk.EventType.ButtonRelease:return 'break'


def update_photo(image, previous=None):
    """Copy pixels to Tk without serializing a full frame through Tcl."""
    from PIL import Image,ImageTk
    pixels=image if image.ndim==2 else cv2.cvtColor(image,cv2.COLOR_BGR2RGB)
    frame=Image.fromarray(pixels)
    if previous is None or frame.size!=(previous.width(),previous.height()):
        return ImageTk.PhotoImage(frame)
    previous.paste(frame)
    return previous
