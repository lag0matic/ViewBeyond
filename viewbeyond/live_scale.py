"""A range slider with a live signal marker independent of its setting."""
import math
import tkinter as tk
from tkinter import ttk

from .desktop_theme import BG,CYAN


class LiveScale(ttk.Scale):
    def __init__(self,parent,**kwargs):
        super().__init__(parent,**kwargs)
        self.live_value=None
        self.marker=tk.Canvas(self,width=10,height=10,bg=BG,highlightthickness=0,takefocus=False)
        self.marker.create_oval(1,1,9,9,fill=CYAN,outline=BG)
        self.bind('<Configure>',self.draw_marker,add='+')
        for event in ('<Button-1>','<B1-Motion>','<ButtonRelease-1>'):
            self.marker.bind(event,lambda e,sequence=event:self.forward_pointer(sequence,e))

    def forward_pointer(self,sequence,event):
        self.event_generate(sequence,x=event.x_root-self.winfo_rootx(),y=event.y_root-self.winfo_rooty())

    def set_live(self,value):
        self.live_value=value
        self.draw_marker()

    def draw_marker(self,_event=None):
        value=self.live_value
        if value is None or not math.isfinite(value):
            self.marker.place_forget()
            return
        low,high=float(self.cget('from')),float(self.cget('to'))
        if high<=low:
            self.marker.place_forget()
            return
        fraction=max(0.,min(1.,(value-low)/(high-low)))
        x=8+fraction*max(1,self.winfo_width()-16)
        self.marker.place(x=x,y=self.winfo_height()/2,anchor='center')


class RangeBar(tk.Canvas):
    """Two independently adjustable endpoints, plus optional neutral and live markers."""
    def __init__(self,parent,lower,upper,apply,save):
        super().__init__(parent,height=67,bg=BG,highlightthickness=1,highlightbackground=BG,
                         highlightcolor=CYAN,takefocus=True)
        self.ends=(lower,upper);self.apply=apply;self.save=save
        self.low=0.;self.high=1.;self.center=None;self.live=None;self.active=0;self.dragging=False
        self.labels=('Rest','Full')
        self.bind('<Configure>',self.draw)
        self.bind('<Button-1>',self.press);self.bind('<B1-Motion>',self.drag)
        self.bind('<ButtonRelease-1>',self.release)
        self.bind('<space>',self.switch)
        for key,sign in [('Left',-1),('Right',1)]:
            self.bind('<'+key+'>',lambda e,d=sign:self.nudge(d))
        self.bind('<FocusIn>',self.draw);self.bind('<FocusOut>',self.draw)
    def limits(self,low,high,center=None,labels=('Rest','Full')):
        self.low,self.high,self.center,self.labels=low,high,center,labels
        self.draw()
    def x(self,v):
        return 12+max(0,min(1,(v-self.low)/(self.high-self.low)))*max(1,self.winfo_width()-24)
    def draw(self,*_):
        self.delete('all');a,b=(v.get() for v in self.ends);x,y=self.x(a),self.x(b)
        self.create_line(12,36,max(13,self.winfo_width()-12),36,fill='#3a495e',width=5)
        self.create_line(x,36,y,36,fill='#a789ee',width=5)
        # Insert the live fill below the handles, with the marker above them.
        self.create_line(12,36,12,36,fill=CYAN,width=3,tags='live_fill',state='hidden')
        if self.center is not None:
            cx=self.x(self.center);self.create_line(cx,24,cx,47,fill='#cdd8e6',dash=(2,2))
        for i,(pos,v) in enumerate(((x,a),(y,b))):
            self.create_oval(pos-6,30,pos+6,42,fill='#b598fb',outline=CYAN if self.focus_get()==self and self.active==i else BG,width=2)
            self.create_text(10 if i==0 else self.winfo_width()-10,12,anchor='w' if i==0 else 'e',
                             fill='#e7edf8',text=f'{self.labels[i]}  {v:.3f}'.rstrip('0').rstrip('.'))
        self.create_oval(0,0,0,0,fill=CYAN,outline=BG,width=1,tags='live_dot',state='hidden')
        self.draw_live()

    def draw_live(self):
        if self.live is None or not math.isfinite(self.live):
            self.itemconfigure('live_fill',state='hidden')
            self.itemconfigure('live_dot',state='hidden')
            return
        pos=self.x(self.live)
        self.coords('live_fill',12,36,pos,36)
        self.coords('live_dot',pos-4,32,pos+4,40)
        self.itemconfigure('live_fill',state='normal' if pos>12 else 'hidden')
        self.itemconfigure('live_dot',state='normal')

    def set_live(self,value):
        if self.live!=value:
            self.live=value
            self.draw_live()

    def press(self,e):
        self.focus_set();a,b=(self.x(v.get()) for v in self.ends)
        self.active=int(e.x>(a+b)/2);self.dragging=True;self.drag(e)
    def drag(self,e):
        if self.dragging:self.move_handle(self.low+(e.x-12)/max(1,self.winfo_width()-24)*(self.high-self.low))
    def move_handle(self,value):
        a,b=(v.get() for v in self.ends);gap=.001
        left,right=(self.low,(self.center if self.center is not None else b)-gap) if not self.active else ((self.center if self.center is not None else a)+gap,self.high)
        if left<=right:
            self.ends[self.active].set(max(left,min(right,round(value,3))));self.apply();self.draw()
    def release(self,event=None):
        if self.dragging:self.dragging=False;self.save()
    def switch(self,event=None):
        self.active=1-self.active;self.draw();return 'break'
    def nudge(self,sign):
        self.move_handle(self.ends[self.active].get()+sign*(.1 if self.high-self.low>4 else .001));self.save();return 'break'
