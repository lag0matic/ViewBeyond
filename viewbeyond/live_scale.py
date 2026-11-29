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
