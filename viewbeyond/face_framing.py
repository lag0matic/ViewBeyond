"""Mouth camera framing in native sensor coordinates with an oriented live view."""
import math
import tkinter as tk
from tkinter import ttk

import cv2
import numpy as np

from .desktop_theme import CYAN, PANEL
from .face_profile import camera_gray, transform


def view_matrix(width, height, canvas_width, canvas_height, settings):
    angle = settings['RotationRadians']
    c, s = math.cos(angle), math.sin(angle)
    linear = np.array([[c,s],[-s,c]])
    if settings.get('UseHorizontalFlip'):
        linear[0] *= -1
    if settings.get('UseVerticalFlip'):
        linear[1] *= -1
    bounds = np.abs(linear) @ [width,height]
    linear *= min(canvas_width/bounds[0], canvas_height/bounds[1])
    shift = np.array([canvas_width,canvas_height])*.5 - linear @ [width*.5,height*.5]
    return np.column_stack((linear,shift))


def crop_box(roi, width, height):
    x,y,w,h = (roi[key] for key in ('X','Y','Width','Height'))
    if w>0 and h>0 and x+w<=width and y+h<=height:
        return x,y,w,h
    side=min(width,height)
    return (width-side)//2,(height-side)//2,side,side


def square_roi(x, y, side, width, height):
    limit = min(width,height)
    side = int(np.clip(round(side),min(16,limit),limit))
    return dict(X=int(np.clip(round(x),0,width-side)),Y=int(np.clip(round(y),0,height-side)),
                Width=side,Height=side)


class MouthFraming:
    def __init__(self, parent, apply):
        self.apply = apply
        self.window = tk.Toplevel(parent)
        self.window.title('Mouth camera framing')
        self.window.protocol('WM_DELETE_WINDOW',self.close)
        self.window.columnconfigure(0,weight=2)
        self.window.columnconfigure(1,weight=1)
        self.window.rowconfigure(1,weight=1)
        self.window.minsize(540,305)
        for col,title in enumerate(('Full camera','Model input')):
            ttk.Label(self.window,text=title).grid(row=0,column=col,sticky='w',padx=8,pady=6)
        self.canvas=tk.Canvas(self.window,width=370,height=285,bg=PANEL,highlightthickness=0)
        self.canvas.grid(row=1,column=0,sticky='nsew',padx=6)
        self.preview=ttk.Label(self.window,anchor='center')
        self.preview.grid(row=1,column=1,padx=6)
        ttk.Label(self.window,text='Drag the box to move it. Drag a corner to resize.').grid(
            row=2,column=0,sticky='w',padx=8,pady=8)
        ttk.Button(self.window,text='Reset to full frame',command=self.reset).grid(row=2,column=1,pady=8)
        self.canvas.bind('<ButtonPress-1>',self.press)
        self.canvas.bind('<B1-Motion>',self.motion)
        self.canvas.bind('<ButtonRelease-1>',self.release)
        self.drag=None
        self.matrix=None
        self.key=None

    @staticmethod
    def photo(gray):
        h,w=gray.shape
        rgb=cv2.cvtColor(gray,cv2.COLOR_GRAY2RGB)
        return tk.PhotoImage(data=f'P6\n{w} {h}\n255\n'.encode()+rgb.tobytes(),format='PPM')

    def draw(self, frame, settings):
        cw,ch = self.canvas.winfo_width(),self.canvas.winfo_height()
        key=(id(frame),cw,ch,tuple(settings['Roi'].values()),settings['RotationRadians'],
             settings['UseHorizontalFlip'],settings['UseVerticalFlip'],settings['Gamma'])
        if key==self.key or min(cw,ch)<2:
            return
        self.key=key
        if (frame is None or getattr(self,'frame',None) is None
                or self.frame.shape[:2]!=frame.shape[:2]):
            self.drag=None
        self.frame=frame
        self.canvas.delete('all')
        if frame is None:
            self.canvas.create_text(cw/2,ch/2,text='Start mouth tracking to adjust framing.',fill='white')
            self.preview.configure(image='')
            self.full_photo=self.model_photo=None
            self.matrix=None
            return
        h,w=frame.shape[:2]
        self.matrix=view_matrix(w,h,cw,ch,settings)
        oriented=cv2.warpAffine(camera_gray(frame,settings),self.matrix,(cw,ch))
        self.full_photo=self.photo(oriented)
        self.model_photo=self.photo(transform(frame,settings))
        self.canvas.create_image(0,0,image=self.full_photo,anchor='nw')
        self.preview.configure(image=self.model_photo)
        self.box=crop_box(settings['Roi'],w,h)
        x,y,rw,rh=self.box
        self.corners=np.array([(x,y),(x+rw,y),(x+rw,y+rh),(x,y+rh)])
        self.screen=self.corners @ self.matrix[:,:2].T+self.matrix[:,2]
        self.canvas.create_polygon(*self.screen.ravel().tolist(),outline=CYAN,fill='',width=2)
        for x,y in self.screen:
            self.canvas.create_rectangle(x-5,y-5,x+5,y+5,fill=CYAN,outline=PANEL)

    def sensor_point(self,event):
        return cv2.invertAffineTransform(self.matrix) @ [event.x,event.y,1.]

    def press(self,event):
        if self.matrix is None:
            return
        position=self.sensor_point(event)
        h,w=self.frame.shape[:2]
        if not (0<=position[0]<=w and 0<=position[1]<=h):
            return
        distance=np.linalg.norm(self.screen-[event.x,event.y],axis=1)
        corner=int(np.argmin(distance))
        x,y,rw,rh=self.box
        if distance[corner]<=14:
            anchor=self.corners[(corner+2)%4]
            self.drag=('resize',anchor,np.sign(self.corners[corner]-anchor))
        else:
            side=min(rw,rh)
            offset=position-[x,y] if x<=position[0]<=x+side and y<=position[1]<=y+side else np.array([side/2,side/2])
            self.drag=('move',offset,side)
        self.motion(event)

    def motion(self,event):
        if self.drag is None or self.matrix is None:
            return
        pos=self.sensor_point(event)
        h,w=self.frame.shape[:2]
        mode,anchor,arg=self.drag
        if mode=='move':
            x,y=pos-anchor
            side=arg
        else:
            available=np.where(arg>0,[w,h]-anchor,anchor)
            side=np.clip(np.mean((pos-anchor)*arg),min(16,*available),min(available))
            x,y=anchor+np.minimum(arg,0)*side
        self.apply(square_roi(x,y,side,w,h),False)

    def release(self,event=None):
        if self.drag is not None:
            if event is not None:
                self.motion(event)
            self.drag=None
            self.apply(None,True)

    def reset(self):
        self.drag=None
        self.apply(dict(X=0,Y=0,Width=0,Height=0),True)

    def close(self):
        self.release()
        self.window.destroy()
