"""Desktop palette and typography drawn from the user's Interfayce reference."""
from tkinter import ttk

import cv2
BG='#090d18';PANEL='#101827';TEXT='#e7edf8';MUTED='#8490a6';VIOLET='#7652e8';CYAN='#26d8ec';LINE='#29354c'


def apply_theme(root):
    root.configure(bg=BG);style=ttk.Style(root);style.theme_use('clam')
    style.configure('.',font=('Segoe UI',10),background=BG,foreground=TEXT)
    for name in ['TFrame','TLabel','TCheckbutton','TLabelframe','TLabelframe.Label']:
        style.configure(name,background=BG,foreground=TEXT)
    style.configure('Muted.TLabel',foreground=MUTED)
    style.configure('Title.TLabel',font=('Segoe UI',18,'bold'))
    style.configure('PanelHeading.TLabel',font=('Segoe UI',12,'bold'))
    style.configure('TButton',background=PANEL,foreground=TEXT,bordercolor=LINE,lightcolor=LINE,darkcolor=LINE,padding=(12,7))
    style.map('TButton',background=[('active','#243146')],foreground=[('disabled',MUTED)])
    style.configure('Accent.TButton',background=VIOLET)
    style.map('Accent.TButton',background=[('active','#8864fa')])
    style.configure('TNotebook',background=BG,borderwidth=0,bordercolor=LINE,lightcolor=LINE,darkcolor=LINE)
    style.configure('TNotebook.Tab',background=PANEL,foreground=MUTED,padding=(20,10),bordercolor=LINE,lightcolor=LINE,darkcolor=LINE)
    style.map('TNotebook.Tab',background=[('selected',BG)],foreground=[('selected',CYAN)])
    for name in ['TEntry','TSpinbox','TCombobox']:
        style.configure(name,fieldbackground=PANEL,foreground=TEXT,background=PANEL,insertcolor=CYAN,bordercolor=LINE)
        style.map(name,fieldbackground=[('readonly',PANEL)],foreground=[('readonly',TEXT)])
    style.configure('Treeview',background=PANEL,fieldbackground=PANEL,foreground=TEXT,bordercolor=LINE,rowheight=25)
    style.configure('Treeview.Heading',background=BG,foreground=MUTED,relief='flat')
    style.map('Treeview',background=[('selected','#21414e')],foreground=[('selected',CYAN)])
    style.configure('TScale',background=BG,troughcolor=PANEL)
    style.configure('Horizontal.TProgressbar',background=CYAN,troughcolor=PANEL,bordercolor=LINE)
    style.configure('TSeparator',background=LINE)
    root.option_add('*TCombobox*Listbox.background',PANEL);root.option_add('*TCombobox*Listbox.foreground',TEXT)
    return style


def update_photo(image, previous=None):
    """Copy pixels to Tk without serializing a full frame through Tcl."""
    from PIL import Image,ImageTk
    pixels=image if image.ndim==2 else cv2.cvtColor(image,cv2.COLOR_BGR2RGB)
    frame=Image.fromarray(pixels)
    if previous is None or frame.size!=(previous.width(),previous.height()):
        return ImageTk.PhotoImage(frame)
    previous.paste(frame)
    return previous
