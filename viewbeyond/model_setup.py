"""Camera-free checks and repairs for the models used by the Windows app."""
from dataclasses import dataclass
import json
import os
from pathlib import Path
import tempfile
from urllib.request import urlopen

from .bigscreen_files import driver_files, find_driver, remember_folder
from .common import config_hash


STOCK_NAME = 'faceModel.onnx'
STOCK_SHA256 = '14a907b116c885b1a383f4297569d305e752ce7499b18a6040fd5126a7859719'
STOCK_URL = ('https://raw.githubusercontent.com/Project-Babble/Baballonia/'
             'c51b22b845bb760d47cc5dda2fe27c9b07a19cc7/src/Baballonia/faceModel.onnx')
STEAM_INSTALL = 'steam://install/2467050'
FACE_FOLDER = Path('data/face/profile-bigscreen')
EYE_ASSETS = (
    'outputs/baseline-v3-multifit/model.pt', 'outputs/baseline-v3-multifit/provenance.json',
    'outputs/social-intent-model-v1/model.json', 'outputs/social-intent-model-v1/provenance.json',
    'outputs/social-intent-model-v2-centered/model.json', 'outputs/social-intent-model-v2-centered/provenance.json',
    'outputs/brow-lower-specific-20261110/candidate.json',
)


@dataclass
class ModelStatus:
    driver: Path | None
    driver_note: str
    issues: list[str]
    stock_ok: bool
    can_start: bool

    def text(self):
        return '\n'.join([self.driver_note, *self.issues] if self.issues else
                         [self.driver_note, 'Mouth and expression models are ready.'])


def matches(path, expected):
    try:
        return path.is_file() and config_hash(path) == expected
    except OSError:
        return False


def inspect_models(root, override=None, *, remember=False):
    issues = []
    driver = None
    try:
        driver = find_driver(override, root=root, remember=remember)
        _, model = driver_files(driver)
        source = 'saved local copy' if driver.is_relative_to(root/'data/bigscreen-runtime') else 'installed driver'
        driver_note = f'Bigscreen eyes: {model.name} ({source}).'
    except (OSError, ValueError) as exc:
        driver_note = str(exc)
        issues.append('For eye tracking, install Beyond Utility and its eye tracking add-on, or choose a compatible driver folder.')
    folder = root/FACE_FOLDER
    stock_ok = matches(folder/STOCK_NAME, STOCK_SHA256)
    if not stock_ok:
        issues.append('Stock mouth model is missing or damaged. Use Restore stock mouth model or rerun the installer.')
    personal_issue = None
    try:
        profile = json.loads((folder/'profile.json').read_text(encoding='utf-8-sig'))
        if not isinstance(profile, dict):
            raise ValueError('Invalid mouth profile')
        from .face_profile import validate_profile
        validate_profile(profile)
        active = profile['model']
        if Path(active).name != active:
            raise ValueError('Invalid model filename')
        if active != STOCK_NAME and not matches(folder/active, profile['model_sha256']):
            personal_issue = 'Your selected personal mouth model is missing or damaged. Restore your saved model or select the stock model in the Mouth tab.'
        elif active == STOCK_NAME and profile['model_sha256'] != STOCK_SHA256:
            issues.append('The mouth profile expects a different stock model. Restore a compatible mouth profile.')
    except (OSError, ValueError, TypeError, KeyError, AttributeError):
        issues.append('Mouth profile is missing or unreadable. Restore your profile backup, or rerun setup for a missing profile.')
    manifest = root/'SHARE-PACKAGE.json'
    try:
        files = json.loads(manifest.read_text(encoding='utf-8-sig'))['files'] if manifest.exists() else None
        if manifest.exists() and not isinstance(files, dict):
            raise ValueError('Invalid file list')
        damaged = [name for name in EYE_ASSETS if not (matches(root/name, files.get(name)) if files is not None else (root/name).is_file())]
        if damaged:
            issues.append('Restore the bundled eye expression files by rerunning setup: ' + ', '.join(damaged))
    except (OSError, ValueError, KeyError, TypeError):
        issues.append('The package manifest is damaged. Rerun the ViewBeyond installer.')
    can_start = not issues
    if personal_issue:
        issues.append(personal_issue)
    return ModelStatus(driver, driver_note, issues, stock_ok, can_start)


def restore_stock(root):
    folder = root/FACE_FOLDER
    dest = folder/STOCK_NAME
    if matches(dest, STOCK_SHA256):
        return
    folder.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=folder, delete=False) as tmp:
        temporary = Path(tmp.name)
    try:
        with urlopen(STOCK_URL, timeout=35) as response, temporary.open('wb') as out:
            count = 0
            while chunk := response.read(256 * 1024):
                count += len(chunk)
                if count > 32 * 1024 * 1024:
                    raise ValueError('Stock mouth model exceeded the expected size.')
                out.write(chunk)
        if not matches(temporary, STOCK_SHA256):
            raise ValueError('Downloaded stock model failed its checksum. The existing file was preserved.')
        os.replace(temporary, dest)
    finally:
        temporary.unlink(missing_ok=True)


def show_setup(root, override=None, *, continue_to_app=False):
    import tkinter as tk
    from tkinter import filedialog, ttk
    from concurrent.futures import ThreadPoolExecutor
    from .desktop_theme import apply_theme

    window = tk.Tk()
    window.title('ViewBeyond model setup')
    apply_theme(window)
    if (root/'ViewBeyond.ico').is_file():
        window.iconbitmap(default=str(root/'ViewBeyond.ico'))
    body = ttk.Frame(window, padding=18)
    body.pack(fill='both', expand=True)
    message = tk.StringVar()
    ttk.Label(body, textvariable=message, wraplength=550, justify='left').pack(anchor='w', pady=(0, 14))
    actions = ttk.Frame(body)
    actions.pack(anchor='w')
    selected = override
    result = None
    busy = False

    def refresh(error=''):
        nonlocal status
        status = inspect_models(root, selected, remember=True)
        message.set((error + '\n\n' if error else '') + status.text())
        for button in actions.winfo_children():
            button.configure(state='normal')
        restore.configure(state='disabled' if status.stock_ok else 'normal')
        if continue_to_app:
            proceed.configure(state='normal' if status.can_start else 'disabled')

    def choose():
        nonlocal selected
        name = filedialog.askdirectory(parent=window, title='Choose the Beyond driver bin folder')
        if name:
            folder = Path(name)
            if not (folder/'BeyondHID.exe').exists() and (folder/'bin').is_dir():
                folder = folder/'bin'
            try:
                remember_folder(folder, root)
                selected = folder
            except (OSError, ValueError) as exc:
                refresh(str(exc))
                return
            refresh()

    def get_stock():
        nonlocal busy
        busy = True
        for button in actions.winfo_children():
            button.configure(state='disabled')
        message.set('Downloading the stock mouth model from Project Babble…')
        future = worker.submit(restore_stock, root)

        def finish():
            nonlocal busy
            if not future.done():
                window.after(200, finish)
                return
            busy = False
            error = future.exception()
            refresh('Download failed. ' + str(error) if error else '')
        finish()

    def close():
        if not busy:
            window.destroy()

    def start():
        nonlocal result
        result = status.driver
        close()

    def steam():
        try:
            os.startfile(STEAM_INSTALL)
        except OSError:
            refresh('Open Steam and install Bigscreen Beyond Driver from your Library.')

    ttk.Button(actions, text='Check again', command=refresh).grid(row=0,column=0,sticky='ew')
    ttk.Button(actions, text='Choose driver folder…', command=choose).grid(row=0,column=1,sticky='ew')
    ttk.Button(actions, text='Get Beyond Utility in Steam', command=steam).grid(row=0,column=2,sticky='ew')
    restore = ttk.Button(actions, text='Restore stock mouth model', command=get_stock)
    restore.grid(row=1,column=0,columnspan=2,sticky='ew')
    proceed = ttk.Button(actions, text='Open ViewBeyond' if continue_to_app else 'Done',
                         command=start if continue_to_app else close)
    proceed.grid(row=1,column=2,sticky='ew')
    status = None
    window.protocol('WM_DELETE_WINDOW', close)
    with ThreadPoolExecutor(max_workers=1) as worker:
        refresh()
        window.mainloop()
    return result
