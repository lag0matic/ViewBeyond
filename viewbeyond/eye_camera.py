"""Identify the selected DirectShow camera without opening a capture stream."""
import json
from pathlib import Path
from tempfile import NamedTemporaryFile

import cv2


def save_camera_data(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    file = NamedTemporaryFile(dir=path.parent, delete=False, mode='w', encoding='utf-8')
    temporary = Path(file.name)
    try:
        with file:
            json.dump(value, file, allow_nan=False)
        temporary.replace(path)
    finally:
        temporary.unlink(missing_ok=True)


def cameras():
    from cv2_enumerate_cameras import enumerate_cameras
    return enumerate_cameras(cv2.CAP_DSHOW)


def identity(device):
    return {'name': device.name, 'path': device.path or ''}


def find_camera(devices, preference):
    """A missing saved hardware path must never silently select another webcam."""
    path = preference.get('path')
    if path:
        matches = [d for d in devices if (d.path or '').casefold() == path.casefold()]
    else:
        matches = [d for d in devices if d.name.casefold() == preference['name'].casefold()]
    return matches[0] if len(matches) == 1 else None


def load_camera_preference(path, default_name):
    try:
        saved = json.loads(path.read_text(encoding='utf-8'))
        if isinstance(saved,dict) and isinstance(saved.get('name'),str) and isinstance(saved.get('path'),str):
            return saved
    except (OSError, ValueError):
        pass
    return {'name': default_name, 'path': ''}
