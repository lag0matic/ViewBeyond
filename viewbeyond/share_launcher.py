"""Locate the supported local Beyond driver and start the portable build."""
import argparse
import os
from pathlib import Path
import re
import winreg

from .bigscreen_backend import DRIVER_SHA256
from .common import config_hash


def find_driver(override):
    if override:
        candidates = [override]
    else:
        steam_roots = [Path(os.environ.get('ProgramFiles(x86)', r'C:\Program Files (x86)')) / 'Steam']
        try:
            with winreg.OpenKey(winreg.HKEY_CURRENT_USER, r'Software\Valve\Steam') as key:
                steam_roots.append(Path(winreg.QueryValueEx(key, 'SteamPath')[0]))
        except OSError:
            pass
        libraries = set(steam_roots)
        for steam in steam_roots:
            index = steam / 'steamapps/libraryfolders.vdf'
            if index.is_file():
                for path in re.findall(r'"path"\s*"([^"]+)"', index.read_text(encoding='utf-8-sig')):
                    libraries.add(Path(path.replace('\\\\', '\\')))
        candidates = [root / 'steamapps/common/Bigscreen Beyond Driver/bin' for root in sorted(libraries)]
    for candidate in candidates:
        executable = candidate / 'BeyondHID.exe'
        if executable.is_file() and config_hash(executable) == DRIVER_SHA256:
            return candidate
    raise ValueError('Compatible Bigscreen Beyond Driver build 0.108.2.bd9420-alpha was not found. '
                     'Use --driver with its bin folder if Steam discovery missed it.')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--driver', type=Path, help='Bigscreen Beyond Driver bin directory')
    parser.add_argument('--check', action='store_true', help='Validate the driver and packaged models without opening the app')
    args = parser.parse_args()
    try:
        driver = find_driver(args.driver)
        if args.check:
            from .bigscreen_backend import BigscreenBackend
            from .common import ROOT
            from .expression_runtime import ExpressionRuntime
            from .face_profile import FaceRunner
            from .live_social import BROW_LOWER_MODEL
            from .predict import load_model
            base = ROOT/'outputs/baseline-v3-multifit'
            BigscreenBackend(driver)
            load_model(base)
            expressions = ExpressionRuntime(base, ROOT/'outputs/social-intent-model-v1',
                                            ROOT/'outputs/social-intent-model-v2-centered')
            expressions.load_brow_lower_candidate(BROW_LOWER_MODEL)
            FaceRunner(ROOT/'data/face/profile-bigscreen')
            print('Compatible driver and all packaged models loaded.')
        else:
            from .desktop_app import DesktopApp
            DesktopApp(bigscreen_bin=driver).root.mainloop()
    except (OSError, ValueError) as error:
        if not args.check:
            from tkinter import messagebox
            messagebox.showerror('ViewBeyond', str(error))
        parser.exit(1, f'ViewBeyond: {error}\n')


if __name__ == '__main__':
    main()
