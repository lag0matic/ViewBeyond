"""Locate the supported local Beyond driver and start the portable build."""
import argparse
from pathlib import Path

from .bigscreen_files import find_driver
from .common import ROOT
from .model_setup import inspect_models, show_setup


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--driver', type=Path, help='Bigscreen Beyond Driver bin directory')
    parser.add_argument('--check', action='store_true', help='Validate the driver and packaged models without opening the app')
    parser.add_argument('--eye-trace', action='store_true', help='Save the most recent 20,000 eye frames as numeric diagnostics')
    parser.add_argument('--model-setup', action='store_true', help='Check and repair tracking models without opening cameras')
    parser.add_argument('--model-report', type=Path, help='Write model status for the installer without opening cameras')
    args = parser.parse_args()
    try:
        if args.model_setup:
            show_setup(ROOT, args.driver)
            return
        status = inspect_models(ROOT, args.driver, remember=not args.check)
        if args.model_report:
            args.model_report.write_text(status.text(), encoding='utf-8-sig')
            if status.issues:
                parser.exit(2)
            return
        driver = status.driver
        if status.issues:
            if args.check:
                raise ValueError(status.text())
            driver = show_setup(ROOT, args.driver, continue_to_app=True)
            if driver is None:
                return
        if args.check:
            # Exercise the same package lookup as the mouth worker without opening a port.
            from .face_capture import face_serial_ports
            face_serial_ports()
            from serial import Serial
            mouth_port = Serial(port=None, baudrate=3000000, timeout=.1, write_timeout=.1)
            mouth_port.close()
            from .eye_camera import cameras
            from .bigscreen_backend import BigscreenBackend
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
            print(f'DirectShow camera list available ({len(cameras())} devices).')
            print('Compatible driver and all packaged models loaded.')
            from .osc_output import BUNDLED_BRIDGE
            if BUNDLED_BRIDGE.is_file():
                print(f'Packaged bridge: {BUNDLED_BRIDGE}')
        else:
            from .desktop_app import DesktopApp
            DesktopApp(bigscreen_bin=driver,eye_trace=args.eye_trace).root.mainloop()
    except (OSError, ValueError) as error:
        if not (args.check or args.model_report):
            from tkinter import messagebox
            messagebox.showerror('ViewBeyond', str(error))
        parser.exit(1, f'ViewBeyond: {error}\n')


if __name__ == '__main__':
    main()
