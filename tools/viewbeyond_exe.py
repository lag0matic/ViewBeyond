"""Entry point for the Windows executable and its mouth training subprocess."""
import argparse
import multiprocessing
import os
from pathlib import Path
import sys
import traceback


if __name__ == '__main__':
    multiprocessing.freeze_support()
    bootstrap = argparse.ArgumentParser(add_help=False)
    bootstrap.add_argument('--workspace', type=Path)
    bootstrap.add_argument('--train-mouth', action='store_true')
    bootstrap.add_argument('--log', type=Path)
    options, arguments = bootstrap.parse_known_args()
    sys.argv[1:] = arguments
    if options.log:
        log = options.log.open('a', encoding='utf-8', buffering=1)
        sys.stdout = sys.stderr = log
    else:
        if sys.stdout is None:
            sys.stdout = open(os.devnull, 'w', encoding='utf-8')
        if sys.stderr is None:
            sys.stderr = open(os.devnull, 'w', encoding='utf-8')
    if options.workspace:
        from viewbeyond import common
        workspace = options.workspace.resolve()
        if not (workspace/'configs/capture.yaml').is_file():
            bootstrap.error(f'ViewBeyond workspace not found at {workspace}')
        common.ROOT = workspace
    try:
        if options.train_mouth:
            if sys.stdout is not None:
                sys.stdout.reconfigure(line_buffering=True)
            from viewbeyond.mouth_training import main
        else:
            from viewbeyond.share_launcher import main
        main()
    except Exception:
        if options.train_mouth or '--check' in arguments:
            traceback.print_exc()
            raise SystemExit(1)
        raise
