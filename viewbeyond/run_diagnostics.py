"""Keep one numeric status report for desktop tracking."""
from pathlib import Path
import json
from tempfile import NamedTemporaryFile

from .common import utc_stamp
from .eye_camera import save_camera_data


class RunDiagnostics:
    def __init__(self, path):
        self.path = Path(path)
        self.report = None

    def start(self, revision, config):
        self.report = {'started': utc_stamp(), 'settings_revision': revision, 'controls': config}
        save_camera_data(self.path, self.report)

    def summary(self, kind, stats):
        if self.report is None:
            return
        if kind == 'eye' and 'calibrations' in stats:
            stats = {**stats, 'calibrations': stats['calibrations'][-1:]}
        self.report[kind] = stats
        save_camera_data(self.path, self.report)

    def finish(self, revision, config):
        if self.report is None:
            return
        self.report.update(stopped=utc_stamp(), settings_revision=revision, controls=config)
        save_camera_data(self.path, self.report)

    def trace(self, rows):
        """Explicit troubleshooting runs replace the previous trace on stop."""
        target = self.path.with_name('eye-controls.jsonl')
        target.parent.mkdir(parents=True, exist_ok=True)
        handle = NamedTemporaryFile(dir=target.parent, delete=False, mode='w', encoding='utf-8')
        temporary = Path(handle.name)
        try:
            with handle:
                for row in rows:
                    handle.write(json.dumps(row, allow_nan=False) + '\n')
            temporary.replace(target)
        finally:
            temporary.unlink(missing_ok=True)
