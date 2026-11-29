"""Durable numeric diagnostics per tracking start; no camera images."""
import json,os,shutil,time
from pathlib import Path
from .common import json_write


class RunDiagnostics:
    def __init__(self,path):
        self.root=Path(path);self.current=self.root;self.cycle=0
        self.root.mkdir(parents=True,exist_ok=True)

    def start(self,revision,config):
        self.cycle+=1;self.current=self.root/f'tracking-{self.cycle:04d}'
        self.current.mkdir(exist_ok=False)
        json_write(self.root/'latest-tracking.json',{'directory':self.current.name})
        self.settings(revision,config,'start')

    def settings(self,revision,config,event='change'):
        with (self.current/'control-settings.jsonl').open('a',encoding='utf-8') as f:
            f.write(json.dumps({'timestamp':time.perf_counter(),'revision':revision,'event':event,'config':config},allow_nan=False)+'\n')

    def summary(self,kind,stats):
        json_write(self.root/(kind+'-summary.json'),stats)
        if self.current!=self.root:json_write(self.current/(kind+'-summary.json'),stats)

    def trace(self,rows):
        latest=self.root/'eye-controls.jsonl'
        target=self.current/latest.name
        temporary=target.with_suffix('.tmp')
        try:
            with temporary.open('w',encoding='utf-8') as f:
                for row in rows:f.write(json.dumps(row,allow_nan=False)+'\n')
            temporary.replace(target)
        finally:
            temporary.unlink(missing_ok=True)
        if target!=latest:
            temporary=latest.with_suffix('.tmp')
            try:
                try:os.link(target,temporary)
                except OSError:shutil.copyfile(target,temporary)
                temporary.replace(latest)
            finally:
                temporary.unlink(missing_ok=True)
