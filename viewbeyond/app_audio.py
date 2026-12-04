"""Local prerecorded app guidance. No speech synthesis or runtime network calls."""
import hashlib
import json
import logging
import threading
import wave
from pathlib import Path

from .capture_audio import wav_seconds
from .common import ROOT
from .lid_range_calibration import EXPRESSION_STAGES
from .mouth_training import DONE_CUE, HOLD_CUE, POSES
from .preview_calibration import PreviewCalibration

CACHE=ROOT/'data/app_audio'


def prompt_catalog():
    phrases={stage[3] for stage in PreviewCalibration.stages}
    phrases.update(stage[3] for stage in PreviewCalibration.bigscreen_stages)
    phrases.update(stage[4] for stage in EXPRESSION_STAGES)
    phrases.update(instruction for _, _, instruction in POSES)
    phrases.update((HOLD_CUE, DONE_CUE))
    phrases.update(('Ready. Try gaze, squints, brows, widening and deliberate crossing.',
                    'Eye tracking is ready. Gaze, blinks and brows are live.',
                    'Crossing is unavailable because its reference was not accepted.',
                    'Avatar preview ready. Press space, then follow the calibration prompts.',
                    'Waiting for headset tracking and scene focus',
                    'Preview complete. You can relax.'))
    for eyes in ('left','right','left and right'):
        phrases.add('Widening is unavailable for the '+eyes+' eye'+('s.' if eyes=='left and right' else '.'))
        phrases.add('Squint range is unavailable for the '+eyes+' eye. Relax and repeat eye calibration.')
    return sorted(phrases)


def resolve_prompt(text,phrases):
    """Resolve joined status sentences without inventing new spoken content."""
    remaining=' '.join(text.split());parts=[]
    ordered=sorted(phrases,key=len,reverse=True)
    while remaining:
        match=next((phrase for phrase in ordered if remaining==phrase or remaining.startswith(phrase+' ')),None)
        if match is None:return None
        parts.append(match);remaining=remaining[len(match):].lstrip()
    return parts


class WindowsWavePlayer:
    def __init__(self):
        import winsound
        self.sound=winsound

    def play(self,path):
        self.sound.PlaySound(str(path),self.sound.SND_FILENAME|self.sound.SND_ASYNC|self.sound.SND_NODEFAULT)

    def stop(self):
        self.sound.PlaySound(None,0)


class CachedSpeech:
    def __init__(self,enabled=True,cache=CACHE,player=None):
        self.enabled=enabled;self.error=None;self.closed=False
        self.condition=threading.Condition();self.pending=None;self.playing=False;self.generation=0
        self.thread=None;self.clips={};self.player=None;self.unknown=set()
        if not enabled:return
        cache=Path(cache).resolve()
        try:
            manifest=json.loads((cache/'manifest.json').read_text(encoding='utf-8'))
            for phrase in prompt_catalog():
                entry=manifest['clips'][phrase];path=(cache/entry['file']).resolve()
                if not path.is_relative_to(cache):raise ValueError('Audio path escaped cache')
                data=path.read_bytes()
                if hashlib.sha256(data).hexdigest()!=entry['sha256']:raise ValueError('Cached WAV changed')
                self.clips[phrase]=(path,wav_seconds(data))
        except (OSError,KeyError,TypeError,ValueError,wave.Error,EOFError) as error:
            raise RuntimeError('Cached app guidance is missing or invalid. Run tools/prepare_app_audio.py.') from error
        self.player=player or WindowsWavePlayer()
        self.thread=threading.Thread(target=self._run,daemon=True,name='viewbeyond-cached-guidance')
        self.thread.start()

    def say(self,text):
        if not self.enabled:return False
        parts=resolve_prompt(text,self.clips)
        with self.condition:
            if self.closed:return False
            if parts is None:
                self.error='No cached audio for the current instruction; on-screen guidance remains available.'
                if text not in self.unknown:
                    self.unknown.add(text);logging.warning(self.error)
            else:
                self.error=None
            self.generation+=1;self.pending=parts if parts is not None else [];self.condition.notify_all()
        return parts is not None

    def _run(self):
        try:
            while True:
                with self.condition:
                    self.condition.wait_for(lambda:self.closed or self.pending is not None)
                    if self.closed:break
                    parts=self.pending;generation=self.generation;self.pending=None;self.playing=True
                for phrase in parts:
                    with self.condition:
                        if self.closed or generation!=self.generation:break
                        path,seconds=self.clips[phrase]
                        self.player.play(path)
                        interrupted=self.condition.wait_for(lambda:self.closed or generation!=self.generation,timeout=seconds+.12)
                        if interrupted:self.player.stop();break
                with self.condition:
                    self.playing=False;self.condition.notify_all()
        except Exception as error:
            self.error='Cached audio playback failed: '+str(error)
            logging.warning(self.error)
        finally:
            try:self.player.stop()
            except Exception:pass
            with self.condition:
                self.playing=False;self.pending=None;self.closed=True;self.condition.notify_all()

    def wait_until_idle(self,timeout=4):
        with self.condition:
            return self.condition.wait_for(lambda:self.pending is None and not self.playing,timeout=timeout)

    def close(self):
        with self.condition:
            self.closed=True;self.generation+=1;self.pending=None;self.condition.notify_all()
        if self.thread:self.thread.join(timeout=1)
