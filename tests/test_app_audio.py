import hashlib
import io
import json
import tempfile
import threading
import unittest
import wave
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from viewbeyond.app_audio import CachedSpeech,prompt_catalog,resolve_prompt
from viewbeyond.preview_calibration import PreviewCalibration


class Player:
    def __init__(self):self.played=[];self.stops=0;self.started=threading.Event();self.second=threading.Event()
    def play(self,path):
        self.played.append(Path(path).name);self.started.set()
        if len(self.played)>=2:self.second.set()
    def stop(self):self.stops+=1


class AppAudioTests(unittest.TestCase):
    def cache(self,folder,seconds=.01):
        buffer=io.BytesIO()
        with wave.open(buffer,'wb') as wav:
            wav.setnchannels(1);wav.setsampwidth(2);wav.setframerate(8000)
            wav.writeframes(b'\0\0'*int(8000*seconds))
        data=buffer.getvalue();clips={}
        for i,phrase in enumerate(prompt_catalog()):
            name=f'{i}.wav';(folder/name).write_bytes(data)
            clips[phrase]={'file':name,'sha256':hashlib.sha256(data).hexdigest()}
        (folder/'manifest.json').write_text(json.dumps({'clips':clips}))
        return clips

    def test_every_calibration_outcome_and_gap_warning_resolves_to_cached_clauses(self):
        catalog=prompt_catalog()
        for crossed in (False,True):
            for wide in ([False,False],[False,True],[True,False],[True,True]):
                calibration=PreviewCalibration.__new__(PreviewCalibration)
                calibration.complete=True;calibration.accepted=crossed;calibration.wide=SimpleNamespace(accepted=wide)
                _,prompt=calibration.update(60.,None)
                for eyes in ('','left','right','left and right'):
                    combined=prompt+(' Squint range is unavailable for the '+eyes+' eye. Relax and repeat eye calibration.' if eyes else '')
                    parts=resolve_prompt(combined,catalog)
                    self.assertIsNotNone(parts)
                    self.assertEqual(' '.join(parts),combined)

    def test_calibration_separates_quick_blinks_with_a_distinct_cue_each_time(self):
        for stages in (PreviewCalibration.stages,PreviewCalibration.bigscreen_stages):
            self.assertEqual([stage[2] for stage in stages[3:8]],['squint','lid_rest','blink_guide','blink_1','blink_2'])
            self.assertNotEqual(stages[6][3],stages[7][3])
            self.assertTrue(all(a[1]==b[0] for a,b in zip(stages,stages[1:])))
        prompts=[s[3].lower() for s in PreviewCalibration.stages]
        self.assertFalse(any('uncrossed' in p or 'do not cross' in p for p in prompts))
        self.assertEqual(sum('cross' in p for p in prompts),1)

    def test_latest_cue_interrupts_old_clip_and_close_stops_worker_without_synthesis(self):
        with tempfile.TemporaryDirectory() as d,patch('subprocess.Popen',side_effect=AssertionError('No speech process')):
            folder=Path(d);clips=self.cache(folder,seconds=2.)
            player=Player();speech=CachedSpeech(cache=folder,player=player)
            try:
                speech.say('Cross your eyes now, and hold.')
                self.assertTrue(player.started.wait(1))
                speech.say('Relax. Look ahead.')
                self.assertTrue(player.second.wait(1))
                self.assertEqual(player.played[-1],clips['Relax. Look ahead.']['file'])
                speech.close()
                self.assertFalse(speech.thread.is_alive())
                self.assertGreaterEqual(player.stops,1)
            finally:speech.close()

    def test_composed_status_plays_in_order_and_unknown_cue_stays_text_only(self):
        with tempfile.TemporaryDirectory() as d:
            folder=Path(d);clips=self.cache(folder);player=Player()
            speech=CachedSpeech(cache=folder,player=player)
            try:
                phrases=['Eye tracking is ready. Gaze, blinks and brows are live.',
                         'Widening is unavailable for the left eye.']
                self.assertTrue(speech.say(' '.join(phrases)))
                self.assertTrue(speech.wait_until_idle(2))
                self.assertEqual(player.played,[clips[p]['file'] for p in phrases])
                with self.assertLogs(level='WARNING'):
                    self.assertFalse(speech.say('Unknown future instruction'))
                self.assertTrue(speech.error)
            finally:speech.close()

    def test_disabled_audio_does_not_read_cache_or_create_player(self):
        with patch('viewbeyond.app_audio.WindowsWavePlayer',side_effect=AssertionError('No playback')):
            speech=CachedSpeech(False,cache=Path('nonexistent'))
            self.assertFalse(speech.say('anything'));speech.close()

    def test_changed_wav_is_rejected_before_worker_or_playback(self):
        with tempfile.TemporaryDirectory() as d:
            folder=Path(d);clips=self.cache(folder)
            (folder/next(iter(clips.values()))['file']).write_bytes(b'changed')
            with patch('viewbeyond.app_audio.WindowsWavePlayer',side_effect=AssertionError('No playback')):
                with self.assertRaisesRegex(RuntimeError,'Cached app guidance'):
                    CachedSpeech(cache=folder)
