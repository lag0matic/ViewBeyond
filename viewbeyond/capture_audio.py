"""Pre-generated capture guidance. Network access is confined to the preparation tool."""
import hashlib
import io
import json
import wave
from pathlib import Path

from .common import ROOT

CACHE = ROOT / 'data/capture_audio'


def spoken_phrase(segment):
    if segment.kind == 'brief_event' or segment.hide_text:
        return ''
    if segment.kind == 'recovery' and segment.pose != 'neutral_expression':
        return ''
    if segment.speech_prompt == '':
        return ''
    return segment.prompt.replace('at each now', 'at each tone')


def clip_key(text, voice='af_heart', speed=0.95, model='tts-1'):
    return hashlib.sha256(json.dumps([text, voice, speed, model]).encode()).hexdigest()


def wav_seconds(data):
    with wave.open(io.BytesIO(data), 'rb') as clip:
        seconds = clip.getnframes() / clip.getframerate()
        if seconds <= 0:
            raise ValueError('Empty speech clip')
        return seconds


def apply_cached_audio(protocol, cache=CACHE):
    """Attach existing clips, extending holds without changing brief-event timing."""
    manifest = Path(cache) / 'manifest.json'
    if not manifest.is_file():
        return {}
    clips = json.loads(manifest.read_text(encoding='utf-8'))['clips']
    audio = {}
    total = 0.
    protocol.starts = []
    for index, segment in enumerate(protocol.segments):
        phrase = spoken_phrase(segment)
        clip = clips.get(phrase)
        if phrase and clip:
            path = Path(cache) / clip['file']
            if not path.is_file():
                raise ValueError('Missing cached instruction: ' + phrase)
            duration = wav_seconds(path.read_bytes())
            audio[str(index)] = {'path': str(path.resolve()), 'phrase': phrase, 'duration_seconds': duration}
            segment.duration = max(segment.duration, duration + 3., 8. if segment.kind == 'instruction' else 0.)
        elif phrase:
            raise ValueError('Regenerate capture audio for instruction: ' + phrase)
        protocol.starts.append(total)
        total += segment.duration
    protocol.duration = total
    return audio
