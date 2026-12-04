"""Render app prompts with a compatible speech endpoint; no playback."""
import argparse
import hashlib
import io
import json
import sys
import wave
from pathlib import Path
from urllib.request import Request,urlopen
import numpy as np

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from viewbeyond.app_audio import CACHE,prompt_catalog
from viewbeyond.capture_audio import CACHE as CAPTURE_CACHE, clip_key,wav_seconds
from viewbeyond.common import json_write
from viewbeyond.preview_calibration import PreviewCalibration
from viewbeyond.lid_range_calibration import EXPRESSION_STAGES, TONE_PROMPTS
from viewbeyond.mouth_training import HOLD_CUE, POSES, PREPARE_SECONDS, RECORD_SECONDS


def cue_tone():
    rate = 24000
    t = np.arange(round(.14*rate))/rate
    envelope = np.clip(np.minimum(t, t[-1]-t)/.012,0,1)
    pcm = (.19*32767*np.sin(2*np.pi*660*t)*envelope).astype('<i2')
    buffer = io.BytesIO()
    with wave.open(buffer,'wb') as clip:
        clip.setparams((1,2,rate,0,'NONE','not compressed'))
        clip.writeframes(pcm.tobytes())
    return buffer.getvalue()


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--endpoint',help='Speech endpoint for phrases missing from both local caches')
    parser.add_argument('--voice',default='af_heart')
    parser.add_argument('--speed',type=float,default=.95)
    args=parser.parse_args()
    CACHE.mkdir(parents=True,exist_ok=True);clips={}
    for phrase in prompt_catalog():
        path=CACHE/(clip_key(phrase,args.voice,args.speed)+'.wav')
        if not path.exists():
            if phrase in TONE_PROMPTS:
                data=cue_tone()
            elif (CAPTURE_CACHE/path.name).is_file():
                data=(CAPTURE_CACHE/path.name).read_bytes()
            elif args.endpoint:
                payload=dict(model='tts-1',input=phrase,voice=args.voice,response_format='wav',speed=args.speed)
                request=Request(args.endpoint,data=json.dumps(payload).encode(),headers={'Content-Type':'application/json'},method='POST')
                with urlopen(request,timeout=60) as response:data=response.read()
            else:
                parser.error(f'Missing recorded phrase "{phrase}". Supply --endpoint to generate it.')
            wav_seconds(data)
            temporary=path.with_suffix('.tmp');temporary.write_bytes(data);temporary.replace(path)
        data=path.read_bytes()
        clips[phrase]=dict(file=path.name,duration_seconds=wav_seconds(data),sha256=hashlib.sha256(data).hexdigest())
        print('Cached: '+phrase,flush=True)
    stages = list(PreviewCalibration.stages)
    stages.extend(PreviewCalibration.bigscreen_stages)
    stages.extend((start, end, name, phrase) for start,end,_,name,phrase in EXPRESSION_STAGES)
    stages.extend((0, PREPARE_SECONDS, name, phrase) for name,_,phrase in POSES)
    stages.append((0, RECORD_SECONDS, 'mouth hold', HOLD_CUE))
    for start,end,name,phrase in stages:
        if clips[phrase]['duration_seconds']>end-start-.5:
            raise ValueError('Voice clip does not fit existing calibration stage: '+name)
    temporary=CACHE/'manifest.json.tmp'
    json_write(temporary,dict(voice=args.voice,speed=args.speed,model='tts-1',clips=clips,playback_started=False))
    temporary.replace(CACHE/'manifest.json')
    print(f'{len(clips)} app prompts ready. No playback or device start.')


if __name__=='__main__':main()
