"""Render app prompts with a compatible speech endpoint; no playback."""
import argparse
import hashlib
import json
import sys
from pathlib import Path
from urllib.request import Request,urlopen

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from viewbeyond.app_audio import CACHE,prompt_catalog
from viewbeyond.capture_audio import clip_key,wav_seconds
from viewbeyond.common import json_write
from viewbeyond.preview_calibration import PreviewCalibration
from viewbeyond.lid_range_calibration import EXPRESSION_STAGES
from viewbeyond.mouth_training import HOLD_CUE, POSES, PREPARE_SECONDS, RECORD_SECONDS


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--endpoint',required=True,help='Speech endpoint that returns WAV audio')
    parser.add_argument('--voice',default='af_heart')
    parser.add_argument('--speed',type=float,default=.95)
    args=parser.parse_args()
    CACHE.mkdir(parents=True,exist_ok=True);clips={}
    for phrase in prompt_catalog():
        path=CACHE/(clip_key(phrase,args.voice,args.speed)+'.wav')
        if not path.exists():
            payload=dict(model='tts-1',input=phrase,voice=args.voice,response_format='wav',speed=args.speed)
            request=Request(args.endpoint,data=json.dumps(payload).encode(),headers={'Content-Type':'application/json'},method='POST')
            with urlopen(request,timeout=60) as response:data=response.read()
            wav_seconds(data)
            temporary=path.with_suffix('.tmp');temporary.write_bytes(data);temporary.replace(path)
        data=path.read_bytes()
        clips[phrase]=dict(file=path.name,duration_seconds=wav_seconds(data),sha256=hashlib.sha256(data).hexdigest())
        print('Cached: '+phrase,flush=True)
    stages = list(PreviewCalibration.stages)
    stages.extend((start, end, name, phrase) for start,end,_,name,phrase in EXPRESSION_STAGES)
    stages.extend((0, PREPARE_SECONDS, name, phrase) for name,_,phrase in POSES)
    stages.append((0, RECORD_SECONDS, 'mouth hold', HOLD_CUE))
    for start,end,name,phrase in stages:
        if clips[phrase]['duration_seconds']>end-start-.5:
            raise ValueError('Voice clip does not fit existing calibration stage: '+name)
    json_write(CACHE/'manifest.json',dict(voice=args.voice,speed=args.speed,model='tts-1',clips=clips,
               calibration_timing_changed=False,playback_started=False))
    print(f'{len(clips)} app prompts ready. No playback or device start.')


if __name__=='__main__':main()
