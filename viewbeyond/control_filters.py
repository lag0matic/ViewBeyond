"""User range mapping and timestamp-based One Euro control filtering."""
from __future__ import annotations
import copy
import json
import math
import os
import threading
from pathlib import Path

CHANNELS={
    'gaze_horizontal':('Horizontal gaze',-30.,30.),
    'gaze_vertical':('Vertical gaze',-24.,24.),
    'brow_raise':('Brow raise',0.,1.),'brow_lower':('Brow lower',0.,1.),
    'squint_left':('Left squint',0.,1.),'squint_right':('Right squint',0.,1.),
    'wide_left':('Left eye wide',0.,1.),'wide_right':('Right eye wide',0.,1.),
    'wink_isolation':('Wink isolation',0.,1.),
    'cross_detection':('Cross detection',0.,1.),
    'closure_left':('Left closure',0.,1.),'closure_right':('Right closure',0.,1.),
    'pupil_left':('Left pupil',0.,1.),'pupil_right':('Right pupil',0.,1.),
    'cross_strength':('Intentional crossing',0.,1.)}

SMOOTHING_KEYS = ('mode', 'min_cutoff', 'beta', 'derivative_cutoff')


def smoothing_channels(name):
    if name.endswith(('_left', '_right')):
        kind = name.rsplit('_', 1)[0]
        return kind+'_left', kind+'_right'
    return (name,)


def defaults():
    channels={}
    for name,(_,lo,hi) in CHANNELS.items():
        channels[name]={'input_min':lo,'input_max':hi,'output_min':lo,'output_max':hi,
                        'mode':'baseline','min_cutoff':1.5,'beta':1.,'derivative_cutoff':1.}
        if name.startswith('gaze_'):
            channels[name].update(input_center=0.,min_cutoff=3.,beta=.03)
        if name.startswith('pupil_'):channels[name].update(min_cutoff=1.,beta=.1)
        if name.startswith('squint_'):channels[name]['min_cutoff']=3.
        if name.startswith('wide_'):channels[name].update(input_min=.55,input_max=.95,min_cutoff=3.)
        if name.startswith('closure_'):channels[name]['mode']='off'
    return {'version':1,'channels':channels}


def bigscreen_control_profile():
    profile = defaults()
    for eye in ('left', 'right'):
        profile['channels']['closure_' + eye].update(input_min=.20, input_max=.95)
        profile['channels']['squint_' + eye].update(output_max=.50)
        profile['channels']['pupil_' + eye].update(input_min=.10, input_max=.90, mode='off')
    return profile


def preset(name):
    config=defaults()
    if name=='Tested baseline':return config
    if name not in ('One Euro - balanced','One Euro - steady'):raise ValueError('Unknown preset')
    for key,c in config['channels'].items():
        if key.startswith('closure_'):continue
        c['mode']='one_euro'
        if name.endswith('steady'):c['min_cutoff']*=.5
    return config


def validate(config):
    # Extend existing saved profiles without replacing their tuned ranges.
    if isinstance(config,dict) and config.get('version')==1 and isinstance(config.get('channels'),dict):
        additions={'wide_left','wide_right','wink_isolation','cross_detection','closure_left','closure_right'}
        old=[set(CHANNELS)-additions,set(CHANNELS)-{'wink_isolation','cross_detection','closure_left','closure_right'},
             set(CHANNELS)-{'cross_detection','closure_left','closure_right'},set(CHANNELS)-{'closure_left','closure_right'}]
        if set(config['channels']) in old:
            config=copy.deepcopy(config)
            for name in set(CHANNELS)-set(config['channels']):config['channels'][name]=defaults()['channels'][name]
    if not isinstance(config,dict) or config.get('version')!=1 or not isinstance(config.get('channels'),dict) or set(config['channels'])!=set(CHANNELS):
        raise ValueError('Invalid control profile version or channels')
    strength = config.get('partial_closure_strength', 1.)
    if isinstance(strength, bool) or not isinstance(strength, (float, int)) or not 0. <= strength <= 1.:
        raise ValueError('Partial closure strength must be between zero and one')
    result=copy.deepcopy(config)
    for name,c in result['channels'].items():
        expected=set(defaults()['channels'][name])
        if name.startswith('closure_') and isinstance(c,dict) and 'squint_midpoint' in c:
            expected.add('squint_midpoint')
        if not isinstance(c,dict) or set(c)!=expected:raise ValueError(f'Unexpected settings for {name}')
        if c['mode'] not in ('baseline','one_euro','off'):raise ValueError('Unknown smoothing mode')
        for key in expected-{'mode'}:
            if isinstance(c[key],bool) or not isinstance(c[key],(float,int)) or not math.isfinite(c[key]):
                raise ValueError(f'{name}: {key} must be a finite number')
        if c['input_max']-c['input_min']<.001:raise ValueError('Input maximum must exceed minimum by at least 0.001')
        if 'squint_midpoint' in c and not .18<=c['squint_midpoint']<=.78:
            raise ValueError('Invalid tuned squint midpoint')
        _,lo,hi=CHANNELS[name]
        disabled_wink = name=='wink_isolation' and c['output_min']==c['output_max']==0.
        if not disabled_wink and not lo<=c['output_min']<c['output_max']<=hi:
            raise ValueError(f'Output range must stay between {lo:g} and {hi:g}')
        if 'input_center' in c:
            if not -45<=c['input_min']<c['input_center']<c['input_max']<=45:
                raise ValueError('Gaze input minimum < center < maximum, within -45 to 45 degrees')
            if not c['output_min']<0<c['output_max']:raise ValueError('Gaze output range must include zero')
        elif not 0<=c['input_min']<c['input_max']<=1:raise ValueError('Expression input range must be within 0 to 1')
        if not .05<=c['min_cutoff']<=30 or not 0<=c['beta']<=20 or not .05<=c['derivative_cutoff']<=20:
            raise ValueError('One Euro settings outside supported range')
    # Existing profiles can have different eye filters. Use the left-eye settings
    # for each shared type while retaining both eyes' independently tuned ranges.
    for name, channel in result['channels'].items():
        if name.endswith('_left'):
            right = result['channels'][smoothing_channels(name)[1]]
            right.update({key:channel[key] for key in SMOOTHING_KEYS})
    return result


def remap(value,c,midpoint_weight=1.):
    if 'input_center' in c:
        center=c['input_center']
        if value<center:return max(c['output_min'],(value-center)/(center-c['input_min'])*-c['output_min'])
        return min(c['output_max'],(value-center)/(c['input_max']-center)*c['output_max'])
    fraction=min(1.,max(0.,(value-c['input_min'])/(c['input_max']-c['input_min'])))
    if 'squint_midpoint' in c and fraction < .85 and midpoint_weight>0:
        mid=c['squint_midpoint']
        if fraction <= mid:
            tuned=.55*fraction/mid
        else:
            tuned=.55+.30*(fraction-mid)/(.85-mid)
        fraction=fraction+(tuned-fraction)*midpoint_weight
    return c['output_min']+fraction*(c['output_max']-c['output_min'])


class OneEuro:
    def __init__(self):self.time=None;self.value=None;self.velocity=0.

    def reset(self):self.time=None;self.value=None;self.velocity=0.

    def update(self,value,timestamp,min_cutoff,beta,derivative_cutoff):
        if not math.isfinite(value) or not math.isfinite(timestamp):raise ValueError('Finite sample and timestamp required')
        if self.time is not None and timestamp<=self.time:raise ValueError('Increasing timestamps required')
        dt=None if self.time is None else timestamp-self.time
        if dt is None or dt>.25:
            self.value=value;self.velocity=0.
        else:
            def alpha(cutoff):
                r=2*math.pi*cutoff*dt
                return r/(1+r)
            derivative=(value-self.value)/dt
            self.velocity+=alpha(derivative_cutoff)*(derivative-self.velocity)
            cutoff=min_cutoff+beta*abs(self.velocity)
            self.value+=alpha(cutoff)*(value-self.value)
        self.time=timestamp
        return self.value


class SettingsStore:
    def __init__(self,path=None):
        self.path=Path(path) if path else None
        self.lock=threading.Lock();self.revision=0;self.telemetry={}
        self.on_change=None
        self.config=validate(json.loads(self.path.read_text(encoding='utf-8-sig'))) if self.path and self.path.exists() else defaults()

    def snapshot(self):
        with self.lock:return self.revision,copy.deepcopy(self.config)

    def replace(self,config):
        config=validate(config)
        with self.lock:
            self.config=config;self.revision+=1;revision=self.revision
        if self.on_change:self.on_change(revision,copy.deepcopy(config))

    def save(self,path=None):
        path=Path(path) if path else self.path
        if path is None:raise ValueError('Choose a profile path')
        _,config=self.snapshot();path.parent.mkdir(parents=True,exist_ok=True)
        temporary=path.with_suffix(path.suffix+'.tmp')
        temporary.write_text(json.dumps(config,indent=2,allow_nan=False)+'\n',encoding='utf-8')
        os.replace(temporary,path)

    def publish(self,values):
        with self.lock:self.telemetry=copy.deepcopy(values)

    def current_values(self):
        with self.lock:return copy.deepcopy(self.telemetry)


class ControlFilters:
    def __init__(self,store=None):
        self.store=store;self.revision=-1;self.config=defaults();self.telemetry={}
        self.filters={name:OneEuro() for name in CHANNELS}

    def refresh(self):
        if self.store and self.store.revision!=self.revision:self.revision,self.config=self.store.snapshot()

    def baseline(self,name):return self.config['channels'][name]['mode']=='baseline'

    def process(self,name,value,timestamp,force_zero=False,filter_input=False,bypass_smoothing=False,midpoint_weight=1.):
        c=self.config['channels'][name];mapped=0. if force_zero else remap(float(value),c,midpoint_weight)
        f=self.filters[name]
        source=float(value) if filter_input else mapped
        if c['mode']=='one_euro' and not bypass_smoothing:
            filtered=f.update(source,timestamp,c['min_cutoff'],c['beta'],c['derivative_cutoff'])
        else:f.reset();filtered=source
        output=remap(filtered,c) if filter_input else filtered
        self.telemetry[name]={'raw':float(value),'mapped':mapped,'output':output}
        if filter_input:self.telemetry[name]['filtered_input']=filtered
        return output

    def observed(self,name,value):
        if name in self.telemetry:self.telemetry[name]['output']=float(value)

    def publish(self):
        if self.store:self.store.publish(self.telemetry)
