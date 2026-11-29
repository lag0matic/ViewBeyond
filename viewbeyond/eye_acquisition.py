"""Beyond acquisition exercises and cue provenance; contains no model or camera code.

Routine ideas follow Project-Babble/BabbleCalibration (reticle, convergence,
dilation) and Babble-Guided-Dataset-Capture (prepare/perform/relax). This is an
adaptation to ViewBeyond's existing stereo scene and timestamped recorder.
"""
from __future__ import annotations
import copy
import json
from pathlib import Path

BLOCKS=('gaze','expressions','events','crossing','pupils')
LABEL_CONTRACT={
    'version':1,
    'cue':'Instructed gesture, side and effort; never a measured expression.',
    'gaze':'Target direction from rendered geometry; assumes fixation.',
    'pupil':'Display gray is a stimulus, not measured pupil diameter.',
    'crossing':'Deliberate crossing cue is distinct from ordinary near fixation.',
    'observations':'Each eye remains unknown until reviewed, including the companion eye during a wink.',
    'fit':'Group by declared fit/session; never split neighbouring frames across training and validation.'}


def observation_template():
    return {eye:{'fully_closed':None,'squint':None,'wide':None,'brow':None,'visibility':None,'apparent_pupil_major_px':None}
            for eye in ('left','right')}


def validate_context(group,fit_id,role):
    if not group or not fit_id or role not in ('train','validation','test'):
        raise ValueError('Eye acquisition requires capture group, unique fit ID and dataset role.')
    return {'capture_group':group,'fit_id':fit_id,'dataset_role':role,
            'fit_confirmation':'Operator declares this fit ID; re-seat between separate fit passes.'}


def check_fit_assignment(sessions,context):
    for path in Path(sessions).glob('*/meta.json'):
        previous=json.loads(path.read_text())
        if (previous.get('capture_group')==context['capture_group'] and previous.get('fit_id')==context['fit_id']
                and previous.get('dataset_role')!=context['dataset_role']):
            raise ValueError('This fit is already assigned to a different dataset role: '+str(path))


def add_exercises(add,config,blocks=None):
    selected=list(BLOCKS if blocks is None else blocks)
    if not selected or len(set(selected))!=len(selected) or not set(selected)<=set(BLOCKS):
        raise ValueError('Unknown, duplicate or empty eye acquisition block selection')
    options=config['protocol'].get('eye_acquisition',{})
    repeats=options.get('event_repeats',2)
    if type(repeats) is not int or not 1<=repeats<=5:raise ValueError('Event repeats must be 1..5')
    event_positions=options.get('event_positions',[[0,0]])
    if not isinstance(event_positions,list) or not event_positions or any(
        not isinstance(pair,list) or len(pair)!=2 or any(type(v) not in (int,float) for v in pair)
        or not -15<=pair[0]<=15 or not -10<=pair[1]<=10 for pair in event_positions):
        raise ValueError('Event positions require comfortable yaw/pitch pairs within15/10degrees')
    settle=options.get('event_settle_seconds',2.)
    if type(settle) not in (int,float) or not 1<=settle<=5:raise ValueError('Event settling must be1..5seconds')
    def step(block,prompt,seconds,gesture='relax',side='both',effort=None,**kwargs):
        cue={'gesture':gesture,'side':side,'effort':effort,
             'context':kwargs.pop('expression_context','relaxed'),
             'gaze_supervision':kwargs.pop('gaze_supervision',False)}
        add('eye_acquisition',prompt,seconds,capture_block=block,cue=cue,**kwargs)
    def relax(block,seconds=2.5):
        step(block,'Relax your eyes and face.',seconds,kind='recovery',speech_prompt='')
    for block in BLOCKS:
        if block not in selected:continue
        if block=='gaze':
            step(block,'Follow the dot. Keep your face relaxed.',6,kind='instruction')
            grid=[(0,0),(-15,0),(15,0),(0,-10),(0,10)]
            if options.get('expanded_gaze',False):grid += [(-12,-8),(12,-8),(-12,8),(12,8)]
            for yaw,pitch in grid:
                step(block,'Follow the dot.',2.5,'fixate',kind='fixation',yaw=yaw,pitch=pitch,
                     gaze_supervision=True,speech_prompt='')
            if options.get('smooth_gaze',False):
                step(block,'Follow the dot smoothly. Keep your head comfortably still.',8,kind='instruction')
                for yaw,pitch,duration in [(15,0,12),(0,10,12),(12,8,16)]:
                    step(block,'Follow the moving dot.',duration,'pursue',kind='gaze_sweep',yaw=yaw,pitch=pitch,
                         speed=.5,gaze_supervision=True,speech_prompt='')
            step(block,'Keep watching the dot while gently turning your head.',6,kind='instruction')
            step(block,'Watch the fixed dot. Turn your head gently.',8,'fixate',kind='fixation',
                 world_locked=True,gaze_supervision=True,speech_prompt='')
        elif block=='expressions':
            step(block,'Keep following the dot. Make each expression, then relax.',7,kind='instruction')
            poses=[('smile','gentle','Smile gently.'),('smile','broad','Give a comfortable broad smile.'),
                   ('squint','gentle','Squint gently. Do not fully close your eyes.'),
                   ('squint','moderate','Make a moderate squint. Keep some opening.'),
                   ('squint','firm','Squint firmly, as comfortably as you can.'),
                   ('brow_raise','comfortable','Raise your brows.'),('brow_lower','comfortable','Lower your brows.'),
                   ('wide','comfortable','Open your eyes wide. Relax your brows.')]
            for gesture,effort,prompt in poses:
                step(block,prompt,5,gesture,effort=effort,kind='pose',pose=gesture+'_'+effort)
                relax(block)
            for yaw in (-12,12):
                step(block,'Look at the dot with a moderate squint.',5,'squint',effort='moderate',
                     kind='pose',pose='squint_moderate',yaw=yaw)
                relax(block)
        elif block=='events':
            varied=len(event_positions)>1
            if varied:step(block,'Follow the dot before each tone. Make one quick gesture at the tone, then relax.',8,kind='instruction')
            for smiling in (False,True):
                if smiling:step(block,'Keep a comfortable smile for the next quick gestures.',6,'smile',kind='instruction')
                for gesture,side,action in [('wink','left','left wink'),('wink','right','right wink'),('blink','both','blink with both eyes')]:
                    step(block,f'One quick {action} at each tone. Relax between cues.',7,gesture,side,
                         kind='instruction',pose='event_instruction',expression_context='smiling' if smiling else 'relaxed')
                    for repetition in range(repeats):
                        yaw,pitch=event_positions[repetition%len(event_positions)]
                        if varied:
                            step(block,'Watch the dot and get ready.',settle,'smile' if smiling else 'relax',
                                 kind='event_prepare',yaw=yaw,pitch=pitch,speech_prompt='',
                                 expression_context='smiling' if smiling else 'relaxed')
                        step(block,'One quick '+action+(' while smiling.' if smiling else '.'),1.25,
                             gesture,side,kind='brief_event',pose=('smiling_' if smiling else '')+gesture+'_'+side,
                             speech_prompt='Now.',yaw=yaw,pitch=pitch,expression_context='smiling' if smiling else 'relaxed')
                        step(block,'Keep smiling.' if smiling else 'Relax naturally.',2.25,
                             'smile' if smiling else 'relax',kind='recovery',speech_prompt='',yaw=yaw,pitch=pitch,
                             expression_context='smiling' if smiling else 'relaxed')
            relax(block,4)
        elif block=='crossing':
            step(block,'First, follow the dot as it moves nearer and farther.',7,kind='instruction')
            step(block,'Follow the moving dot naturally.',8,'near_far_fixation',kind='near_far',
                 target_distance_m=2.,end_target_distance_m=.5,gaze_supervision=True,speech_prompt='')
            step(block,'Next, deliberately cross your eyes briefly when asked, then relax.',7,kind='instruction')
            for _ in range(2):
                step(block,'Cross now.',3,'deliberate_cross',
                     kind='pose',pose='cross_intent')
                step(block,'Relax. Look at the dot normally.',4,'relax',kind='recovery',pose='neutral_expression')
        elif block=='pupils':
            step(block,'Keep following the dot. Brightness will change gradually.',7,kind='instruction')
            step(block,'Let your eyes adjust to the dim scene.',12,'fixate',kind='adaptation',gray=12,
                 hide_text=True,gaze_supervision=True)
            old=12
            for level in (64,160,12):
                step(block,'Keep following the dot.',2,'fixate',kind='ramp',gray=old,end_gray=level,
                     hide_text=True,gaze_supervision=True,speech_prompt='')
                for yaw in (0,-12,12):
                    step(block,'Keep following the dot.',4,'fixate',kind='fixation',gray=level,yaw=yaw,
                         hide_text=True,gaze_supervision=True,speech_prompt='')
                old=level
    return selected


def group_plan(group):
    """A preparation plan, not proof that any headset re-seat happened."""
    return {'capture_group':group,'status':'prepared, not recorded','label_contract':copy.deepcopy(LABEL_CONTRACT),
            'passes':[{'fit_id':'fit-01','dataset_role':'train','blocks':list(BLOCKS)},
                      {'fit_id':'fit-02','dataset_role':'train','blocks':['expressions','events','crossing']},
                      {'fit_id':'fit-03','dataset_role':'validation','blocks':list(BLOCKS)}],
            'between_passes':'Stop the session, remove and re-seat the headset, then confirm the new fit ID. Do not adjust the headset during a pass.'}
