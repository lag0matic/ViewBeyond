import numpy as np

from viewbeyond.lid_range_calibration import EyeRangeCalibration, StartupLids, suggest_range
from viewbeyond.control_filters import defaults, remap, validate


def test_suggestions_leave_room_between_squint_and_closed_scores():
    ranges = suggest_range([.10] * 20, [.82] * 20, [.98] * 20)
    assert .60 < ranges['input_min'] < .82
    assert .90 < ranges['input_max'] <= .98
    opening = (ranges['input_max'] - .82) / (ranges['input_max'] - ranges['input_min'])
    assert opening >= .44


def test_bad_reference_does_not_produce_ranges():
    assert suggest_range([.10] * 20, [.94] * 20, [.96] * 20) is None
    assert suggest_range([.10] * 20, [.40] * 20, [.70] * 20) is None
    assert suggest_range([.10] * 5, [.40] * 20, [.96] * 20) is None


def test_each_eye_is_independent_and_inactive_frames_are_ignored():
    tune = EyeRangeCalibration(100.,{'left':{'blink_peaks':[.99,.98]}})
    for start, scores in [(102.9, [.10, .10]), (108.1, [.55, .94]), (113.6, [.98, .98])]:
        sample = dict(zip(('closure_left', 'closure_right'), scores),
                      brow_lower=0., wide_left=0., wide_right=0.)
        for timestamp in np.linspace(start, start + .8, 20):
            tune.update(timestamp, sample, True)
            tune.update(timestamp + .001, {}, False)
    for start in (136.,138.5,146.5,149.):
        for t in np.arange(0,1.,.02):
            peak = .96 if .2<t<.31 else .10
            companion=.62 if peak>.9 else .10
            tune.update(start+t,dict(closure_left=peak if start<146 else companion,
                                     closure_right=companion if start<146 else peak),True)
    _, result = tune.update(152., {}, True)
    assert result['closure_left'] is not None
    assert result['closure_right'] is None


def test_full_tune_uses_other_gestures_as_controls_for_widening():
    tune = EyeRangeCalibration(0.)
    rest = dict(closure_left=.10, closure_right=.10,
                brow_raise=.10, brow_lower=.10, wide_left=.10, wide_right=.10)
    for start, adjustments in (
        (2.9, {}), (8.1, dict(closure_left=.55, closure_right=.55)),
        (13.6, dict(closure_left=.98, closure_right=.98)), (17.25, {}),
        (20.9, dict(brow_lower=.70, wide_right=.79)),
        (26.2, dict(wide_left=.75, wide_right=.80)),
    ):
        for timestamp in np.linspace(start, start + .6, 20):
            tune.update(timestamp, rest | adjustments, True)
    _, result = tune.update(52., {}, True)
    assert result['brow_lower'] == dict(input_min=.115, input_max=.70)
    assert 'brow_raise' not in result
    assert result['wide_left'] == dict(input_min=.115, input_max=.75)
    assert result['wide_right'] is None


def test_fit_reference_requires_two_distinct_recovered_blinks_for_each_eye():
    fit=StartupLids()
    for k,value in [('neutral',.1),('squint',.4),('lid_rest',.12)]:
        for t in np.arange(0,.8,.01):
            fit.collect(k,t,(value,value))
    for k in ('blink_1','blink_2'):
        for t in np.arange(0,1.6,.02):
            pulse=.98 if .20<t<.35 else .1
            fit.collect(k,t,(pulse, pulse if k=='blink_1' else .1))
    refs=fit.result()
    assert refs=={'left':None,'right':None}


def test_two_separate_winks_do_not_make_a_bilateral_blink():
    fit=StartupLids()
    for phase,value in [('neutral',.1),('squint',.4),('lid_rest',.1)]:
        for i in range(25):fit.collect(phase,i*.02,(value,value))
    for phase in ('blink_1','blink_2'):
        for i in range(90):
            fit.collect(phase,i*.02,(.98 if 12<=i<=17 else .1,.98 if 55<=i<=60 else .1))
    assert fit.result()=={'left':None,'right':None}
    for phase in ('blink_1','blink_2'):
        fit.samples[phase]=[(t,(v[0],v[0])) for t,v in fit.samples[phase]]
    assert all(ref['blink_peaks']==[.98,.98] for ref in fit.result().values())


def test_bilateral_winks_keep_custom_closure_limit_and_still_measure_squint():
    limits={'closure_left':.93,'closure_right':.98}
    tune=EyeRangeCalibration(0.,{e:{'blink_peaks':[.99,.98]} for e in ('left','right')},limits)
    for phase,val in [('neutral',.1),('squint',.5),('closed',.99)]:
        tune.samples[phase]=[dict(closure_left=val,closure_right=val)]*25
    for phase in tune.pulses:
        tune.pulses[phase]=[(i*.02,(v,v)) for i in range(60) for v in [.98 if 18<=i<=24 else .1]]
    for j,eye in enumerate(('left','right')):
        result=tune.lid_range(j,eye)
        assert 'input_max' not in result
        assert result['squint_midpoint']==round((.5-result['input_min'])/(limits['closure_'+eye]-result['input_min']),3)


def test_profile_midpoint_is_monotone_and_preserves_old_endpoints():
    config=defaults()
    old=config['channels']['closure_left']
    reference=[remap(v,old) for v in np.linspace(0,1,101)]
    old['squint_midpoint']=.27
    restored=validate(config)['channels']['closure_left']
    new=[remap(v,restored) for v in np.linspace(0,1,101)]
    assert new[27]==.55 and new[0]==0 and new[-1]==1
    assert new[85:]==reference[85:] and np.min(np.diff(new))>0
