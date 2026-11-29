import numpy as np

from viewbeyond.lid_range_calibration import EyeRangeCalibration, suggest_range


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
    tune = EyeRangeCalibration(100.)
    for start, scores in [(102.9, [.10, .10]), (108.1, [.55, .94]), (113.6, [.98, .98])]:
        sample = dict(zip(('closure_left', 'closure_right'), scores),
                      brow_lower=0., wide_left=0., wide_right=0.)
        for timestamp in np.linspace(start, start + .8, 20):
            tune.update(timestamp, sample, True)
            tune.update(timestamp + .001, {}, False)
    _, result = tune.update(131., {}, True)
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
    _, result = tune.update(31., {}, True)
    assert result['brow_lower'] == dict(input_min=.115, input_max=.70)
    assert 'brow_raise' not in result
    assert result['wide_left'] == dict(input_min=.115, input_max=.75)
    assert result['wide_right'] is None
