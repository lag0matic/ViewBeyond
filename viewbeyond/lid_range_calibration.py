"""Guided range suggestions for Bigscreen eye and brow controls."""
import numpy as np


SQUINT_PROMPT = 'Make a moderate squint. Keep some opening.'
CLOSED_PROMPT = 'Close both eyes gently and hold until you hear relax.'
EXPRESSION_STAGES = (
    (0., 4.5, 2.8, 'neutral', 'Relax your face and look ahead.'),
    (4.5, 10., 3.5, 'squint', SQUINT_PROMPT),
    (10., 15., 3.5, 'closed', CLOSED_PROMPT),
    (15., 18.5, 2.2, 'rest', 'Relax. Look ahead.'),
    (18.5, 22.5, 2.3, 'brow_lower', 'Lower your brows.'),
    (22.5, 28., 3.6, 'wide', 'Open your eyes wide. Relax your brows.'),
    (28., 30.5, None, 'recovery', 'Relax. Look ahead.'),
)
EXPRESSION_CHANNELS = ('brow_lower', 'wide_left', 'wide_right')


def suggest_range(neutral, squint, closed):
    if min(len(neutral), len(squint), len(closed)) < 15:
        return None
    rest = float(np.quantile(neutral, .80))
    squint_typical, squint_high = np.quantile(squint, [.80, .90])
    closed_low = float(np.quantile(closed, .20))
    # A held closure is often stronger than a quick blink. Leave headroom
    # unless the observed squint requires a higher threshold.
    upper = min(closed_low, max(.95, squint_high + .07))
    # Keep a typical prompted squint at least 45% open at the standard output range.
    lower = max(rest + .04, .60 * squint_typical, (squint_typical - .55 * upper) / .45)
    if closed_low < .80 or upper - squint_high < .05 or upper - lower < .12:
        return None
    return {'input_min': round(float(lower), 3), 'input_max': round(float(upper), 3)}


def suggest_expression_range(positive, negatives):
    if len(positive) < 15 or any(len(group) < 15 for group in negatives):
        return None
    # Use settled gesture quantiles rather than a single peak or low frame.
    floor = max(float(np.quantile(group, .90)) for group in negatives) + .015
    ceiling = float(np.quantile(positive, .75))
    if ceiling - floor < .06 or np.quantile(positive, .25) - floor < .03:
        return None
    return {'input_min': round(floor, 3), 'input_max': round(ceiling, 3)}


class EyeRangeCalibration:
    def __init__(self, start):
        self.start = start
        self.samples = {phase: [] for _, _, settle, phase, _ in EXPRESSION_STAGES if settle is not None}

    def update(self, timestamp, scores, active):
        elapsed = timestamp - self.start
        for start, end, settle, phase, prompt in EXPRESSION_STAGES:
            if start <= elapsed < end:
                if active and settle is not None and start + settle <= elapsed <= end - .15:
                    self.samples[phase].append(scores)
                return prompt, None
        ranges = {
            name: suggest_range(*(self.values(name, phase) for phase in ('neutral', 'squint', 'closed')))
            for name in ('closure_left', 'closure_right')
        }
        for name, positive, controls in (
            ('brow_lower', 'brow_lower', ('wide',)),
            ('wide_left', 'wide', ('brow_lower', 'squint')),
            ('wide_right', 'wide', ('brow_lower', 'squint')),
        ):
            ranges[name] = suggest_expression_range(
                self.values(name, positive),
                [self.values(name, phase) for phase in ('neutral', 'rest', *controls)])
        return None, ranges

    def values(self, channel, phase):
        return [scores[channel] for scores in self.samples[phase]]
