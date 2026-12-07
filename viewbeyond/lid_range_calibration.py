"""Guided range suggestions for Bigscreen eye and brow controls."""
import numpy as np


SQUINT_PROMPT = 'Look ahead. Squint both eyes halfway and hold.'
CLOSED_PROMPT = 'Close both eyes gently and hold until you hear relax.'
BLINK_GUIDE = 'One quick blink with both eyes at each tone. Relax between cues.'
LEFT_GUIDE = 'One quick left wink at each tone. Relax between cues.'
RIGHT_GUIDE = 'One quick right wink at each tone. Relax between cues.'
# Separate visual instructions also retrigger the short sound in the desktop UI.
TONE_PROMPTS = ('Blink now.', 'Blink again.', 'Wink left now.', 'Wink left again.',
                'Wink right now.', 'Wink right again.')
EXPRESSION_STAGES = (
    (0., 4.5, 2.8, 'neutral', 'Relax your face and look ahead.'),
    (4.5, 10., 3.5, 'squint', SQUINT_PROMPT),
    (10., 15., 3.5, 'closed', CLOSED_PROMPT),
    (15., 18.5, 2.2, 'rest', 'Relax. Look ahead.'),
    (18.5, 22.5, 2.3, 'brow_lower', 'Lower your brows.'),
    (22.5, 28., 3.6, 'wide', 'Open your eyes wide. Relax your brows.'),
    (28., 30.5, None, 'recovery', 'Relax. Look ahead.'),
    (30.5, 36., None, 'left_guide', LEFT_GUIDE),
    (36., 38.5, 0., 'left_1', TONE_PROMPTS[2]),
    (38.5, 41., 0., 'left_2', TONE_PROMPTS[3]),
    (41., 46.5, None, 'right_guide', RIGHT_GUIDE),
    (46.5, 49., 0., 'right_1', TONE_PROMPTS[4]),
    (49., 51.5, 0., 'right_2', TONE_PROMPTS[5]),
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


def pulse_peak(samples, eye, rest, *, wink=False):
    """Require a brief rise followed by reopening within the same tone window."""
    if len(samples) < 8:
        return None
    times = np.array([row[0] for row in samples])
    values = np.array([row[1][eye] for row in samples])
    peak = int(np.argmax(values))
    # Reject isolated spikes, late/held closures and excessive gaps around the apex.
    nearby = (np.abs(times-times[peak]) <= .075) & (values >= values[peak]-.09)
    reopened = (times > times[peak]) & (times <= times[peak]+.85) & (values <= rest+.14)
    if (values[peak] < max(.78,rest+.35) or nearby.sum() < 2 or reopened.sum() < 3
            or not np.any((times < times[peak]) & (values <= rest+.18))):
        return None
    if wink:
        # Allow a counter-squint, including one that peaks a few frames later.
        companion = [pair[1-eye] for t,pair in samples if abs(t-times[peak]) <= .12]
        if values[peak] - max(companion) < .05:
            return None
    return float(values[peak])


class StartupLids:
    def __init__(self):
        self.samples = {name:[] for name in ('neutral','squint','lid_rest','blink_1','blink_2')}

    def collect(self, phase, seconds, scores):
        if phase in self.samples:
            self.samples[phase].append((seconds, tuple(scores)))

    def result(self):
        groups = [self.samples[k] for k in ('neutral','squint','lid_rest')]
        if min(map(len,groups)) < 12:
            return {'left':None,'right':None}
        rest, mid, recovery = [np.median([v for _,v in group], axis=0) for group in groups]
        blink_peaks = []
        for name in ('blink_1','blink_2'):
            trial = self.samples[name]
            peaks = [pulse_peak(trial,j,rest[j]) for j in (0,1)]
            if None in peaks or not any(
                    left >= peaks[0]-.14 and right >= peaks[1]-.14 for _,(left,right) in trial):
                return {'left':None,'right':None}
            blink_peaks.append(peaks)
        references = {}
        for j, eye in enumerate(('left','right')):
            peaks = [p[j] for p in blink_peaks]
            if recovery[j] > rest[j]+.14 or not rest[j]+.07 < mid[j] < min(peaks)-.10:
                references[eye] = None
            else:
                references[eye] = dict(rest=float(rest[j]), squint=float(mid[j]),
                                       recovery=float(recovery[j]), blink_peaks=peaks)
        return references


class EyeRangeCalibration:
    def __init__(self, start, startup_lids=None, closure_limits=None):
        self.start = start
        self.startup_lids = startup_lids or {}
        self.closure_limits = closure_limits or {}
        self.pulses = {name:[] for name in ('left_1','left_2','right_1','right_2')}
        self.samples = {phase: [] for _, _, settle, phase, _ in EXPRESSION_STAGES if settle is not None}

    def update(self, timestamp, scores, active):
        elapsed = timestamp - self.start
        for start, end, settle, phase, prompt in EXPRESSION_STAGES:
            if start <= elapsed < end:
                if active and settle is not None and start + settle <= elapsed <= end - .15:
                    if phase in self.pulses:
                        self.pulses[phase].append((elapsed-start, (scores['closure_left'],scores['closure_right'])))
                    else:
                        self.samples[phase].append(scores)
                return prompt, None
        ranges = {
            'closure_'+eye: self.lid_range(j, eye) for j,eye in enumerate(('left','right'))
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

    def lid_range(self, j, eye):
        channel = 'closure_'+eye
        neutral, squint, closed = [self.values(channel,k) for k in ('neutral','squint','closed')]
        suggested = suggest_range(neutral, squint, closed)
        reference = self.startup_lids.get(eye)
        if suggested is None or reference is None:
            return None
        rest = float(np.quantile(neutral,.8))
        mid = float(np.median(squint))
        own = [pulse_peak(self.pulses[eye+'_'+n],j,rest,wink=True) for n in ('1','2')]
        blink_limit=min(reference['blink_peaks'])
        if mid < rest+.07 or blink_limit < max(.88,mid+.12):
            return None
        companion = 'right' if eye=='left' else 'left'
        other = [self.pulses[companion+'_'+n] for n in ('1','2')]
        wink_valid = None not in own
        upper = suggested['input_max'] if wink_valid else self.closure_limits.get(channel)
        if upper is None:
            return None
        # A lower endpoint helps a consistently softer wink only if the companion
        # trials show headroom. Genuine bilateral movement must remain possible.
        other_rest=float(np.median(self.values('closure_'+companion,'neutral')))
        if wink_valid and all(pulse_peak(trial,1-j,other_rest,wink=True) is not None for trial in other):
            other_peak = max(max(pair[j] for _,pair in trial) for trial in other)
            if other_peak+.05 < min(min(own),blink_limit):
                upper = min(upper, max(.90, upper-.02, other_peak+.05, min(max(own),blink_limit)))
        lower = rest+.035
        if not lower+.04 < mid < upper-.09:
            return None
        result = dict(input_min=round(lower,3),
                      squint_midpoint=round(float(np.clip((mid-lower)/(upper-lower),.18,.78)),3))
        if wink_valid:
            result['input_max']=round(upper,3)
        return result

    def values(self, channel, phase):
        return [scores[channel] for scores in self.samples[phase]]
