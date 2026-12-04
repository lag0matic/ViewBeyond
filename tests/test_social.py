import unittest
import numpy as np
from viewbeyond.social import SocialOutputs,closure_curve
from viewbeyond.common import ROOT,load_config
from viewbeyond.protocol import Protocol
from viewbeyond.control_filters import SettingsStore,defaults


def sample(t,left=25,right=-25):
    return {'timestamp':t,'gaze':{e:{'gaze':[v,0],'fresh':True} for e,v in [('left',left),('right',right)]},
            'eyes':{e:{'source':'geometry','boundary_supported':False,'fully_closed_score':0.,'apparent_pupil_major_px':None} for e in ['left','right']}}


class SocialTests(unittest.TestCase):
    def test_partial_strength_preserves_blink_and_independent_squint_signal(self):
        def gesture(strength):
            store = SettingsStore()
            config = defaults()
            config['partial_closure_strength'] = strength
            for eye in ('left', 'right'):
                config['channels']['squint_'+eye]['mode'] = 'off'
            store.replace(config)
            social = SocialOutputs(settings_store=store)
            frames = []
            for index, score in enumerate((0., .6, .8, .999, 1., 0.)):
                reading = sample(index / 90)
                for eye in reading['eyes'].values():
                    eye.update(continuous_lid=True, fully_closed_score=score)
                frames.append(social.update(reading)['eyes']['right'])
            return frames

        base, light = gesture(1.), gesture(.45)
        for before, after in zip(base, light):
            self.assertEqual(before['squint'], after['squint'])
        self.assertAlmostEqual(1.-light[1]['opening'], .45*(1.-base[1]['opening']))
        self.assertGreater(light[2]['opening'], base[2]['opening'])
        for index in (0, 3, 4, 5):
            self.assertEqual(light[index]['opening'], base[index]['opening'])

    def test_gentler_curve_keeps_high_squints_open_and_full_blinks_immediate(self):
        config=defaults()
        for eye in ('left','right'):
            config['channels']['closure_'+eye].update(input_min=.2,input_max=.95)
            config['channels']['squint_'+eye].update(mode='one_euro',min_cutoff=.05,beta=0.)
        store=SettingsStore()
        store.replace(config)
        social=SocialOutputs(settings_store=store)
        for frame,score in enumerate((.2,.6,.8,.99,.2)):
            reading=sample(frame/90)
            for eye in reading['eyes'].values():
                eye.update(continuous_lid=True,fully_closed_score=score)
            output=social.update(reading)
            if frame in (1,2):
                self.assertGreater(output['eyes']['left']['opening'],.1)
            if frame==3:
                self.assertEqual(output['eyes']['left']['opening'],0.)
                self.assertEqual(output['eyes']['right']['opening'],0.)
            if frame==4:
                self.assertEqual(output['eyes']['left']['opening'],1.)
                self.assertEqual(output['eyes']['right']['opening'],1.)
        self.assertEqual(store.snapshot()[1],config)

    def test_one_euro_squint_smooths_continuous_lids_but_releases_blinks(self):
        store=SettingsStore()
        config=defaults()
        for eye in ('left','right'):
            config['channels']['squint_'+eye].update(mode='one_euro',min_cutoff=.7,beta=0.)
        store.replace(config)
        smoothed=SocialOutputs(settings_store=store)
        raw_store=SettingsStore()
        raw_config=defaults()
        for eye in ('left','right'):raw_config['channels']['squint_'+eye]['mode']='off'
        raw_store.replace(raw_config)
        raw=SocialOutputs(settings_store=raw_store)
        smooth_values,raw_values=[],[]
        for frame in range(180):
            reading=sample(frame/90)
            for eye in reading['eyes'].values():
                eye.update(continuous_lid=True,fully_closed_score=.5 + .08*(-1)**frame)
            filtered=smoothed.update(reading)
            direct=raw.update(reading)
            smooth_values.append(filtered['eyes']['left']['opening'])
            raw_values.append(direct['eyes']['left']['opening'])
            self.assertEqual(filtered['eyes']['left']['opening'],filtered['eyes']['right']['opening'])
        self.assertLess(np.std(smooth_values[90:]),np.std(raw_values[90:])*.15)
        for frame,closure in ((180,1.),(181,.4)):
            reading=sample(frame/90)
            for eye in reading['eyes'].values():eye.update(continuous_lid=True,fully_closed_score=closure)
            filtered=smoothed.update(reading)
            self.assertAlmostEqual(filtered['eyes']['left']['opening'],(1.-closure_curve(closure))**.72)

    def test_raw_disagreement_cannot_trigger_crossing(self):
        s=SocialOutputs()
        for i in range(30):r=s.update(sample(i/90))
        self.assertEqual(r['cross_amount'],0);self.assertAlmostEqual(r['eyes']['left']['yaw_deg']-r['eyes']['right']['yaw_deg'],1.75)

    def test_explicit_cross_intent_can_cross(self):
        s=SocialOutputs()
        for i in range(90):r=s.update(sample(i/90),cross_intent=1)
        self.assertGreater(r['eyes']['left']['yaw_deg']-r['eyes']['right']['yaw_deg'],27)

    def test_brief_intent_spike_does_not_cross(self):
        s=SocialOutputs();s.update(sample(0));r=s.update(sample(.01),cross_intent=1);r=s.update(sample(.05))
        self.assertEqual(r['cross_amount'],0)

    def test_cross_stays_inward_despite_sideways_gaze(self):
        s=SocialOutputs();s.update(sample(0,left=-25,right=-25))
        for i in range(1,91):r=s.update(sample(i/90,left=-40,right=-40),cross_intent=1)
        self.assertGreater(r['eyes']['left']['yaw_deg'],12)
        self.assertLess(r['eyes']['right']['yaw_deg'],-12)

    def test_brows_are_unsupported_until_supplied(self):
        r=SocialOutputs().update(sample(0));self.assertIsNone(r['brow_raise']);self.assertIsNone(r['brow_lower'])

    def test_bigscreen_brows_follow_widening_and_resolve_opposing_signals(self):
        social = SocialOutputs()
        reading = sample(0.)
        reading['relative_vergence_deg'] = 0.
        for eye in reading['eyes'].values():
            eye['continuous_lid'] = True
        neutral = social.update(reading, brow_raise=1., brow_lower=0.)
        self.assertEqual(neutral['brow_raise'], 0.)

        for frame in range(1, 61):
            reading['timestamp'] = frame / 90
            widened = social.update(reading, wide_right=1., brow_lower=0.)
        self.assertGreater(widened['brow_raise'], .75)
        self.assertEqual(widened['brow_lower'], 0.)

        for eye in reading['eyes'].values():
            eye['fully_closed_score'] = 1.
        reading['timestamp'] = 61 / 90
        blink = social.update(reading, wide_right=1., brow_lower=0.)
        self.assertEqual(blink['brow_raise'], 0.)

    def test_bigscreen_widening_cannot_reduce_brow_lower(self):
        with_widening = SocialOutputs()
        without_widening = SocialOutputs()
        for frame in range(180):
            reading = sample(frame / 90)
            reading['relative_vergence_deg'] = 0.
            lower = .06 if frame < 90 else .55
            expected = without_widening.update(reading, brow_lower=lower)
            actual = with_widening.update(reading, brow_lower=lower, wide_right=1.)
            self.assertEqual(actual['brow_lower'], expected['brow_lower'])
            if frame == 89:
                self.assertGreater(actual['brow_raise'], .5)
            if frame == 179:
                self.assertEqual(actual['brow_raise'], 0.)

    def test_bigscreen_partial_lids_smooth_without_delaying_a_blink(self):
        social = SocialOutputs()
        for frame, closure in enumerate((.4, .6, .4, .6, 1., .4)):
            reading = sample(frame / 90)
            reading['eyes']['left'].update(continuous_lid=True, fully_closed_score=closure)
            eye = social.update(reading)['eyes']['left']
            if 0 < frame < 4:
                self.assertGreater(eye['opening'], (1.-closure_curve(.5)) ** .72)
                self.assertLess(eye['opening'], (1.-closure_curve(.4)) ** .72)
            elif frame == 4:
                self.assertEqual(eye['opening'], 0.)
                self.assertEqual(eye['squint'], 0.)
            elif frame == 5:
                self.assertAlmostEqual(eye['opening'], (1.-closure_curve(.4)) ** .72)

    def test_closure_confidence_is_not_partial_lid_height(self):
        s=SocialOutputs();r=sample(0);r['eyes']['right']['fully_closed_score']=.2
        output=s.update(r);self.assertEqual(output['eyes']['right']['opening'],1)
        for i in range(1,30):
            r=sample(i/90);r['eyes']['right']['fully_closed_score']=.9;output=s.update(r)
        self.assertLess(output['eyes']['right']['opening'],.001)
        self.assertEqual(output['eyes']['left']['opening'],1)

    def test_squint_narrows_without_becoming_a_full_blink(self):
        s=SocialOutputs();r=sample(0);r['eyes']['right']['fully_closed_score']=.6
        for i in range(31):
            r['timestamp']=i/90;output=s.update(r,squint_left=1,squint_right=1)
        self.assertAlmostEqual(output['eyes']['left']['opening'],.35)
        self.assertAlmostEqual(output['eyes']['right']['opening'],.35,delta=.03)
        r=sample(.39);r['eyes']['right']['fully_closed_score']=.99
        output=s.update(r,squint_left=1,squint_right=1)
        self.assertLess(output['eyes']['right']['opening'],.03)
        self.assertAlmostEqual(output['eyes']['left']['opening'],.35)

    def test_force_close_cannot_override_higher_eye_specific_threshold(self):
        s=SocialOutputs()
        for i in range(20):
            r=sample(i/90)
            r['eyes']['right'].update(lid_closed_score=.93,lid_close_threshold=.95,lid_reopen_threshold=.94)
            output=s.update(r)
        self.assertEqual(output['eyes']['right']['opening'],1)
        for i in range(20,40):
            r=sample(i/90)
            r['eyes']['right'].update(lid_closed_score=.96,lid_close_threshold=.95,lid_reopen_threshold=.94)
            output=s.update(r)
        self.assertLess(output['eyes']['right']['opening'],.001)
        self.assertEqual(output['eyes']['left']['opening'],1)

    def test_ambiguous_intent_does_not_accumulate_activation_time(self):
        s=SocialOutputs();s.update(sample(0),cross_intent=1);s.update(sample(.1),cross_intent=.5)
        r=s.update(sample(.2),cross_intent=1);self.assertEqual(r['cross_amount'],0)

    def test_vertical_eye_alignment_is_preserved(self):
        s=SocialOutputs();r=sample(0);r['gaze']['left']['gaze'][1]=18;r['gaze']['right']['gaze'][1]=-18
        output=s.update(r);self.assertEqual(output['eyes']['left']['pitch_deg'],output['eyes']['right']['pitch_deg'])

    def test_measured_convergence_tracks_inward_motion_and_preserves_common_gaze(self):
        social = SocialOutputs()
        convergences = []
        for step, degrees in enumerate((0., 6., 12., 22., 12., 6., 0.)):
            for frame in range(30):
                reading = sample((30 * step + frame) / 90, 8. + degrees / 2, 8. - degrees / 2)
                reading['relative_vergence_deg'] = degrees
                output = social.update(reading, cross_intent=1.)
            left, right = (output['eyes'][eye]['yaw_deg'] for eye in ('left', 'right'))
            self.assertAlmostEqual((left + right) / 2., 8.)
            convergences.append(left - right)
        for actual, expected in zip(convergences, (1.75, 6.25, 12.25, 22.25, 12.25, 6.25, 1.75)):
            self.assertAlmostEqual(actual, expected, delta=.02)

    def test_measured_convergence_holds_through_a_wink_then_releases(self):
        social = SocialOutputs()
        for i in range(60):
            reading = sample(i / 90, 10., -10.)
            reading['relative_vergence_deg'] = 20.
            before = social.update(reading)
        reading = sample(.70, 32., -10.)
        reading['relative_vergence_deg'] = None
        reading['gaze']['left']['fresh'] = False
        during = social.update(reading)
        self.assertEqual(before['cross_amount'], during['cross_amount'])
        self.assertEqual(before['eyes']['right']['yaw_deg'], during['eyes']['right']['yaw_deg'])
        reading['timestamp'] = .80
        after = social.update(reading)
        self.assertLess(after['cross_amount'], during['cross_amount'])
        self.assertGreater(after['cross_amount'], 0.)

    def test_social_capture_does_not_make_expression_gaze_labels(self):
        p=Protocol(load_config(ROOT/'configs/social_capture.yaml'),['gaze','social_brows','cross_intent'])
        for i,s in enumerate(p.segments):
            if s.routine in ['social_brows','cross_intent']:
                state=p.sample(p.starts[i]+s.duration/2);self.assertFalse(state['gaze_prompted']);self.assertFalse(state['fixation_eligible'])
