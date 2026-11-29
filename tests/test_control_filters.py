import json,math,tempfile,unittest
from pathlib import Path
import numpy as np
from viewbeyond.control_filters import defaults,preset,validate,remap,OneEuro,SettingsStore,SMOOTHING_KEYS
from viewbeyond.social import SocialOutputs


def frame(t,score=0.):
    return {'timestamp':t,'gaze':{e:{'gaze':[8,0],'fresh':True} for e in ['left','right']},
            'eyes':{e:{'source':'geometry','boundary_supported':False,'fully_closed_score':score,'apparent_pupil_major_px':None} for e in ['left','right']}}


class ControlFilterTests(unittest.TestCase):
    def test_zero_wink_output_disables_isolation(self):
        config=defaults()
        config['channels']['wink_isolation']['output_max']=0.
        channel=validate(config)['channels']['wink_isolation']
        self.assertEqual(remap(1.,channel),0.)

    def test_loaded_profiles_share_smoothing_without_changing_eye_ranges(self):
        config=defaults()
        config['channels']['squint_left'].update(input_min=.12,mode='one_euro',min_cutoff=.7)
        config['channels']['squint_right'].update(input_min=.24,min_cutoff=5.)
        actual=validate(config)
        left,right=(actual['channels']['squint_'+eye] for eye in ('left','right'))
        self.assertEqual(left['input_min'],.12)
        self.assertEqual(right['input_min'],.24)
        self.assertEqual({key:left[key] for key in SMOOTHING_KEYS},{key:right[key] for key in SMOOTHING_KEYS})
        self.assertEqual(actual['channels']['closure_left']['mode'],'off')
        self.assertEqual(actual['channels']['pupil_left']['min_cutoff'],1.)

    def test_amplifies_comfortable_range_and_clamps(self):
        c=defaults()['channels']['brow_raise'];c.update(input_min=.15,input_max=.65)
        np.testing.assert_allclose([remap(x,c) for x in [0,.15,.4,.65,1]],[0,0,.5,1,1])

    def test_gaze_center_stays_neutral_with_asymmetric_limits(self):
        c=defaults()['channels']['gaze_horizontal'];c.update(input_min=-12,input_center=2,input_max=18)
        np.testing.assert_allclose([remap(x,c) for x in [-40,-12,2,18,40]],[-30,-30,0,30,30])

    def test_invalid_profiles_never_replace_current_settings(self):
        store=SettingsStore()
        for key,value in [('input_max',0),('beta',float('nan')),('min_cutoff',0)]:
            c=defaults();c['channels']['brow_raise'][key]=value
            with self.assertRaises(ValueError):store.replace(c)
        self.assertEqual(store.snapshot()[1],defaults())

    def test_profiles_round_trip(self):
        with tempfile.TemporaryDirectory() as folder:
            path=Path(folder)/'controls.json';s=SettingsStore(path);c=preset('One Euro - steady');s.replace(c);s.save()
            self.assertEqual(SettingsStore(path).snapshot()[1],c)
            self.assertFalse(path.with_suffix('.json.tmp').exists())

    def test_stationary_noise_is_reduced(self):
        f=OneEuro();raw=[.5+.04*math.sin(i*1.7) for i in range(240)]
        out=[f.update(x,i/120,1,0,1) for i,x in enumerate(raw)]
        self.assertLess(np.std(out[120:]),np.std(raw[120:])*.15)

    def test_beta_reduces_fast_motion_lag(self):
        slow=OneEuro();fast=OneEuro()
        for f in [slow,fast]:f.update(0,0,1,0,1)
        self.assertGreater(fast.update(1,1/90,1,5,1),slow.update(1,1/90,1,0,1)+.4)

    def test_gap_resets_filter_and_bad_timestamps_reject(self):
        f=OneEuro();f.update(0,0,1,0,1);self.assertEqual(f.update(1,1,1,0,1),1)
        with self.assertRaises(ValueError):f.update(.5,1,1,0,1)
        with self.assertRaises(ValueError):f.update(float('nan'),2,1,0,1)

    def test_timestamps_make_behavior_similar_across_frame_rates(self):
        values=[]
        for hz in [60,120]:
            f=OneEuro();f.update(0,0,1,0,1)
            for i in range(1,hz+1):value=f.update(1,i/hz,1,0,1)
            values.append(value)
        self.assertLess(abs(values[0]-values[1]),.001)

    def test_live_range_edit_applies_without_recalibrating_model(self):
        store=SettingsStore();social=SocialOutputs(settings_store=store)
        social.update(frame(0),brow_raise=.4)
        c=defaults();c['channels']['brow_raise'].update(input_max=.4,mode='off');store.replace(c)
        out=social.update(frame(.01),brow_raise=.4)
        self.assertEqual(out['brow_raise'],1)

    def test_range_boost_cannot_bypass_cross_intent(self):
        store=SettingsStore();c=preset('One Euro - balanced');c['channels']['cross_strength'].update(input_max=.1,output_min=.4)
        store.replace(c);s=SocialOutputs(settings_store=store)
        for i in range(60):out=s.update(frame(i/90),cross_intent=.5)
        self.assertEqual(out['cross_amount'],0)
        self.assertAlmostEqual(out['eyes']['left']['yaw_deg']-out['eyes']['right']['yaw_deg'],1.75)

    def test_very_slow_squint_filter_does_not_slow_full_blinks(self):
        store=SettingsStore();c=preset('One Euro - steady')
        for e in ['left','right']:c['channels']['squint_'+e].update(min_cutoff=.05,beta=0)
        store.replace(c);s=SocialOutputs(settings_store=store);s.update(frame(0),squint_left=1,squint_right=1)
        for i in range(1,11):out=s.update(frame(i/90,.99),squint_left=1,squint_right=1)
        self.assertLess(out['eyes']['left']['opening'],.002);self.assertLess(out['eyes']['right']['opening'],.002)

    def test_presets_validate_and_do_not_share_mutable_values(self):
        a=preset('One Euro - balanced');a['channels']['brow_raise']['beta']=19
        self.assertEqual(validate(preset('Tested baseline')),defaults())
        self.assertNotEqual(preset('One Euro - balanced')['channels']['brow_raise']['beta'],19)
