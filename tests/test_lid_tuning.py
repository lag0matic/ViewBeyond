import unittest
import numpy as np
from viewbeyond.social import SocialOutputs
from viewbeyond.control_filters import defaults,validate
from viewbeyond.wide_eyes import PerFitWide
from viewbeyond.osc_output import eye_expressions
from test_social import sample
from viewbeyond.controls_panel import ControlsPanel


class LidTuningTests(unittest.TestCase):
    def test_controls_disposal_cancels_pending_poll_before_destroy(self):
        calls=[]
        class Root:
            def after_cancel(self,identifier):calls.append(('cancel',identifier))
            def destroy(self):calls.append(('destroy',))
        panel=ControlsPanel.__new__(ControlsPanel);panel.disposed=False;panel.poll_after='pending';panel.root=Root()
        panel.dispose();panel.dispose();panel.poll()
        self.assertEqual(calls,[('cancel','pending'),('destroy',)])
    def test_moderate_blink_closes_without_extra_confirmation_delay(self):
        s=SocialOutputs();s.update(sample(0));r=sample(.02);r['eyes']['right']['fully_closed_score']=.5
        self.assertLess(s.update(r)['eyes']['right']['opening'],.5)
        self.assertGreater(s.update(sample(.04))['eyes']['right']['opening'],.5)

    def test_strong_blink_stays_fast_and_has_no_minimum_closed_hold(self):
        s=SocialOutputs();s.update(sample(0));r=sample(.02);r['eyes']['right']['fully_closed_score']=.99
        s.update(r)
        self.assertGreater(s.update(sample(.04))['eyes']['right']['opening'],.5)
        self.assertGreater(s.update(sample(.12))['eyes']['right']['opening'],.95)

    def test_blink_recovery_into_squint_does_not_use_slow_narrowing_filter(self):
        s=SocialOutputs();s.update(sample(0))
        r=sample(.12);r['eyes']['right']['fully_closed_score']=.99
        self.assertLess(s.update(r,squint_right=1)['eyes']['right']['opening'],.01)
        r=sample(.14)
        opening=s.update(r,squint_right=1)['eyes']['right']['opening']
        self.assertGreater(opening,.2)
        self.assertLess(opening,.35)

    def test_opposite_partial_squint_does_not_become_full_blink(self):
        s=SocialOutputs();s.update(sample(0))
        for i in range(1,20):
            r=sample(i/90);r['eyes']['left']['fully_closed_score']=.99;r['eyes']['right']['fully_closed_score']=.6
            a=s.update(r,squint_right=.95)
        self.assertLess(a['eyes']['left']['opening'],.001)
        self.assertGreater(a['eyes']['right']['opening'],.35)

    def test_widening_is_independent_of_brows_and_releases_on_blink(self):
        s=SocialOutputs()
        for i in range(30):a=s.update(sample(i/90),wide_left=1,wide_right=.1,brow_raise=0)
        self.assertGreater(a['eyes']['left']['wide'],.99);self.assertEqual(a['eyes']['right']['wide'],0)
        self.assertEqual(a['brow_raise'],0)
        values=eye_expressions({'avatar':a,'squint':[0,0]})
        self.assertGreater(values['viewbeyond/leftEyeWide'],.99);self.assertEqual(values['leftEyeBrowRaise'],0)
        r=sample(.35);r['eyes']['left']['fully_closed_score']=.99
        self.assertEqual(s.update(r,wide_left=1)['eyes']['left']['wide'],0)

    def test_existing_profiles_keep_their_tuning_when_wide_controls_are_added(self):
        c=defaults();del c['channels']['wide_left'];del c['channels']['wide_right']
        del c['channels']['wink_isolation']
        del c['channels']['cross_detection']
        del c['channels']['closure_left'];del c['channels']['closure_right']
        c['channels']['brow_raise']['input_max']=.6
        extended=validate(c)
        self.assertEqual(extended['channels']['brow_raise']['input_max'],.6)
        self.assertEqual(extended['channels']['wide_left']['input_min'],.55)
        self.assertNotIn('wide_left',c['channels'])

    def test_per_fit_widening_can_separate_brow_negatives_and_reject_bad_reference(self):
        rng=np.random.default_rng(45);x=rng.normal(0,.02,(90,1792));neutral=x[:20].copy();pos=x[20:40].copy();neg=x[40:70].copy();recovery=x[70:].copy()
        pos[:,10]=4;pos[:,520]=4;neg[:,11]=4;neg[:,521]=4
        model=PerFitWide(np.ones(1792));model.fit(neutral,pos,neg,recovery)
        self.assertEqual(model.accepted,[True,True]);self.assertGreater(model.predict(pos).min(),.75)
        self.assertLess(model.predict(neg).max(),.55)
        bad=PerFitWide(np.ones(1792));bad.fit(neutral,neutral,neutral,recovery)
        self.assertEqual(bad.accepted,[False,False]);np.testing.assert_array_equal(bad.predict(pos),np.zeros((20,2)))

    def test_relaxation_fallback_keeps_only_the_eye_with_a_clear_margin(self):
        rng=np.random.default_rng(45)
        neutral,positive,ordinary,recovery=np.split(rng.normal(0,.02,(80,1792)),4)
        positive[:,[10,520]]=4.
        ordinary[:,[11,521]]=4.
        recovery[:,10]=2.4
        recovery[:,520]=4.
        model=PerFitWide(np.ones(1792),relaxation_fallback=True)
        model.fit(neutral,positive,ordinary,recovery)
        self.assertEqual(model.accepted,[True,False])
        self.assertGreater(model.eyes[0].quality['output_offset'],.55)
        self.assertGreater(np.quantile(model.predict(positive)[:,0],.25),.95)
        np.testing.assert_array_equal(model.predict(recovery),np.zeros((20,2)))
