import copy,math,struct,unittest
from unittest.mock import patch
import numpy as np
from viewbeyond.face_profile import FACE_NAMES,transform,validate_profile,FaceRunner
from viewbeyond.face_capture import BabbleJpegParser
from viewbeyond.control_filters import OneEuro
from viewbeyond.osc_output import osc_message,eye_expressions,OscOutput


def profile():
    return {'version':1,'calibration':{name:{'Lower':0,'Upper':1,'Min':0,'Max':1} for name in FACE_NAMES},
            'filter':{'enabled':False,'min_cutoff':.1,'beta':2.3,'derivative_cutoff':1},
            'camera_transform':{'Roi':{'X':0,'Y':0,'Width':0,'Height':0},'Gamma':1.,'RotationRadians':0.,
                                'UseHorizontalFlip':False,'UseVerticalFlip':False,'UseRedChannel':False}}


class FaceMigrationTests(unittest.TestCase):
    def test_serial_parser_accepts_split_headers_and_multiple_frames(self):
        jpeg=b'\xff\xd8frame\xff\xd9';packet=b'\xff\xa0\xff\xa1'+struct.pack('<H',len(jpeg))+jpeg
        p=BabbleJpegParser();self.assertEqual(p.feed(b'noise'+packet[:3]),[])
        self.assertEqual(p.feed(packet[3:]+packet),[jpeg,jpeg])

    def test_serial_parser_rejects_bad_jpeg_tail_and_recovers(self):
        good=b'\xff\xd8ok\xff\xd9';bad=b'\xff\xd8badno!'
        encode=lambda x:b'\xff\xa0\xff\xa1'+struct.pack('<H',len(x))+x
        self.assertEqual(BabbleJpegParser().feed(encode(bad)+encode(good)),[good])

    def test_parser_noise_buffer_is_bounded(self):
        p=BabbleJpegParser();self.assertEqual(p.feed(b'x'*1000000),[]);self.assertLessEqual(len(p.buffer),3)

    def test_brightness_is_multiplier_not_power_gamma(self):
        t=profile()['camera_transform'];t['Gamma']=2
        np.testing.assert_array_equal(transform(np.array([[40,200],[80,130]],np.uint8),t,(2,2)),[[80,255],[160,255]])

    def test_zero_roi_means_full_frame(self):
        image=np.arange(16,dtype=np.uint8).reshape(4,4);t=profile()['camera_transform']
        np.testing.assert_array_equal(transform(image,t,(4,4)),image)
        t['Roi']={'X':1,'Y':1,'Width':2,'Height':2}
        np.testing.assert_array_equal(transform(image,t,(2,2)),image[1:3,1:3])

    def test_invalid_calibration_rejects_without_model_fallback(self):
        p=profile();p['calibration']['jawOpen']['Upper']=0
        with self.assertRaises(ValueError):validate_profile(p)

    def test_face_tensor_and_ranges_match_baballonia_contract(self):
        class Session:
            def run(self,outputs,inputs):
                self.tensor=inputs['input'];return [np.full((1,45),.4,np.float32)]
        runner=FaceRunner.__new__(FaceRunner);runner.profile=profile();runner.names=FACE_NAMES
        runner.profile['calibration']['jawOpen'].update(Lower=.2,Upper=.6)
        runner.session=Session();runner.input_name='input';runner.filters={n:OneEuro() for n in FACE_NAMES}
        r=runner.update(np.full((224,224),255,np.uint8),0,already_transformed=True)
        self.assertEqual(runner.session.tensor.shape,(1,1,224,224));self.assertEqual(runner.session.tensor.dtype,np.float32)
        self.assertAlmostEqual(float(runner.session.tensor.max()),1);self.assertAlmostEqual(r['output']['jawOpen'],.5,places=6)
        self.assertEqual(len(r['output']),45)

    def test_osc_packet_is_aligned_big_endian_float(self):
        packet=osc_message('/jawOpen',.25);self.assertEqual(len(packet)%4,0)
        self.assertTrue(packet.startswith(b'/jawOpen\0'));self.assertEqual(packet[-8:-4],b',f\0\0')
        self.assertEqual(struct.unpack('>f',packet[-4:])[0],.25)
        with self.assertRaises(ValueError):osc_message('/jawOpen',float('nan'))

    def test_gaze_uses_vrcft_tangent_coordinates_and_keeps_crossing(self):
        eyes={e:{'yaw_deg':v,'pitch_deg':10,'opening':1,'pupil':.5} for e,v in [('left',20),('right',-20)]}
        values=eye_expressions({'avatar':{'eyes':eyes,'brow_raise':.7,'brow_lower':.1},'squint':[.2,.3]})
        self.assertAlmostEqual(math.degrees(math.atan(values['leftEyeX'])),20)
        self.assertAlmostEqual(math.degrees(math.atan(values['rightEyeX'])),-20)
        self.assertAlmostEqual(math.degrees(math.atan(values['leftEyeY'])),10)
        self.assertEqual(values['leftEyeBrowRaise'],.7)

    def test_expression_output_survives_missing_gaze(self):
        eyes={e:{'yaw_deg':None,'pitch_deg':None,'opening':v,'squint':.3,'wide':.4,'pupil':.6}
              for e,v in [('left',0.),('right',1.)]}
        values=eye_expressions({'avatar':{'eyes':eyes,'brow_raise':.7,'brow_lower':.1},'squint':[0,0]})
        self.assertNotIn('leftEyeX',values);self.assertNotIn('rightEyeY',values)
        self.assertEqual(values['leftEyeLid'],0.);self.assertEqual(values['rightEyeLid'],1.)
        self.assertEqual(values['leftEyeSquint'],.3);self.assertEqual(values['leftEyeBrowRaise'],.7)
        self.assertEqual(values['viewbeyond/rightEyeWide'],.4);self.assertEqual(values['viewbeyond/eyePupil'],.6)

    def test_missing_axis_does_not_suppress_other_eye_or_lids(self):
        eyes={'left':{'yaw_deg':10.,'pitch_deg':None,'opening':.2,'pupil':.5},
              'right':{'yaw_deg':-20.,'pitch_deg':5.,'opening':.8,'pupil':.5}}
        values=eye_expressions({'avatar':{'eyes':eyes},'squint':[.1,.2]})
        self.assertNotIn('leftEyeX',values);self.assertNotIn('leftEyeY',values)
        self.assertAlmostEqual(math.degrees(math.atan(values['rightEyeX'])),-20.)
        self.assertEqual(values['leftEyeLid'],.2);self.assertEqual(values['rightEyeLid'],.8)

    def test_output_ignores_stale_face_samples(self):
        output=OscOutput({'address':'127.0.0.1','port':8888,'prefix':''},lambda:None,
                         lambda:{'timestamp':-100,'output':{'jawOpen':.5}},integrated=False)
        class Socket:
            def sendto(self,*args):raise AssertionError('Stale face value was sent')
            def close(self):pass
        def wait(seconds):
            if getattr(wait,'called',False):return True
            wait.called=True;return False
        with patch('viewbeyond.osc_output.socket.socket',return_value=Socket()),patch.object(output.stop_event,'wait',side_effect=wait):output.run()
        self.assertIsNone(output.error);self.assertEqual(output.stats['messages'],0)
