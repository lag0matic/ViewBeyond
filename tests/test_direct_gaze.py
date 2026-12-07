import copy
import math
import struct
import unittest
from unittest.mock import Mock

from viewbeyond.desktop_app import DesktopApp
from viewbeyond.osc_output import direct_gaze_header, direct_gaze_message


class DirectGazeTests(unittest.TestCase):
    def test_binocular_angles_use_vrchat_order_and_sign(self):
        header = direct_gaze_header('/test')
        eyes = {'left': {'pitch_deg': 12, 'yaw_deg': 19},
                'right': {'pitch_deg': -7, 'yaw_deg': -16}}
        packet = {'avatar': {'eyes': eyes}, 'gaze_fresh': True}
        message = direct_gaze_message(header, packet)
        self.assertEqual(header, b'/test/viewbeyond/directGaze\0,ffff\0\0\0')
        self.assertEqual(struct.unpack('>4f', message[len(header):]), (-12, 19, 7, -16))
        for bad in (None, math.nan, math.inf):
            eyes['right']['yaw_deg'] = bad
            self.assertIsNone(direct_gaze_message(header, packet))
        eyes['right']['yaw_deg'] = -16
        packet['gaze_fresh'] = False
        self.assertIsNone(direct_gaze_message(header, packet))

    def test_live_toggle_saves_only_the_preference_and_recovers_on_write_error(self):
        app = Mock()
        app.face_profile = {'model':'chosen.onnx','output':{'integrated_bridge':True}}
        original = copy.deepcopy(app.face_profile)
        app.direct_gaze.get.return_value = True
        DesktopApp.change_direct_gaze(app)
        self.assertEqual(app.save_profile.call_args.args[0], {**original,'output':{'integrated_bridge':True,'direct_gaze':True}})
        self.assertTrue(app.output.direct_gaze)
        self.assertEqual(app.face_profile, original)
        app.output.direct_gaze = False
        app.save_profile.side_effect = OSError('disk unavailable')
        DesktopApp.change_direct_gaze(app)
        self.assertFalse(app.output.direct_gaze)
        app.direct_gaze.set.assert_called_once_with(False)
