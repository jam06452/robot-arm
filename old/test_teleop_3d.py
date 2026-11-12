import unittest

import numpy as np

from teleop_3d import advance_target, map_displacement


class RelativeControlsTest(unittest.TestCase):
    def test_relative_axes(self):
        home = np.array([25., 0., 20.])
        np.testing.assert_allclose(map_displacement([0, 0, 0], home), home)
        np.testing.assert_allclose(map_displacement([3, 4, -5], home), [35, -6, 28])

    def test_workspace(self):
        np.testing.assert_allclose(
            map_displacement([100, 100, -100], [25, 0, 20]), [40, -25, 42])
        np.testing.assert_allclose(
            map_displacement([-100, -100, 100], [25, 0, 20]), [10, 25, 0])

    def test_speed_limit_and_long_gap(self):
        current = np.zeros(3)
        desired = np.array([30., 40., 0.])
        self.assertAlmostEqual(np.linalg.norm(advance_target(current, desired, .02)), .6)
        self.assertAlmostEqual(np.linalg.norm(advance_target(current, desired, 10)), 3)
        np.testing.assert_array_equal(advance_target(current, desired, 0), current)
        np.testing.assert_array_equal(advance_target(current, current, .02), current)


class TiltTest(unittest.TestCase):
    def hand(self, angle):
        from types import SimpleNamespace
        points = [SimpleNamespace(x=0., y=0., z=0.) for _ in range(21)]
        for i in (5, 9, 13, 17):
            points[i] = SimpleNamespace(x=0., y=-.08*np.cos(angle), z=.08*np.sin(angle))
        return points

    def test_neutral_and_signed_bending(self):
        from teleop_3d import PalmTilt
        for direction in (-1, 1):
            tilt = PalmTilt()
            self.assertEqual(tilt.update(self.hand(.2), 0), 0)
            for i in range(1, 101):
                result = tilt.update(self.hand(.2 + direction*.4), i*.02)
            self.assertAlmostEqual(result, direction*.4, places=4)

    def test_first_frame_after_loss_updates(self):
        from teleop_3d import PalmTilt
        tilt = PalmTilt()
        tilt.update(self.hand(0), 0)
        tilt.tracking_lost()
        self.assertAlmostEqual(tilt.update(self.hand(.5), 1), .5)
        # Degenerate palm uses the same loss path.
        points = self.hand(0)
        for point in points:
            point.y = point.z = 0
        self.assertIsNone(tilt.update(points, 2))
        self.assertAlmostEqual(tilt.update(self.hand(-.5), 3), -.5)

    def test_finger_curl_does_not_change_tilt(self):
        from teleop_3d import PalmTilt
        tilt = PalmTilt()
        hand = self.hand(.3)
        tilt.update(hand, 0)
        for i in (4, 8, 12, 16, 20):
            hand[i].z = .1
        self.assertAlmostEqual(tilt.update(hand, .1), 0)


class RotationTest(unittest.TestCase):
    def test_twist_wrap_and_calibration(self):
        from types import SimpleNamespace
        from teleop_3d import PalmRoll
        def hand(angle):
            points = [SimpleNamespace(x=0., y=-.08, z=0.) for _ in range(21)]
            points[0] = SimpleNamespace(x=0., y=0., z=0.)
            for index, sign in ((5, -1), (17, 1)):
                points[index] = SimpleNamespace(x=sign*.04*np.cos(angle), y=-.08,
                                                z=sign*.04*np.sin(angle))
            return points
        tracker = PalmRoll()
        self.assertEqual(tracker.update(hand(3.0), 0), 0)
        for i in range(1, 101):
            value = tracker.update(hand(-2.8), i*.02)
        self.assertAlmostEqual(value, 2*np.pi-5.8, places=4)
        self.assertEqual(PalmRoll().update(hand(-2.8), 0), 0)

    def test_roll_is_independent_of_palm_pitch_and_lean(self):
        from types import SimpleNamespace
        from teleop_3d import palm_roll_rad
        for twist in (-.8, 0, .8):
            palm = np.zeros((21, 3))
            palm[[5, 9, 13, 17], 1] = -.08
            across = .04*np.array([np.cos(twist), 0, np.sin(twist)])
            palm[5] -= across
            palm[17] += across
            for pitch in (-1., 0., 1.):
                rotation = np.array([[1, 0, 0], [0, np.cos(pitch), -np.sin(pitch)],
                                     [0, np.sin(pitch), np.cos(pitch)]])
                points = [SimpleNamespace(x=x, y=y, z=z) for x, y, z in palm @ rotation.T]
                self.assertAlmostEqual(palm_roll_rad(points), twist)
            for lean in (-.6, .6):
                rotation = np.array([[np.cos(lean), -np.sin(lean), 0],
                                     [np.sin(lean), np.cos(lean), 0], [0, 0, 1]])
                points = [SimpleNamespace(x=x, y=y, z=z) for x, y, z in palm @ rotation.T]
                self.assertAlmostEqual(palm_roll_rad(points), twist)

    def test_roll_saturation_reversal_and_loss(self):
        from unittest.mock import patch
        from teleop_3d import PalmRoll
        tracker = PalmRoll()
        with patch('teleop_3d.palm_roll_rad') as angle:
            for i in range(101):
                angle.return_value = i * .1
                tracker.update([], i*.1)
            self.assertEqual(tracker.unwrapped, 2.0)
            angle.return_value = 9.9
            tracker.update([], 10.1)
            self.assertAlmostEqual(tracker.unwrapped, 1.9)
            angle.return_value = None
            self.assertIsNone(tracker.update([], 10.2))
            held = tracker.filtered
            angle.return_value = -1.5  # unseen motion must not be unwrapped
            self.assertAlmostEqual(tracker.update([], 11), held)
            angle.return_value = -1.6
            tracker.update([], 11.1)
            self.assertAlmostEqual(tracker.unwrapped, held-.1)
            tracker.tracking_lost()
            angle.return_value = 2.5
            self.assertAlmostEqual(tracker.update([], 12), tracker.filtered)

    def test_orientation_limits_and_missing_input(self):
        from teleop_3d import advance_orientation
        self.assertEqual(advance_orientation(.3, None, 0, (-1, 1), .1), .3)
        self.assertAlmostEqual(advance_orientation(0, 1, 0, (-1, 1), .02), .04)
        self.assertEqual(advance_orientation(1, 3, 0, (-1, 1), .1), 1)


class GripperTest(unittest.TestCase):
    def test_full_fist_and_finite_time_endpoint(self):
        from teleop_3d import gripper_target, advance_gripper
        low, high = -.17453, 1.74533
        self.assertAlmostEqual(gripper_target(.75, low, high), low)
        self.assertAlmostEqual(gripper_target(.05, low, high), high)
        current = high
        for _ in range(20):
            current = advance_gripper(current, low, low, high, .02)
        self.assertEqual(current, low)
        self.assertGreater(gripper_target(.4, low, high), low)


if __name__ == "__main__":
    unittest.main()
