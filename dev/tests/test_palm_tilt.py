import unittest
from types import SimpleNamespace

import numpy as np
from teleop_3d import PalmTilt


def hand(pitch, lean=0):
    points = [SimpleNamespace(x=0., y=0., z=0.) for _ in range(21)]
    for i in (5, 9, 13, 17):
        points[i] = SimpleNamespace(
            x=.08 * np.cos(pitch) * np.sin(lean),
            y=-.08 * np.cos(pitch) * np.cos(lean),
            z=.08 * np.sin(pitch))
    return points


class TiltTests(unittest.TestCase):
    def test_lean_does_not_change_pitch(self):
        tilt = PalmTilt()
        tilt.update(hand(.3), 0)
        for i, lean in enumerate(np.linspace(0, np.pi, 100), 1):
            self.assertAlmostEqual(tilt.update(hand(.3, lean), i / 30), 0)

    def test_fast_signed_response_and_extended_range(self):
        for target in (-1.2, 1.2):
            tilt = PalmTilt()
            tilt.update(hand(0), 0)
            for i in range(1, 7):
                value = tilt.update(hand(target), i / 30)
            self.assertLess(abs(value - target), .08)

    def test_crossing_camera_axis_stays_monotonic(self):
        for sign in (-1, 1):
            tilt = PalmTilt()
            tilt.update(hand(sign * 1.0), 0)
            values = []
            for i, pitch in enumerate(np.linspace(1.0, 2.1, 100), 1):
                values.append(sign * tilt.update(hand(sign * pitch), i / 30))
            self.assertTrue(np.all(np.diff(values) >= -1e-9))
            self.assertGreater(values[-1], 1.0)

    def test_camera_axis_lateral_noise_does_not_bias_pitch(self):
        tilt = PalmTilt()
        tilt.update(hand(np.pi / 2), 0)
        for i in range(1, 61):
            points = hand(np.pi / 2)
            for k in (5, 9, 13, 17):
                points[k].x += .004 * (-1)**i
            self.assertAlmostEqual(tilt.update(points, i / 30), 0)

    def test_invalid_data_does_not_poison_filter(self):
        tilt = PalmTilt()
        tilt.update(hand(0), 0)
        self.assertIsNone(tilt.update(hand(float('nan')), .1))
        self.assertAlmostEqual(tilt.update(hand(.4), .2), .4)

    def test_small_jitter_is_smoothed(self):
        tilt = PalmTilt()
        tilt.update(hand(0), 0)
        values = [tilt.update(hand(.02 * (-1)**i), i / 30)
                  for i in range(1, 61)]
        self.assertLess(max(abs(v) for v in values), .006)
