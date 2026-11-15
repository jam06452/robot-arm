import sys
import unittest
from pathlib import Path
from types import SimpleNamespace as NS

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from tracking_filter import LandmarkFilter


def detection(x):
    return NS(hand_landmarks=[[NS(x=x, y=0., z=0.) for _ in range(21)]],
              hand_world_landmarks=[[NS(x=x / 10, y=0., z=0.) for _ in range(21)]],
              handedness=[])


class FilterTests(unittest.TestCase):
    def test_stationary_noise_and_motion(self):
        f = LandmarkFilter()
        rng = np.random.default_rng(42)
        noise = .5 + rng.normal(0, .008, 180)
        values = [f.update(detection(x), i / 30).hand_landmarks[0][0].x
                  for i, x in enumerate(noise)]
        self.assertLess(np.std(values[30:]), np.std(noise[30:]) * .5)
        for i in range(180, 195):
            value = f.update(detection(.7), i / 30).hand_landmarks[0][0].x
        self.assertAlmostEqual(value, .7, delta=.015)

    def test_spike_and_input_unchanged(self):
        f = LandmarkFilter()
        for i in range(10):
            f.update(detection(.5), i / 30)
        raw = detection(.9)
        filtered = f.update(raw, 10 / 30)
        self.assertEqual(raw.hand_landmarks[0][0].x, .9)
        self.assertAlmostEqual(filtered.hand_landmarks[0][0].x, .5)

    def test_loss_and_invalid_data(self):
        f = LandmarkFilter()
        f.update(detection(.5), 0)
        empty = NS(hand_landmarks=[], hand_world_landmarks=[], handedness=[])
        self.assertIs(f.update(empty, .03), empty)
        self.assertEqual(f.update(detection(.8), .06).hand_landmarks[0][0].x, .8)
        self.assertFalse(f.update(detection(float('nan')), .09).hand_landmarks)


if __name__ == '__main__':
    unittest.main()
