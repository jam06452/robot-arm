"""Temporal landmark filtering shared by the preview and robot controller."""
from collections import deque
from copy import copy
from math import pi

import numpy as np


class LandmarkFilter:
    """Three-frame spike rejection followed by speed-adaptive low-pass filtering.

    Separate normalized/image and metric/world states avoid mixing units.
    Missing detections are never filled with stale landmarks.
    """

    def __init__(self, min_cutoff=1.0, beta=(30., 40.), median=3):
        # min_cutoff (Hz) sets the smoothing at rest; beta raises the cutoff with landmark speed
        # (image units, world units). median is the spike-rejection window in frames: keep 3,
        # with 1 a single bad detector frame becomes a ~30 degree tilt jump. The defaults were
        # tuned on a synthetic 60 degree/0.3 s tilt with realistic noise: 90% rise 400 ms
        # (was 500), rest jitter 0.08 deg, glitch response 0.2 deg.
        self.min_cutoff, self.beta, self.median = min_cutoff, beta, median
        self.reset()

    def reset(self):
        self.history = deque(maxlen=self.median)
        self.value = self.previous = self.velocity = None
        self.timestamp = None
        self.label = None

    def update(self, result, timestamp):
        if not result.hand_landmarks or not result.hand_world_landmarks:
            self.reset()
            return result
        label = result.handedness[0][0].category_name if result.handedness else None
        raw = np.array([[(p.x, p.y, p.z) for p in hand]
                        for hand in (result.hand_landmarks[0], result.hand_world_landmarks[0])])
        if raw.shape != (2, 21, 3) or not np.isfinite(raw).all():
            self.reset()
            output = copy(result)
            output.hand_landmarks, output.hand_world_landmarks, output.handedness = [], [], []
            return output
        if (self.timestamp is not None and
                (timestamp <= self.timestamp or timestamp - self.timestamp > .3 or label != self.label)):
            self.reset()
        self.history.append(raw)
        sample = np.median(self.history, axis=0)
        if self.value is None:
            self.value = sample.copy()
            self.velocity = np.zeros_like(sample)
        else:
            dt = timestamp - self.timestamp
            alpha_d = 1 / (1 + 1 / (2 * pi * dt))
            self.velocity += alpha_d * ((sample - self.previous) / dt - self.velocity)
            # World coordinates are metres; use a larger beta for similar response.
            beta = np.array(self.beta, float)[:, None, None]
            cutoff = self.min_cutoff + beta * np.linalg.norm(self.velocity, axis=-1, keepdims=True)
            alpha = 1 / (1 + 1 / (2 * pi * cutoff * dt))
            self.value += alpha * (sample - self.value)
        self.previous, self.timestamp, self.label = sample, timestamp, label
        output = copy(result)
        for attr, values in zip(('hand_landmarks', 'hand_world_landmarks'), self.value):
            hand = [copy(p) for p in getattr(result, attr)[0]]
            for point, xyz in zip(hand, values):
                point.x, point.y, point.z = map(float, xyz)
            setattr(output, attr, [hand])
        return output
