"""Keep fist (grip) gestures from moving the arm.

Making a fist deforms the palm/knuckle landmarks that position, pitch and roll are
computed from. While the fist is closing or opening, hold the pose from just before
the gesture began; when closure settles, re-anchor so the arm doesn't jump but still
follows later movement (the hand can carry an object while gripping).
"""
from collections import deque

import numpy as np


class FistGuard:
    def __init__(self, settle_s=.35, lookback_s=.3, closure_change=.12, window_s=.15,
                 guarded=(True, False, True)):
        self.settle_s, self.lookback_s = settle_s, lookback_s
        # (position, pitch, roll): tilt is deliberate input, never held or re-anchored.
        self.guarded = guarded
        self.closure_change, self.window_s = closure_change, window_s
        self.closures = deque()
        self.history = deque()       # (t, corrected channels)
        self.frozen = False
        self.hold = None
        self.offset = [None, None, None]
        self.last_change = -1e9
        self.last_t = self.last_out = None

    @staticmethod
    def _arr(v):
        return None if v is None else np.asarray(v, float)

    def update(self, t, closure, channels):
        """channels = (displacement, pitch, roll), each possibly None. Returns the same."""
        if t == self.last_t:
            return self.last_out
        raw = [self._arr(v) for v in channels]
        if closure is not None:
            self.closures.append((t, closure))
        while self.closures and t - self.closures[0][0] > self.window_s:
            self.closures.popleft()
        changing = (closure is not None and len(self.closures) > 1 and
                    abs(closure - self.closures[0][1]) > self.closure_change)
        if changing:
            self.last_change = t
            if not self.frozen:
                self.frozen = True
                past = [c for ts, c in self.history if ts <= t - self.lookback_s]
                self.hold = list((past[-1] if past else (self.history[0][1] if self.history
                                                         else raw)))
        elif self.frozen and t - self.last_change >= self.settle_s:
            self.frozen = False
            self.offset = [None if r is None or h is None else r - h
                           for r, h in zip(raw, self.hold)]
        if self.frozen:
            out = [h if g else r for h, g, r in zip(self.hold, self.guarded, raw)]
        else:
            out = [None if r is None else (r if o is None or not g else r - o)
                   for r, o, g in zip(raw, self.offset, self.guarded)]
        self.history.append((t, out))
        while self.history and t - self.history[0][0] > 2.:
            self.history.popleft()
        self.last_t, self.last_out = t, tuple(out)
        return self.last_out


class TiltGate:
    """Hold the wrist tilt while the hand is a fist.

    In a fist the hand-landmark geometry is invalid (measured on real recordings: the
    wrist-to-knuckle vector flips from pointing up to -60..-70 deg and stays there), and the
    corruption begins about 0.3 s before the closure value rises. So tilt is frozen at its
    value from `lookback_s` before the fist was detected. A fist is a clear closure
    (> `enter`) or a rapid rise; a sustained half-curled hand is NOT one, since a deliberate
    tilt with relaxed fingers reads 0.1-0.25 closure for seconds. After a real fist (peak
    closure > `real_fist`) tilt resumes only once the hand is clearly open (< `leave`);
    after a weak trigger it resumes below `leave_weak`. No offset is carried over.
    """

    def __init__(self, enter=.30, rise=.10, rise_window_s=.15, rise_min=.15, leave=.07,
                 leave_weak=.15, real_fist=.5, leave_for_s=.15, lookback_s=.5):
        self.enter, self.rise, self.rise_window_s, self.rise_min = enter, rise, rise_window_s, rise_min
        self.leave, self.leave_weak, self.real_fist = leave, leave_weak, real_fist
        self.leave_for_s, self.lookback_s = leave_for_s, lookback_s
        self.history = deque()           # (t, raw tilt) while the hand is open
        self.closures = deque()          # (t, closure) for the rise detector
        self.closed = False
        self.hold = None
        self.peak = 0.
        self.below_since = None

    def _rising(self, t, closure):
        self.closures.append((t, closure))
        while self.closures and t - self.closures[0][0] > self.rise_window_s:
            self.closures.popleft()
        return closure > self.rise_min and closure - min(c for _, c in self.closures) > self.rise

    def update(self, t, closure, tilt):
        if closure is None:
            return tilt if not self.closed else self.hold
        rising = self._rising(t, closure)
        if not self.closed:
            if (closure > self.enter or rising) and self.history:
                past = [v for ts, v in self.history if ts <= t - self.lookback_s]
                self.hold = past[-1] if past else self.history[0][1]
                self.closed, self.below_since, self.peak = True, None, closure
            else:
                if tilt is not None:
                    self.history.append((t, float(tilt)))
                while self.history and t - self.history[0][0] > 2.:
                    self.history.popleft()
                return tilt
        self.peak = max(self.peak, closure)
        threshold = self.leave if self.peak > self.real_fist else self.leave_weak
        if closure < threshold:
            self.below_since = t if self.below_since is None else self.below_since
            if t - self.below_since >= self.leave_for_s:
                self.closed, self.history = False, deque()
                return tilt
        else:
            self.below_since = None
        return self.hold
