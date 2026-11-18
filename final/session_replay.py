"""Offline replay and analysis of recorded sessions (see session_log.py)."""
from types import SimpleNamespace as P

import numpy as np

from fist_guard import FistGuard
from session_log import load


def _hand(raw):
    w, h = raw['size']
    return [P(x=x, y=y) for x, y in raw['lm']], [P(x=x, y=y, z=z) for x, y, z in raw['wl']], w, h


def reprocess(records, tilt=None, roll=None, guard=None):
    """Run recorded raw landmarks through the CURRENT tracking code.

    Returns rows: dict(ts, displacement, closure, pitch, roll) after the fist guard, in the
    order the teleop loop would see them. Pass different tilt/roll/guard objects to try
    new algorithms on old data.
    """
    import teleop_3d as t          # heavy import (opencv/mediapipe), so only on demand
    tilt = tilt or t.ImageTilt()
    roll = roll or t.PalmRoll()
    guard = guard or FistGuard()
    rows = []
    for r in records:
        if r['k'] != 'hand' or not r.get('raw'):
            continue
        displacement, ts = r['row'][0], r['row'][1]
        hand, world, w, h = _hand(r['raw'])
        closure = t.fist_closed_fraction(world)
        pitch = tilt.update(hand, w, h, ts) if hasattr(tilt, 'update') else None
        hand_roll = roll.update(world, ts)
        displacement, pitch, hand_roll = guard.update(ts, closure, (displacement, pitch, hand_roll))
        rows.append(dict(ts=ts, displacement=displacement, closure=closure,
                         pitch=None if pitch is None else float(pitch),
                         roll=None if hand_roll is None else float(hand_roll)))
    return rows


def _series(records, kind, field, index=None):
    ts, values = [], []
    for r in records:
        if r['k'] != kind or r.get(field) is None:
            continue
        v = r[field]
        v = v[index] if index is not None else v
        if v is None:
            continue
        ts.append(r['t']); values.append(float(v))
    return np.array(ts), np.array(values)


def response(records, wrist_index=3, rate=20., max_lag=1.0):
    """How the measured wrist followed the commanded tilt. Returns dict or None."""
    t_in, tilt = _series(records, 'cmd', 'rel_pitch')
    t_out, wrist = _series(records, 'robot', 'measured', wrist_index)
    if len(t_in) < 10 or len(t_out) < 10:
        return None
    lo, hi = max(t_in[0], t_out[0]), min(t_in[-1], t_out[-1])
    if hi - lo < 1.:
        return None
    grid = np.arange(lo, hi, 1 / rate)
    x = np.degrees(np.interp(grid, t_in, tilt)); y = np.interp(grid, t_out, wrist)
    x -= x.mean(); y -= y.mean()
    best = (0., 0., 0.)
    for lag in np.arange(0, max_lag + 1e-9, 1 / rate):
        k = int(round(lag * rate))
        a, b = (x[:len(x) - k], y[k:]) if k else (x, y)
        if a.std() < 1e-6 or b.std() < 1e-6:
            continue
        c = float(np.corrcoef(a, b)[0, 1])
        if abs(c) > abs(best[1]):
            best = (lag, c, float(np.polyfit(a, b, 1)[0]))
    return dict(lag_s=best[0], correlation=best[1], gain_deg_per_deg=best[2],
                tilt_std_deg=float(x.std()), wrist_std_deg=float(y.std()),
                tilt_range_deg=float(np.ptp(x)), wrist_range_deg=float(np.ptp(y)))


def summarize(records):
    """Plain-text diagnosis of a recording."""
    lines = []
    hands = [r for r in records if r['k'] == 'hand']
    seen = [r for r in hands if r['row'][0] is not None or r.get('raw')]
    span = (records[-1]['t'] - records[0]['t']) if len(records) > 1 else 0.
    lines.append(f'{len(records)} records over {span:.1f} s; {len(hands)} camera frames '
                 f'({len(seen) / max(len(hands), 1):.0%} with a hand)')
    for r in records:
        if r['k'] == 'error':
            lines.append(f'ENDED WITH ERROR: {r["msg"]}')
    _, tilt = _series(records, 'hand', 'row', 3)
    if len(tilt):
        lines.append(f'tilt input from the camera: {np.degrees(tilt.min()):+.0f} to '
                     f'{np.degrees(tilt.max()):+.0f} deg (std {np.degrees(tilt.std()):.1f})')
    cmd = [r for r in records if r['k'] == 'cmd']
    if cmd:
        frozen = np.mean([bool(r.get('guard_frozen')) for r in cmd])
        lines.append(f'fist guard held the pose for {frozen:.0%} of commands')
    _, wrist = _series(records, 'robot', 'measured', 3)
    if len(wrist):
        lines.append(f'wrist_flex read: {wrist.min():.0f} to {wrist.max():.0f} deg')
    volts = [r.get('volts_min') for r in records if r['k'] == 'robot' and r.get('volts_min')]
    if volts:
        lines.append(f'lowest supply voltage: {min(volts):.1f} V')
    resp = response(records)
    if resp is None:
        lines.append('not enough overlapping command/robot data to measure the wrist response')
    else:
        # Pitching up should lower the wrist angle in model terms (slope ~ -1); the sensor
        # reading flips with joint_mapping's wrist sign.
        signs = [r['wrist_sign'] for r in records if r['k'] == 'robot' and r.get('wrist_sign')]
        aligned = resp['correlation'] * -(signs[0] if signs else 1.)
        verdict = ('wrist is NOT responding to tilt' if resp['wrist_std_deg'] < 1.
                   else 'wrist follows tilt' if aligned > .5
                   else 'wrist moves but does not follow tilt' if aligned > -.5
                   else 'wrist moves OPPOSITE to tilt (try pitch_direction -1 or check the wrist sign)')
        lines.append(f'wrist vs tilt: correlation {resp["correlation"]:+.2f} at {resp["lag_s"]:.2f} s '
                     f'lag, gain {resp["gain_deg_per_deg"]:+.2f} deg/deg; tilt range '
                     f'{resp["tilt_range_deg"]:.0f} deg, wrist range {resp["wrist_range_deg"]:.0f} deg '
                     f'-> {verdict}')
    return '\n'.join(lines)


def simulate_arm(records, config, wrist_index=3):
    """Feed the recorded commands to a simulated arm with the current adapter code.

    Starts from the first recorded joint reading. Returns arrays (t, predicted_target_deg)
    so the wrist IK/tilt logic can be compared with what the real arm was told.
    """
    import so101_adapter
    from robot_adapter import RobotCommand
    so101_adapter.sleep = lambda s: None
    cfg = {k: v for k, v in config.items()
           if k not in ('home_joint_deg', 'tracking_start_model_deg')}
    first = next((r for r in records if r['k'] == 'robot'), None)
    if first is None:
        raise ValueError('recording has no robot telemetry')
    joints = list(so101_adapter.JOINTS)

    class Ideal:
        is_connected = is_calibrated = True
        def __init__(self): self.q = dict(zip(joints, first['measured'][:5]))
        def connect(self, calibrate=False): pass
        def get_observation(self): return {**{n + '.pos': v for n, v in self.q.items()},
                                           'gripper.pos': float(first.get('grip') or 50.)}
        def send_action(self, a):
            for n in joints: self.q[n] = a[n + '.pos']
            return a
        def disconnect(self): self.is_connected = False

    clock_now = [0.]
    adapter = so101_adapter.SO101Adapter(cfg, transport=Ideal(), clock=lambda: clock_now[0])
    adapter.connect()
    home_pitch = adapter.home()[3]            # captures the neutral wrist angle, like teleop does
    adapter.pitch_ref = first.get('pitch_ref') or home_pitch
    ts, out = [], []
    for r in records:
        if r['k'] != 'cmd':
            continue
        clock_now[0] = r['ts'] + .01
        adapter.send(RobotCommand(tuple(r['pos']), float(r['pitch']), float(r['roll']),
                                  float(r['grip']), r['ts']))
        ts.append(r['t']); out.append(np.array(adapter.last_target))
    return np.array(ts), np.array(out)
