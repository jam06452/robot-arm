import json
import numpy as np
import pytest
from session_log import SessionLog, NullLog, load
from session_replay import summarize, response, reprocess, simulate_arm
from test_stiction import config


def test_log_roundtrip_with_numpy_and_threads(tmp_path):
    log = SessionLog(tmp_path, 's.jsonl')
    log.write('cmd', pos=np.array([1., 2., 3.]), pitch=np.float64(.5), x=np.array(.25))
    log.write('end'); log.close(); log.write('late')       # writing after close is ignored
    rows = load(log.path)
    assert [r['k'] for r in rows] == ['start', 'cmd', 'end']
    assert rows[1]['pos'] == [1., 2., 3.] and rows[1]['x'] == .25
    NullLog().write('anything')


def synthetic(wrist_gain, lag=.2, noise=0., seconds=20., hz=30):
    rng = np.random.default_rng(0)
    rows = [{'k': 'start', 't': 0.}]
    for i in range(int(seconds * hz)):
        t = i / hz
        tilt = .6 * np.sin(2 * np.pi * t / 5)
        rows.append({'k': 'cmd', 't': t, 'ts': t, 'rel_pitch': tilt, 'pitch': tilt, 'roll': 0.,
                     'pos': [.3, 0., .3], 'grip': .5})
        if i % 2 == 0:
            wrist = wrist_gain * 0.6 * np.degrees(np.sin(2 * np.pi * (t - lag) / 5)) + noise * rng.normal()
            rows.append({'k': 'robot', 't': t, 'measured': [0, -40, 28, wrist, 0], 'grip': 50.,
                         'volts_min': 5.2, 'pitch_ref': .2, 'wrist_sign': 1.})
    return rows


def test_wrist_following_tilt_is_detected_with_its_lag():
    r = response(synthetic(-1.0, lag=.3))               # model: pitch up = wrist angle down
    assert abs(r['correlation']) > .95 and abs(r['lag_s'] - .3) < .06

def test_dead_wrist_is_reported():
    assert 'NOT responding' in summarize(synthetic(0.0, noise=0.05))

def test_opposite_direction_is_reported():
    # wrist angle rising with tilt = opposite of the model's convention (pitch up = wrist down)
    assert 'OPPOSITE' in summarize(synthetic(1.0))
    assert 'wrist follows tilt' in summarize(synthetic(-1.0))


def hand_row(t, dx, dy, closure_curl=0.):
    lm = [[.5, .5] for _ in range(21)]
    for i in (5, 9, 13, 17):
        lm[i] = [.5 + dx, .5 + dy]
    wl = [[0., 0., 0.] for _ in range(21)]
    for i in (5, 9, 13, 17):
        wl[i] = [0., -.08, 0.]
    for i, (a, b) in enumerate(((5, 6), (9, 10), (13, 14), (17, 18))):
        wl[b] = [0., -.12, 0.]
    return {'k': 'hand', 't': t, 'row': [[0, 0, 0], t, 0.1, None, None],
            'raw': {'size': [1000, 800], 'lm': lm, 'wl': wl}}


def test_reprocess_runs_current_tilt_code_on_raw_landmarks():
    recs = [hand_row(i / 30, 0., -.2) for i in range(5)] + [hand_row((5 + i) / 30, .2, 0.) for i in range(60)]
    rows = reprocess(recs)
    assert len(rows) == 65 and rows[0]['pitch'] == pytest.approx(0, abs=1e-6)
    assert rows[-1]['pitch'] < -1.3           # fingers up -> sideways: large drop, clamped


def test_simulated_arm_applies_wrist_only_tilt():
    cfg = config(); cfg['tilt_wrist_only'] = True
    start = [0., -40.1, 28.6, 0., 0.]
    recs = [{'k': 'robot', 't': 0., 'measured': start, 'grip': 50., 'volts_min': 5., 'pitch_ref': None}]
    # position/pitch of the start pose from the adapter's own forward kinematics
    import so101_adapter, mujoco
    from so101_kinematics import gripper_pitch
    a = so101_adapter.SO101Adapter(cfg)
    a.data.qpos[a.qids] = np.deg2rad(start); mujoco.mj_forward(a.model, a.data)
    pos = a.data.site_xpos[a.site].tolist(); p0 = gripper_pitch(a.data, a.site)
    recs[0]['pitch_ref'] = p0
    for i in range(30):
        recs.append({'k': 'cmd', 't': .1 + i * .03, 'ts': .1 + i * .03, 'pos': pos,
                     'pitch': p0 + .4, 'roll': 0., 'grip': .5})
    _, targets = simulate_arm(recs, cfg)
    assert abs(targets[-1][3] - start[3]) > 10           # the wrist took the tilt
    assert np.allclose(targets[-1][:3], start[:3], atol=1.0)   # the arm did not
