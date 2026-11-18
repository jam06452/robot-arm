import json
import numpy as np
from so101_adapter import SO101Adapter

DT = .01

def adapter():
    a = SO101Adapter(json.load(open('so101.example.json')))
    a.measured = np.zeros(5)
    a.max_speed = np.array([45., 25., 25., 45., 60.])         # explicit: these tests check the limiter
    a.max_accel = np.array([150., 80., 80., 150., 200.])
    return a

def run(a, targets):
    pos_prev, vel_prev = a.measured.copy(), np.zeros(5)
    worst_speed = np.zeros(5); worst_accel = np.zeros(5)
    for i, target in enumerate(targets):
        pos = a._smooth(target, DT, i == 0)
        vel = (pos - pos_prev) / DT
        moving = np.abs(target - pos) > .1   # ignore the landing tick
        worst_speed = np.maximum(worst_speed, np.abs(vel))
        worst_accel = np.maximum(worst_accel, np.where(moving, np.abs(vel - vel_prev) / DT, 0))
        pos_prev, vel_prev = pos, vel
    return pos, worst_speed, worst_accel

def test_step_input_respects_speed_and_accel_limits():
    a = adapter()
    pos, speed, accel = run(a, [np.array([40., 60, 60, 60, 90])] * 3000)
    assert np.all(speed <= a.max_speed + 1e-6)
    assert np.all(accel <= a.max_accel * 1.01 + 20)
    assert np.allclose(pos, [40, 60, 60, 60, 90], atol=.1)

def test_noisy_input_cannot_exceed_limits():
    a = adapter(); rng = np.random.default_rng(0)
    targets = [rng.normal(0, 15, 5) for _ in range(3000)]   # violent, random targets
    _, speed, accel = run(a, targets)
    assert np.all(speed <= a.max_speed + 1e-6)
    assert np.all(accel <= a.max_accel * 1.01 + 20)

def test_reversal_decelerates_before_reversing():
    a = adapter()
    run(a, [np.full(5, 30.)] * 100)
    _, speed, accel = run(a, [np.full(5, -30.)] * 400)
    assert np.all(accel <= a.max_accel * 1.01 + 20)

def test_motion_limits_can_be_disabled():
    a = adapter(); a.motion_limits = False
    assert np.allclose(a._smooth(np.array([40., 60, 60, 60, 90]), DT, True), [40, 60, 60, 60, 90])

def test_homing_uses_trajectory_even_when_motion_limits_off():
    a = adapter(); a.motion_limits = False
    pos = a._smooth(np.array([40., 60, 60, 60, 90]), DT, True, force=True)
    assert np.all(np.abs(pos) <= a.max_accel * DT * DT + 1e-9)   # first tick: tiny step


def test_unlimited_joints_pass_through_and_do_not_chatter():
    a = adapter()
    a.max_accel = np.array([600., 600., 600., 4000., 4000.])         # wrist joints unlimited
    t = np.array([10., 20., 20., 7., -3.])
    for i in range(400):
        pos = a._smooth(t, DT, i == 0)
    assert np.allclose(pos[3:], t[3:], atol=1e-9)                     # exact, no chatter
    assert np.all(np.abs(pos[:3] - t[:3]) < .1)                       # limited joints still converge
