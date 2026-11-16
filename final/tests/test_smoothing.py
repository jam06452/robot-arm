import json
import numpy as np
from so101_adapter import SO101Adapter

DT = .01

def adapter():
    a = SO101Adapter(json.load(open('so101.example.json')))
    a.measured = np.zeros(5)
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
