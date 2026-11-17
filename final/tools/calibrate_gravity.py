"""Measure gravity sag per joint to set gravity_ff_deg_per_nm.

At several arm poses, each of shoulder_lift / elbow_flex / wrist_flex is approached to the same
hold goal from above and from below using plain goals (no feedforward, no integrator). The
mean steady error of the two approaches cancels stiction and leaves the sag, which is fitted
against the model's gravity torque. Uses the servo gains in the config, so recalibrate if
they change. Moves the arm a few degrees around the tracking-start pose: keep clear.
Usage: SO101_CONFIG=so101.local.json PYTHONPATH=. python3 tools/calibrate_gravity.py
"""
import time
import numpy as np
from so101_adapter import create_robot, JOINTS

POSES = [(-40.1, 28.6, 0.), (-55., 12., 0.), (-25., 45., 0.), (-40.1, 28.6, 30.), (-40.1, 28.6, -30.)]
TEST = (1, 2, 3)      # shoulder_lift, elbow_flex, wrist_flex indices in JOINTS
APPROACH = 8.         # degrees of approach offset
LIMIT = 2.            # max goal distance from the measured angle per cycle

a = create_robot()
a.motion_limits = True        # gentle approach moves


volts_min = [9.9]


def drive(goal, seconds, record_last=0.):
    """Step toward goal with plain goals; return mean (goal - measured) over the last record_last s."""
    samples, end = [], time.monotonic() + seconds
    while time.monotonic() < end:
        a._read()
        v = min(a.robot.bus.sync_read('Present_Voltage', normalize=False).values()) / 10
        volts_min[0] = min(volts_min[0], v)
        if v < 4.3:
            raise RuntimeError(f'Supply fell to {v:.1f} V during the move; stopping.')
        target = a.measured + np.clip(goal - a.measured, -LIMIT, LIMIT)
        a.robot.send_action({n + '.pos': float(v) for n, v in zip(JOINTS, target)})
        if time.monotonic() > end - record_last:
            samples.append(goal - a.measured)
        time.sleep(.01)
    return np.mean(samples, axis=0) if samples else None


rows = {j: [] for j in TEST}
try:
    a.connect()
    a.robot.config.max_relative_target = LIMIT
    for pose in POSES:
        base_model = np.array([0., *pose, 0.])
        base = (base_model - a.offset) / a.sign
        a._validate_positions(base)
        for j in TEST:
            errs = {}
            for direction in (+1, -1):
                start = base.copy(); start[j] += direction * APPROACH
                a._validate_positions(start)
                drive(start, 1.2)
                err = drive(base, 1.6, record_last=.6)
                a._read()
                tau = a.data.qfrc_bias[a.dofs[j]]
                errs[direction] = a.sign[j] * err[j]        # model-axis degrees
            sag = (errs[+1] + errs[-1]) / 2                  # stiction cancels
            stick = (errs[-1] - errs[+1]) / 2
            rows[j].append((tau, sag, stick))
            print(f'{JOINTS[j]:14} pose {pose}  tau={tau:+.3f} Nm  sag={sag:+.2f} deg  '
                  f'stiction={stick:.2f} deg  min V so far {volts_min[0]:.1f}', flush=True)
    drive((np.array([0., *POSES[0], 0.]) - a.offset) / a.sign, 1.5)
    a.return_to_saved_home()
finally:
    a.close()

print('\nFit  sag_deg = k * tau_Nm  (through origin):')
result = {}
for j in TEST:
    tau, sag, _ = map(np.array, zip(*rows[j]))
    k = float((tau * sag).sum() / (tau * tau).sum())
    resid = sag - k * tau
    r2 = 1 - (resid ** 2).sum() / max(((sag - sag.mean()) ** 2).sum(), 1e-12)
    note = '' if k > 0 else '  <-- NOT positive: sign/convention problem, do not use'
    print(f'  {JOINTS[j]:14} k={k:6.2f} deg/Nm  R2={r2:.2f}  tau range [{tau.min():+.2f}, {tau.max():+.2f}] Nm{note}')
    result[JOINTS[j]] = round(max(k, 0.), 2)
print('\nAdd to your config:\n"gravity_ff_deg_per_nm":', result)
