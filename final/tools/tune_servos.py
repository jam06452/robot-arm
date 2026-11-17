"""Step-response test for SO-101 servos: sag, rise time, overshoot vs P gain.

Moves one joint at a time by a small step from its current pose. Goals are synced
to the present position BEFORE torque is enabled, so nothing lurches on start.
Usage: SO101_CONFIG=so101.local.json PYTHONPATH=. python3 tools/tune_servos.py
"""
import sys, time
import numpy as np
from so101_adapter import create_robot, JOINTS

STEP_DEG = float(sys.argv[1]) if len(sys.argv) > 1 else 8.0
P_VALUES = ((32, 0), (48, 0), (64, 0), (32, 8), (48, 8), (48, 24))
TEST = ('shoulder_lift', 'elbow_flex', 'wrist_flex')
TICK = 360 / 4095

adapter = create_robot()
bus = adapter._make_follower().bus
bus.connect(handshake=False)
rng = {n: (adapter.feedback_limits[i]) for i, n in enumerate(JOINTS)}


def pos():
    return bus.sync_read('Present_Position')  # degrees (normalised) per calibration


def guard():
    t = bus.sync_read('Present_Temperature', normalize=False)
    if max(t.values()) > 55:
        raise RuntimeError(f'Overheating {t}')
    for n, v in pos().items():
        if n in rng and not rng[n][0] - 1 <= v <= rng[n][1] + 1:
            raise RuntimeError(f'{n} out of range {v}')


try:
    bus.disable_torque()
    raw = bus.sync_read('Present_Position', normalize=False)
    bus.sync_write('Goal_Position', raw, normalize=False)      # goal := present
    for m in bus.motors:
        bus.write('Operating_Mode', m, 0)
        bus.write('I_Coefficient', m, 0); bus.write('D_Coefficient', m, 32)
    print('Voltage (0.1V):', bus.sync_read('Present_Voltage', normalize=False))
    start = pos()
    bus.enable_torque()
    time.sleep(.5)
    now = pos()
    print('hold drift after torque-on (deg):',
          {n: round(now[n] - start[n], 2) for n in TEST})
    results = []
    for name in TEST:
        lo, hi = rng[name]
        base = now[name]
        step = STEP_DEG if base + STEP_DEG < hi - 3 else -STEP_DEG
        for p, ki in P_VALUES:
            guard()
            bus.write('P_Coefficient', name, p); bus.write('I_Coefficient', name, ki)
            # settle at base
            bus.write('Goal_Position', name, base); time.sleep(.6)
            settled = bus.read('Present_Position', name)
            t0 = time.perf_counter(); trace = []
            bus.write('Goal_Position', name, base + step)
            while time.perf_counter() - t0 < 1.2:
                trace.append((time.perf_counter() - t0, bus.read('Present_Position', name),
                              bus.read('Present_Load', name, normalize=False)))
            t, x, load = map(np.array, zip(*trace))
            move = x - settled
            final = move[-8:].mean()
            rise = next((tt for tt, mv in zip(t, move) if abs(mv) >= .9 * abs(step)), None)
            over = (np.max(np.abs(move)) - abs(step))
            creep = move[-8:].mean() - move[-60:-50].mean()
            line = dict(joint=name, P=p, I=ki, creep=round(float(creep), 2), step=step, steady_err=round(step - final, 2),
                        t90=None if rise is None else round(rise, 2),
                        overshoot=round(over, 2), peak_load=int(np.max(load)))
            print(line, flush=True); results.append(line)
            bus.write('Goal_Position', name, base); time.sleep(.6)
        bus.write('P_Coefficient', name, 16); bus.write('I_Coefficient', name, 0)
finally:
    try:
        bus.sync_write('Goal_Position', bus.sync_read('Present_Position', normalize=False), normalize=False)
        for m in bus.motors: bus.write('P_Coefficient', m, 16); bus.write('I_Coefficient', m, 0)
    finally:
        bus.disconnect(disable_torque=True)
