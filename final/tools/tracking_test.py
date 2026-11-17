"""Closed-loop tracking test through SO101Adapter.send(): circle in the x-z plane.
Usage: SO101_CONFIG=so101.local.json PYTHONPATH=. python3 tools/tracking_test.py [lead_deg ...]"""
import sys, time
import numpy as np
from so101_adapter import create_robot
from robot_adapter import RobotCommand

leads = [float(v) for v in sys.argv[1:]] or [5.0]
RADIUS, PERIOD_S, CYCLES = .03, (2.0, 1.0), 3
a = create_robot()
a.tracking_lead = leads[0]
try:
    a.connect()
    x, y, z, pitch, roll = a.home()
    center = np.array([x, y, z])
    for lead in leads:
        a.tracking_lead = lead
        a._set_tracking_limits(True)
        for period in PERIOD_S:
            t0 = time.monotonic(); errs = []; lag = []
            while time.monotonic() - t0 < CYCLES * period:
                t = time.monotonic() - t0
                w = 2 * np.pi / period
                goal = center + RADIUS * np.array([np.sin(w * t), 0, np.cos(w * t) - 1])
                now = time.monotonic()
                a.send(RobotCommand(tuple(goal), pitch, roll, a.gripper_position(), now))
                real = a.data.site_xpos[a.site].copy()          # FK of encoders from last _read
                errs.append(np.linalg.norm(real - goal) * 100)
                time.sleep(.01)
            e = np.array(errs)
            rate = len(e) / (CYCLES * period)
            print(f'lead={lead:4.1f} deg  period={period:.1f}s  rms_err={np.sqrt((e**2).mean()):.2f} cm  '
                  f'max={e.max():.2f} cm  loop={rate:.0f} Hz', flush=True)
finally:
    a.close()
