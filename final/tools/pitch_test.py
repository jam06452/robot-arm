"""Sweep commanded gripper pitch at a fixed position and compare with what the arm does.
Usage: SO101_CONFIG=so101.local.json PYTHONPATH=. python3 tools/pitch_test.py"""
import time
import numpy as np
from so101_adapter import create_robot, JOINTS
from so101_kinematics import gripper_pitch, solve_position_ik
from robot_adapter import RobotCommand

a = create_robot()
try:
    a.connect()
    x, y, z, p0, r = a.home()
    print(f'home pitch {np.degrees(p0):.1f} deg')
    rows = []
    for target in np.r_[np.linspace(0, .4, 20), np.linspace(.4, -.4, 40), np.linspace(-.4, 0, 20)]:
        for _ in range(14):                         # ~0.15 s per step at 100 Hz
            a.send(RobotCommand((x, y, z), p0 + target, r, a.gripper_position(), time.monotonic()))
            time.sleep(.01)
        a._read()
        model_angles, _ = solve_position_ik(a.model, a.data, a.site, a.joints[:4],
                                            np.array([x, y, z]), p0 + target, 0.0,
                                            position_priority=True, scratch=a.scratch)
        rows.append((target, np.degrees(model_angles[3]), a.measured[3],
                     np.degrees(gripper_pitch(a.data, a.site) - p0),
                     (a.data.site_xpos[a.site] - [x, y, z]) @ [1, 0, 0] * 100))
    rows = np.array(rows)
    print(' cmd_pitch  ik_wrist  meas_wrist  meas_pitch  x_drift_cm')
    for r_ in rows[::6]:
        print(f'{np.degrees(r_[0]):8.1f}  {r_[1]:8.1f}  {r_[2]:9.1f}  {r_[3]:9.1f}  {r_[4]:8.1f}')
    c = np.corrcoef(np.degrees(rows[:, 0]), rows[:, 3])[0, 1]
    gain = np.polyfit(np.degrees(rows[:, 0]), rows[:, 3], 1)[0]
    print(f'\nmeasured pitch vs command: correlation {c:+.2f}, gain {gain:.2f} (1.0 = perfect)')
    a.return_to_saved_home()
finally:
    a.close()
