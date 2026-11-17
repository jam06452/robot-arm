"""Read-only live joint readout to verify joint_mapping by moving the arm BY HAND.
Torque is not touched (leave the arm unpowered/limp). Usage:
  SO101_CONFIG=so101.local.json PYTHONPATH=. python3 tools/watch_joints.py
Move one joint at a time. Check the model agrees with reality:
  wrist_flex : tilt the gripper tip UP    -> 'gripper pitch' should INCREASE
  shoulder_lift: raise the arm            -> 'tip height' should INCREASE
  elbow_flex : straighten the forearm out -> 'tip forward' should INCREASE
If one goes the wrong way, flip that joint's "sign" in joint_mapping (or tell me)."""
import time
import numpy as np
import mujoco
from so101_adapter import create_robot, JOINTS
from so101_kinematics import gripper_pitch

a = create_robot()
bus = a._make_follower().bus
bus.connect(handshake=False)
last = None
try:
    print('Moving the arm by hand. Ctrl-C to stop.\n')
    while True:
        readings = bus.sync_read('Present_Position')
        angles = np.array([readings[n] for n in JOINTS]) * a.sign + a.offset
        a.data.qpos[a.qids] = np.deg2rad(angles)
        mujoco.mj_forward(a.model, a.data)
        tip = a.data.site_xpos[a.site] * 100
        pitch = np.degrees(gripper_pitch(a.data, a.site))
        now = np.array([*[readings[n] for n in JOINTS], *tip, pitch])
        arrows = ''
        if last is not None:
            for name, d in zip(('wrist_flex pitch', 'tip height', 'tip forward'),
                               (now[-1] - last[-1], now[-2] - last[-2], now[-3] - last[-3])):
                if abs(d) > .8:
                    arrows += f'  {name} {"UP/INCREASING" if d > 0 else "DOWN/DECREASING"}'
        print(f'lift {readings["shoulder_lift"]:7.1f}  elbow {readings["elbow_flex"]:7.1f}  '
              f'wflex {readings["wrist_flex"]:7.1f} | tip fwd {tip[0]:5.1f} h {tip[2]:5.1f} cm  '
              f'gripper pitch {pitch:6.1f} deg{arrows}', flush=True)
        last = now
        time.sleep(.3)
except KeyboardInterrupt:
    pass
finally:
    bus.disconnect(disable_torque=False)
