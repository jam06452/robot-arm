import numpy as np, so101_adapter
from so101_adapter import SO101Adapter, JOINTS
from so101_kinematics import gripper_pitch
from robot_adapter import RobotCommand
from test_stiction import StictionServo, config

def run(wrist_only, rel_pitch):
    so101_adapter.sleep = lambda s: None
    t = [0.]
    def clock():
        t[0] += .002
        return t[0]
    c = config(); c['tilt_wrist_only'] = wrist_only
    a = SO101Adapter(c, transport=StictionServo(band=0.), clock=clock)
    a.connect()
    x, y, z, p0, r = a.home()
    for _ in range(200):
        t[0] += .01
        a.send(RobotCommand((x, y, z), p0 + rel_pitch, r, .5, t[0]))
    a._read()
    return a, p0

def test_wrist_only_leaves_pan_lift_elbow_alone():
    base, _ = run(True, 0.)
    tilted, p0 = run(True, .4)
    for i in (0, 1, 2):
        assert abs(tilted.measured[i] - base.measured[i]) < .5     # arm did not move to compensate
    assert abs(tilted.measured[3] - base.measured[3]) > 15          # wrist did the tilting
    assert abs((gripper_pitch(tilted.data, tilted.site) - p0) - .4) < .05   # by the requested angle

def test_old_behaviour_still_available():
    base, _ = run(False, 0.)
    tilted, _ = run(False, .4)
    assert abs(tilted.measured[1] - base.measured[1]) > 3          # arm compensates to hold the tip
