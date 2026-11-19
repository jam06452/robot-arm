import pytest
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


def run_direct(position_shift, rel_pitch, tilt_in_ik=0.):
    so101_adapter.sleep = lambda s: None
    t = [0.]
    def clock():
        t[0] += .002
        return t[0]
    c = config(); c['tilt_mode'] = 'direct'; c['tilt_in_ik'] = tilt_in_ik
    a = SO101Adapter(c, transport=StictionServo(band=0.), clock=clock)
    a.connect()
    x, y, z, p0, r = a.home()
    for _ in range(300):
        t[0] += .01
        a.send(RobotCommand((x + position_shift[0], y + position_shift[1], z + position_shift[2]),
                            p0 + rel_pitch, r, .5, t[0]))
    a._read()
    return a

def test_direct_mode_arm_position_never_moves_the_wrist():
    base = run_direct((0, 0, 0), 0.)
    moved = run_direct((.06, 0, .05), 0.)                  # reach out and up, no tilt
    assert abs(moved.measured[3] - base.measured[3]) < .5   # wrist untouched by position
    assert np.linalg.norm(moved.measured[:3] - base.measured[:3]) > 5   # the arm did move
    assert np.linalg.norm(moved.data.site_xpos[moved.site] - (base.data.site_xpos[base.site] + [.06, 0, .05])) < .005

def test_direct_mode_tilt_moves_only_the_wrist_and_scales_with_the_tilt():
    base = run_direct((0, 0, 0), 0.)
    up = run_direct((0, 0, 0), .3)
    down = run_direct((0, 0, 0), -.3)
    for i in (0, 1, 2):
        assert abs(up.measured[i] - base.measured[i]) < .5     # arm did not reach to compensate
        assert abs(down.measured[i] - base.measured[i]) < .5
    d_up, d_down = up.measured[3] - base.measured[3], down.measured[3] - base.measured[3]
    assert d_up * d_down < 0 and abs(d_up) > 10             # opposite directions
    assert abs(abs(d_up) - np.degrees(.3)) < 3              # ~1 deg of wrist per deg of tilt


class LagServo(StictionServo):
    """Each cycle the joint covers 35% of the way to the goal, as a servo with finite speed does."""
    def send_action(self, a):
        for n in JOINTS:
            self.q[n] += .35 * (a[n + '.pos'] - self.q[n])
        return a

def wrist_after(lead, cycles=6, tilt=.9):
    so101_adapter.sleep = lambda s: None
    t = [0.]
    def clock():
        t[0] += .002
        return t[0]
    c = config(); c['tilt_mode'] = 'direct'; c['tracking_lead_deg'] = lead
    c['motion_limits'] = False                   # as in so101.local.json; isolate the lead cap
    a = SO101Adapter(c, transport=LagServo(band=0.), clock=clock)
    a.connect()
    x, y, z, p0, r = a.home()
    start = a.measured[3]
    for _ in range(cycles):
        t[0] += .01
        a.send(RobotCommand((x, y, z), p0 + tilt, r, .5, t[0]))
    a._read()
    return abs(a.measured[3] - start)

def test_wrist_lead_sets_tracking_speed_without_loosening_the_arm():
    slow = wrist_after(5.)
    fast = wrist_after({'shoulder_pan': 5, 'shoulder_lift': 5, 'elbow_flex': 5,
                        'wrist_flex': 30, 'wrist_roll': 30})
    assert fast > 2.5 * slow            # a 30 deg lead moves the wrist several times faster
    with pytest.raises(ValueError):
        wrist_after({'shoulder_lift': 30})    # structural joints cannot be given a big lead


def test_gripper_minimum_closure_is_respected():
    so101_adapter.sleep = lambda s: None
    t = [0.]
    def clock():
        t[0] += .002
        return t[0]
    c = config(); c['gripper_min_pct'] = 15
    class GripperServo(StictionServo):
        grip = 50.
        def get_observation(self):
            return {**super().get_observation(), 'gripper.pos': self.grip}
    robot = GripperServo(band=0.)
    sent = []
    orig = robot.send_action
    def spy(a):
        if 'gripper.pos' in a:
            sent.append(a['gripper.pos']); robot.grip = a['gripper.pos']
        return orig(a)
    robot.send_action = spy
    a = SO101Adapter(c, transport=robot, clock=clock); a.connect()
    x, y, z, p0, r = a.home()
    for _ in range(60):
        t[0] += .01
        a.send(RobotCommand((x, y, z), p0, r, 0.0, t[0]))      # fist: fully closed requested
    assert min(sent) >= 15 - 1e-9 and sent[-1] < 17


def tip_after(rel_pitch, tilt_in_ik):
    a = run_direct((0, 0, 0), rel_pitch, tilt_in_ik)
    return a, a.data.site_xpos[a.site].copy()

def test_tilt_in_ik_keeps_the_tip_on_target_while_tilting():
    base, tip0 = tip_after(0., 1.)
    _, swing = tip_after(.5, 0.)             # tilt after the arm solve: the tip swings about the wrist
    held, tip_held = tip_after(.5, 1.)       # tilt included in the solve: the arm compensates
    assert np.linalg.norm(swing - tip0) > .03               # about 5 cm of swing without it
    assert np.linalg.norm(tip_held - tip0) < .01            # held to within 1 cm with it
    assert abs(held.measured[3] - base.measured[3]) > 15    # the wrist still did the tilting
    assert np.abs(held.measured[:3] - base.measured[:3]).max() < 25     # the arm only compensated

def test_tilt_in_ik_blends_between_swing_and_hold():
    _, tip0 = tip_after(0., 1.)
    errs = [np.linalg.norm(tip_after(.5, k)[1] - tip0) for k in (0., .5, 1.)]
    assert errs[0] > errs[1] > errs[2]
