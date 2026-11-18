"""End-to-end: scripted hand -> real teleop loop -> simulated arm, in real time (about 4 s)."""
import time
import numpy as np
import so101_adapter, teleop_3d
from so101_adapter import SO101Adapter
from robot_adapter import RobotCommand
from test_stiction import StictionServo, config


class Recording(SO101Adapter):
    def __init__(self, *a, **k):
        super().__init__(*a, **k); self.commands = []
    def send(self, command):
        self.commands.append(command); super().send(command)


def scripted_hand(fps=30):
    """Open hand 1 s; fist forms 1 s (landmarks go bad as the closure starts rising, as in real
    recordings); open with a real +0.3 rad tilt."""
    time.sleep(.3)                                # let the robot connect first
    n = int(3.3 * fps)
    for i in range(n):
        t = i / fps
        if t < 1.0:                               # phase A: open, still
            closure, tilt, shift = .04, 0., 0.
        elif t < 2.0:                             # phase B: fist
            closure = .04 + .86 * np.clip((t - 1.15) / .3, 0, 1) if t < 1.75 else \
                .9 * (1 - np.clip((t - 1.75) / .25, 0, 1)) + .04
            bad = t >= 1.15                       # corruption starts with the closure rise
            tilt, shift = (-1.4, 3.0) if bad else (0., 0.)   # tilt at the clamp, hand "moved" 3 cm
        else:                                     # phase C: open again, deliberate tilt up
            closure, tilt, shift = .04, .3, 0.
        yield [[shift, 0., 0.], time.monotonic(), float(closure), float(tilt), 0.]
        time.sleep(1 / fps)


def test_fist_does_not_move_the_arm_but_tilt_afterwards_does():
    so101_adapter.sleep = time.sleep
    c = config(); c['tilt_mode'] = 'direct'; c['motion_limits'] = False
    robot = Recording(c, transport=StictionServo(band=0.))
    teleop_3d.main(robot=robot, record=False, rows=scripted_hand())
    cmds = robot.commands
    assert len(cmds) > 40
    p0 = cmds[0].pitch_rad
    pos0 = np.array(cmds[0].position_m)
    # t window of phase B in the command stream (commands carry the hand timestamps)
    t_start = cmds[0].timestamp
    def window(a, b):
        return [x for x in cmds if a <= x.timestamp - t_start <= b]
    # Corrupted values (a -80 deg tilt, a 3 cm drift) may leak for the single frame that arrives
    # before the closure moves (~33 ms, re-sent a few times by the 100 Hz loop) and never again.
    bad = [x for x in cmds if abs(x.pitch_rad - p0) > .12 and x.timestamp - t_start < 2.0
           or np.linalg.norm(np.array(x.position_m) - pos0) > .015 and x.timestamp - t_start < 2.0]
    assert len(bad) <= 6
    assert not bad or bad[-1].timestamp - bad[0].timestamp < .1
    assert min(x.gripper for x in cmds) < .1 and cmds[0].gripper > .9   # the gripper itself did close
    assert abs(cmds[-1].pitch_rad - (p0 + .3)) < .1      # deliberate tilt works after the fist
