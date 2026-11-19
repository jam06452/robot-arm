import json
import pytest
from so101_adapter import SO101Adapter, JOINTS
from robot_adapter import RobotCommand
from test_stiction import StictionServo, config

class Bus:
    def __init__(self): self.volts = 55; self.torque = 1; self.status = 0; self.fail = False
    def sync_read(self, reg, normalize=True, **kw):
        if self.fail: raise ConnectionError('timeout')
        value = {'Present_Voltage': self.volts, 'Torque_Enable': 1, 'Status': 0}[reg]
        out = {n: value for n in (*JOINTS, 'gripper')}
        if reg == 'Torque_Enable': out['elbow_flex'] = self.torque
        if reg == 'Status': out['elbow_flex'] = self.status
        return out

def make():
    robot = StictionServo(band=0.); robot.bus = Bus()
    t = [0.]
    a = SO101Adapter(config(), transport=robot, clock=lambda: t[0])
    a.connected = True; a.last_send = 0.; a.measured = __import__('numpy').zeros(5); a.grip = 50.
    return a, robot, t

def cmd(a, t):
    t[0] += .2
    a._health_check(t[0])

def test_healthy_passes_and_records_lowest_voltage():
    a, robot, t = make(); cmd(a, t); robot.bus.volts = 49; cmd(a, t)
    assert a.lowest_voltage == 4.9

def test_torque_loss_is_reported_as_a_reset():
    a, robot, t = make(); robot.bus.torque = 0
    with pytest.raises(RuntimeError, match='lost torque'): cmd(a, t)

def test_low_voltage_stops():
    a, robot, t = make(); robot.bus.volts = 40
    with pytest.raises(RuntimeError, match='Supply voltage'): cmd(a, t)

def test_error_flags_stop():
    a, robot, t = make(); robot.bus.status = 32
    with pytest.raises(RuntimeError, match='error flags'): cmd(a, t)

def test_bus_timeout_gives_power_hint():
    a, robot, t = make(); robot.bus.fail = True
    with pytest.raises(RuntimeError, match='power dip or loose cable'): cmd(a, t)

def test_watchdog_can_be_disabled():
    a, robot, t = make(); a.watchdog = False; robot.bus.torque = 0; cmd(a, t)

def test_gripper_overload_is_recovered_not_fatal_and_limits_squeeze():
    class GBus(Bus):
        def __init__(self):
            super().__init__(); self.writes = []; self.gstatus = 32
        def sync_read(self, reg, normalize=True, **kw):
            out = super().sync_read(reg, normalize, **kw)
            if reg == 'Status': out['gripper'] = self.gstatus
            return out
        def read(self, reg, motor, normalize=True, **kw): return 2000
        def write(self, reg, motor, value, normalize=True, **kw):
            self.writes.append((reg, motor, value))
            if reg == 'Torque_Enable' and value == 1: self.gstatus = 0
    a, robot, t = make(); robot.bus = GBus(); a.grip = 30.
    cmd(a, t)                                    # must not raise
    assert ('Torque_Enable', 'gripper', 1) in robot.bus.writes
    assert a.grip_floor is not None

def test_arm_joint_flag_is_still_fatal():
    a, robot, t = make()
    class B(Bus):
        def sync_read(self, reg, normalize=True, **kw):
            out = super().sync_read(reg, normalize, **kw)
            if reg == 'Status': out['elbow_flex'] = 32
            return out
    robot.bus = B()
    with pytest.raises(RuntimeError, match='error flags'): cmd(a, t)


def make_with_home(volts=55):
    import numpy as np, so101_adapter
    so101_adapter.sleep = lambda s: None
    class HBus(Bus):
        def write(self, *args, **kw): pass
    robot = StictionServo(band=0.); robot.bus = HBus(); robot.bus.volts = volts
    robot.q = dict(zip(JOINTS, [0., -30., 40., 0., 0.]))       # away from home
    t = [0.]
    def clock():
        t[0] += .005
        return t[0]
    c = config(); c['home_joint_deg'] = dict(zip(JOINTS, [0, -60, 60, 0, 0]))
    a = SO101Adapter(c, transport=robot, clock=clock)
    a.connected = True; a.last_send = 0.
    a._read()
    return a, robot, t

def test_low_voltage_retreats_to_home_then_stops():
    a, robot, t = make_with_home(volts=41)
    with pytest.raises(RuntimeError, match='moved to home before stopping'):
        a._health_check(1.)
    assert abs(robot.q['shoulder_lift'] - (-60)) < 2 and abs(robot.q['elbow_flex'] - 60) < 2

def test_servo_reset_cannot_retreat_and_just_stops():
    a, robot, t = make_with_home()
    robot.bus.torque = 0
    with pytest.raises(RuntimeError, match='lost torque'):
        a._health_check(1.)
    assert robot.q['shoulder_lift'] == -30        # never commanded

def test_load_is_shed_as_voltage_sags():
    a, robot, t = make_with_home(volts=47)          # 4.7 V: at the soft threshold
    a._health_check(1.); assert a.load_scale == 1.
    robot.bus.volts = 45; a._health_check(2.)       # 4.5 V: between soft and hard limit
    assert .3 <= a.load_scale < 1.


def test_gripper_step_shrinks_with_the_supply():
    import numpy as np
    from robot_adapter import RobotCommand
    a, robot, t = make()
    a.measured = np.zeros(5); a.last_send = 0.
    sent = []
    robot.send_action = lambda act: (sent.append(act['gripper.pos']), act)[1]
    scales = []
    for volts in (55, 45):                              # healthy supply, then a sagging one (4.5 V)
        robot.bus.volts = volts; t[0] += .5
        a.send(RobotCommand((.3, 0., .3), 0., 0., 0.0, t[0]))      # a fist: fully closed requested
        scales.append(a.load_scale)
    full, shed = 50 - sent[0], 50 - sent[1]            # the fake servo reports the gripper at 50%
    assert scales[0] == 1. and .3 <= scales[1] < 1.
    assert shed == pytest.approx(full * scales[1], abs=.01)
