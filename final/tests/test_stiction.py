import json
import numpy as np
from so101_adapter import SO101Adapter, JOINTS
from robot_adapter import RobotCommand

class StictionServo:
    """Moves toward each goal but stalls `band` degrees short, like a P-only servo."""
    is_connected = True
    is_calibrated = True
    def __init__(self, band=3.):
        self.q = dict(zip(JOINTS, [0., -60., 60., 0., 0.])); self.band = band
        self.config = type('C', (), {'max_relative_target': 2.})()
    def connect(self, calibrate=False): pass
    def get_observation(self):
        return {**{n + '.pos': v for n, v in self.q.items()}, 'gripper.pos': 50.}
    def send_action(self, a):
        for n in JOINTS:
            err = a[n + '.pos'] - self.q[n]
            if abs(err) > self.band:
                self.q[n] += err - np.sign(err) * self.band
        return a
    def disconnect(self): self.is_connected = False

def config():
    c = json.load(open('so101.example.json'))
    c.update(direct_targets=True, tracking_lead_deg=5,
             tracking_start_model_deg=dict(zip(JOINTS, [0, -40.1, 28.6, 0, 0])))
    return c

def test_homing_reaches_pose_despite_stiction():
    t = [0.]
    def clock():
        t[0] += .01
        return t[0]
    a = SO101Adapter(config(), transport=StictionServo(), clock=clock)
    import so101_adapter; so101_adapter.sleep = lambda s: None
    a.connect()   # raises 'Arm stopped before reaching' without the integrator
    goal = np.array([0, -40.1, 28.6, 0, 0])
    assert np.all(np.abs(a.measured - goal) <= 2.0)

def test_tracking_removes_steady_state_error():
    t = [0.]
    def clock():
        t[0] += .002
        return t[0]
    a = SO101Adapter(config(), transport=StictionServo(), clock=clock)
    import so101_adapter; so101_adapter.sleep = lambda s: None
    a.connect()
    x, y, z, p, r = a.home()
    for _ in range(600):
        t[0] += .01
        a.send(RobotCommand((x + .03, y, z), p, r, .5, t[0]))
    assert np.linalg.norm(a.data.site_xpos[a.site] - [x + .03, y, z]) < .005

def test_gripper_moves_with_home_and_cannot_fail_the_move():
    import so101_adapter; so101_adapter.sleep = lambda s: None
    class Gripper(StictionServo):
        def __init__(self):
            super().__init__(band=0.); self.g = 90.; self.sent = []
        def get_observation(self):
            return {**super().get_observation(), 'gripper.pos': self.g}
        def send_action(self, a):
            super().send_action(a)
            if 'gripper.pos' in a: self.g = max(a['gripper.pos'], 40.)   # blocked at 40 by an object
            return a
    t = [0.]
    def clock():
        t[0] += .01
        return t[0]
    c = config(); c['home_gripper_pct'] = 10.
    c['home_joint_deg'] = dict(zip(JOINTS, [0, -50, 50, 0, 0]))
    a = SO101Adapter(c, transport=Gripper(), clock=clock)
    a.connect()
    assert a.robot.g == 40.   # went toward 10, stopped on the object, move still succeeded

def test_close_does_not_mask_original_error_when_servos_vanish():
    class Dead(StictionServo):
        def disconnect(self):
            raise ConnectionError('Failed to disable torque: Operation timed out')
    a = SO101Adapter(config(), transport=Dead())
    a.connected = True
    a.close()   # must not raise; the original connect error stays visible

def test_gravity_feedforward_cancels_sag():
    """Servo sags by k*gravity torque; feedforward should remove most of it."""
    import so101_adapter; so101_adapter.sleep = lambda s: None
    K = 4.0   # sag in degrees per N*m

    class Sag(StictionServo):
        def __init__(self, adapter_ref):
            super().__init__(band=0.); self.ref = adapter_ref
        def send_action(self, a):
            ad = self.ref[0]
            tau = ad.data.qfrc_bias[ad.dofs]
            for i, n in enumerate(JOINTS):          # arrives short by K*tau (SDK sign = +1)
                self.q[n] = a[n + '.pos'] - K * tau[i]
            return a
    def run(ff):
        t = [0.]
        def clock():
            t[0] += .002
            return t[0]
        c = config(); c['gravity_ff_deg_per_nm'] = {n: ff for n in JOINTS}
        c['tracking_lead_deg'] = 10
        ref = [None]; robot = Sag(ref)
        a = SO101Adapter(c, transport=robot, clock=clock); ref[0] = a
        a.connect()
        x, y, z, p, r = a.home()
        a.bias_limit = 0
        so101_adapter.BIAS_LIMIT_DEG, old = 0.0, so101_adapter.BIAS_LIMIT_DEG   # isolate feedforward
        try:
            for _ in range(400):
                t[0] += .01
                a.send(RobotCommand((x + .02, y, z), p, r, .5, t[0]))
        finally:
            so101_adapter.BIAS_LIMIT_DEG = old
        return np.linalg.norm(a.data.site_xpos[a.site] - [x + .02, y, z]) * 100
    assert run(K) < .3 * run(0.) and run(K) < 0.5
