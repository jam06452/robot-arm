import json
import logging
import os
from pathlib import Path
from bisect import bisect_right
from math import isfinite
from queue import SimpleQueue, Empty
from time import monotonic, sleep
from tempfile import NamedTemporaryFile

import numpy as np
import mujoco
from so101_kinematics import gripper_pitch, solve_point_ik, solve_position_ik
from workspace import ReachableWorkspace

JOINTS = ('shoulder_pan', 'shoulder_lift', 'elbow_flex', 'wrist_flex', 'wrist_roll')
MAX_RELATIVE_TARGET = 2.0
logging.getLogger('lerobot.robots.utils').setLevel(logging.ERROR)
POSE_TOLERANCE_DEG = 2.0
BIAS_LIMIT_DEG = 6.0
UNLIMITED_ACCEL_DEG_S2 = 1000.
HOMING_SPEED_DEG_S = np.array([90., 90., 90., 90., 90.])
HOMING_ACCEL_DEG_S2 = np.array([150., 80., 80., 150., 200.])
GRAVITY_FF_LIMIT_DEG = 8.0
SOFT_VOLTAGE_MARGIN = 0.5
ROLL_SEAM_MARGIN_DEG = 150.0
# Hold detection for replayed grips (percent of the gripper's own 0-100 scale, milliseconds).
HOLD_TOLERANCE_PCT = 3.0      # the gripper counts as still while it stays inside this band
HOLD_MIN_STILL_MS = 300       # ...for at least this long
HOLD_RAMP_MS = 250            # squeeze builds up over this long once the hold is established
HOLD_LOOKBACK_MS = 4000       # it must have been this much more open shortly before
HOLD_CLOSED_BY_PCT = 6.0      # ...by at least this much (it closed down onto something)
# Replay accuracy
SAG_WINDOW_DEG = 8.0    # errors up to this are treated as correctable (sag, friction); bigger
                        # ones are not (a blocked or shoved arm) and are never integrated
LEAD_ADAPT_PER_S = 4.0  # how fast the lookahead learns the servos' real lag
LEAD_MAX_MS = 250.0
LEAD_MIN_SPEED_DEG_MS = 0.02   # (20 deg/s) lag is only judged while the path is really moving
TANGENT_PROBE_MS = 30.0
STALL_BELOW_RATE = 0.1  # progress slower than this fraction of real time counts as stalled
SETTLE_MAX_S = 2.0      # how long a job may wait at its last pose for the arm to arrive
STATS_WARMUP_S = 0.4    # tracking error is only measured after this (the arm starts up to
                        # POSE_TOLERANCE_DEG off the first pose, which is not lag)
MAX_JOB_SAMPLES = 40_000
MIN_JOB_SPEED, MAX_JOB_SPEED = 0.1, 2.0


def plan_timing(samples, speed, v_limit, a_limit, grid_ms=10., window_steps=6, passes=12):
    """Wall-clock times (ms, from 0) at which playback should reach each sample.

    The recorded *path* is never changed; only how long each part takes. Where the recording asks
    a joint for more speed (deg/s) or acceleration (deg/s^2) than `v_limit` / `a_limit` allow,
    that stretch of the motion is slowed just enough to stay within them; the rest keeps its
    recorded (speed-scaled) timing. Use inf for "no limit".

    Velocity and acceleration are judged over a short window of wall-clock time (single servo
    steps are far too noisy), and the plan is refined by measuring the *retimed* motion and
    stretching again where it still exceeds a limit, until it does not.
    """
    t = np.array([x['t_ms'] for x in samples], float) / 1000.
    t -= t[0]
    q = np.rad2deg([x['joints_rad'] for x in samples])
    wall = t / speed * 1000.   # the timing asked for, before any hardware limit
    if wall[-1] <= 0:
        return wall
    v_limit = np.asarray(v_limit, float)
    a_limit = np.asarray(a_limit, float)
    step = grid_ms / 1000.
    w = window_steps
    for _ in range(passes):
        grid = np.arange(0., wall[-1] / 1000. + step, step)
        qg = np.stack([np.interp(grid * 1000., wall, q[:, j]) for j in range(q.shape[1])], axis=1)
        padded = np.pad(qg, ((2 * w, 2 * w), (0, 0)), mode='edge')
        k = np.arange(len(grid)) + 2 * w
        velocity = (padded[k + w] - padded[k - w]) / (2 * w * step)
        accel = (padded[k + 2 * w] - 2 * padded[k] + padded[k - 2 * w]) / (2 * w * step) ** 2
        with np.errstate(divide='ignore', invalid='ignore'):
            over = np.maximum(np.abs(velocity) / v_limit, np.sqrt(np.abs(accel) / a_limit))
        over = np.nan_to_num(over, nan=0., posinf=0.).max(axis=1)
        if over.max() <= 1.01:
            break
        stretch = np.maximum(over, 1.)
        # the limit was measured over a window, so slow the whole window, not just its centre
        stretch = np.lib.stride_tricks.sliding_window_view(
            np.pad(stretch, 2 * w, mode='edge'), 4 * w + 1).max(axis=1)
        new_grid = np.concatenate([[0.], np.cumsum(step * stretch[:-1] * 1000.)])
        wall = np.interp(wall, grid * 1000., new_grid)
        wall = np.maximum.accumulate(wall)
    return wall


def sample_at(samples, times, hold, t):
    """Recorded pose at time `t` (ms): (joints_rad ndarray, gripper 0..1 or None, hold weight).
    Linear between samples; before the first / after the last it holds that sample."""
    if t <= times[0]:
        a = samples[0]
        return np.array(a['joints_rad'], float), a.get('gripper'), hold[0]
    if t >= times[-1]:
        a = samples[-1]
        return np.array(a['joints_rad'], float), a.get('gripper'), hold[-1]
    i = bisect_right(times, t) - 1
    a, b = samples[i], samples[i + 1]
    span = times[i + 1] - times[i]
    f = 0. if span <= 0 else (t - times[i]) / span
    joints = np.array(a['joints_rad'], float) * (1 - f) + np.array(b['joints_rad'], float) * f
    ga, gb = a.get('gripper'), b.get('gripper')
    grip = ga if ga is None or gb is None else ga * (1 - f) + gb * f
    return joints, grip, hold[i] * (1 - f) + hold[i + 1] * f


def hold_weights(samples):
    """Per-sample 0..1 weight: how much to squeeze the gripper past its recorded position.

    A hold is a stretch where the gripper stopped moving after closing down from a more open
    position, e.g. jaws stopped by an object. Everything else (an empty gripper resting closed,
    opening, being open, releasing) is 0 and replays exactly as recorded. This works from the
    recording's own shape, so it does not depend on what the arm's open and closed readings are.
    """
    values = [None if s.get('gripper') is None else s['gripper'] * 100 for s in samples]
    times = [s['t_ms'] for s in samples]
    weights = [0.] * len(samples)
    i = 0
    while i < len(samples):
        if values[i] is None:
            i += 1
            continue
        lo = hi = values[i]
        j = i + 1
        while j < len(samples) and values[j] is not None \
                and max(hi, values[j]) - min(lo, values[j]) <= HOLD_TOLERANCE_PCT:
            lo, hi = min(lo, values[j]), max(hi, values[j])
            j += 1
        start = times[i]
        if times[j - 1] - start >= HOLD_MIN_STILL_MS:
            earlier = [v for v, t in zip(values[:i], times[:i])
                       if v is not None and start - HOLD_LOOKBACK_MS <= t < start]
            if earlier and max(earlier) >= hi + HOLD_CLOSED_BY_PCT:
                for k in range(i, j):
                    weights[k] = min(1., max(0., (times[k] - start - HOLD_MIN_STILL_MS)
                                                 / HOLD_RAMP_MS))
        i = j
    return weights


class SO101Adapter:
    height_gain = 4.0
    wrist_roll_direction = -1.0

    def __init__(self, config, transport=None, clock=monotonic):
        self.config = config
        self.robot = transport
        self.clock = clock
        self.connected = False
        # Teach mode (torque off, arm moved by hand). Requests arrive from another thread but
        # are only applied in update(), so the serial bus is only ever used by the main loop.
        self.tracking_start_pose = True
        self.teaching = False
        self.moving_home = False
        self._home_after_teach = False
        self.teach_error = None
        self._requests = SimpleQueue()
        # Recorded-motion playback (a "job"). `playback` is replaced, never mutated, so another
        # thread can read it for telemetry; `_pl` is the live state machine, main loop only.
        self.playback = None
        self._pl = None
        self.measured = None
        self.grip = None
        self.read_at = None  # clock() when the servos were last actually read
        self._lead_prior = None  # the servo lag learned by the last job, the next one starts from it
        mapping = config['joint_mapping']
        self.sign = np.array([mapping[n]['sign'] for n in JOINTS], float)
        self.offset = np.array([mapping[n]['offset_deg'] for n in JOINTS], float)
        if not np.all(np.isin(self.sign, [-1, 1])) or not np.all(np.isfinite(self.offset)):
            raise ValueError('Invalid joint mapping')
        self.direct_targets = config.get('direct_targets', False)
        self.pitch_direction = float(config.get('pitch_direction', 1.))
        self.pitch_gain = float(config.get('pitch_gain', 1.))
        legacy = {True: 'overlay', False: 'hold_tip'}.get(config.get('tilt_wrist_only'))
        self.tilt_mode = config.get('tilt_mode', legacy or 'direct')
        if self.tilt_mode not in ('direct', 'overlay', 'hold_tip'):
            raise ValueError('tilt_mode must be direct, overlay or hold_tip')
        self.tilt_in_ik = float(config.get('tilt_in_ik', 1.))
        if not 0 <= self.tilt_in_ik <= 1:
            raise ValueError('tilt_in_ik must be between 0 and 1')
        self.pitch_ref = self.wrist_ref = None
        self.reachable_clamp = bool(config.get('reachable_clamp', True))
        self.workspace_margin = float(config.get('workspace_margin_cm', 2.)) / 100
        self.min_height = float(config.get('min_height_cm', 2.)) / 100
        hand = config.get('hand_height_range_cm', [8., 12.])
        self.hand_height_range = [float(v) for v in hand]
        self.workspace = None
        self.height_gains = None
        self.last_ik = None
        self.last_clamp_cm = 0.
        if self.pitch_direction not in (-1., 1.) or not .2 <= self.pitch_gain <= 3.:
            raise ValueError('pitch_direction must be -1 or 1 and pitch_gain between 0.2 and 3')
        self.speed = float(config.get('joint_speed_deg_s', 20))
        self.homing_rate = config.get('homing_rate', 'paced')
        if self.homing_rate not in ('paced', 'servo'):
            raise ValueError('homing_rate must be paced or servo')
        lead = config.get('tracking_lead_deg', MAX_RELATIVE_TARGET)
        if not isinstance(lead, dict):
            lead = dict.fromkeys(JOINTS, lead)
        self.lead_vec = np.array([float(lead.get(n, MAX_RELATIVE_TARGET)) for n in JOINTS])
        caps = np.array([10., 10., 10., 60., 60.])
        if not np.all((self.lead_vec > 0) & (self.lead_vec <= caps)):
            raise ValueError('tracking_lead_deg must be > 0 and at most 10 for pan/lift/elbow, '
                             '60 for the wrist joints')
        self.tracking_lead = float(self.lead_vec.max())
        self.gripper_step = float(config.get('gripper_step_pct', 20))
        self.gripper_speed = float(config.get('gripper_speed_pct_s', 600))
        self.gripper_min = float(config.get('gripper_min_pct', 0))
        if not 0 < self.gripper_step <= 50 or not 0 < self.gripper_speed <= 1000:
            raise ValueError('Invalid gripper step or speed')
        if not 0 <= self.gripper_min <= 50:
            raise ValueError('gripper_min_pct must be between 0 and 50')
        # A hand-guided recording stores where the object stopped the jaws, so replaying that exact
        # position applies almost no force. Where the recording shows a hold (see hold_weights),
        # playback commands the gripper this many percent *more closed*. Live hand tracking
        # squeezes by commanding fully closed instead.
        self.job_grip_squeeze = float(config.get('job_grip_squeeze_pct', 25))
        if not 0 <= self.job_grip_squeeze <= 50:
            raise ValueError('job_grip_squeeze_pct must be between 0 and 50')
        # Replay accuracy. Playback follows the recorded *path*: progress along it only advances
        # while the arm is within `job_track_tolerance_deg` of where it should be, slows down as
        # the error grows, stops at `job_track_hard_deg`, and fails the job if the arm cannot get
        # back within tolerance for `job_stall_s`. The servos are P-controlled, so they trail a
        # moving goal and sag under load: aiming `job_lookahead_ms` ahead cancels the lag and a
        # bounded integral (`job_sag_*`) learns the sag. (0 disables lookahead and the integral.)
        self.job_track_tol = float(config.get('job_track_tolerance_deg', 1.0))
        self.job_track_hard = float(config.get('job_track_hard_deg', 2.5))
        self.job_stall_s = float(config.get('job_stall_s', 3.0))
        self.job_limit_fraction = float(config.get('job_limit_fraction', 0.8))
        self.job_lookahead_ms = float(config.get('job_lookahead_ms', 80))
        self.job_sag_rate = float(config.get('job_sag_correction_per_s', 3.0))
        self.job_sag_limit = float(config.get('job_sag_limit_deg', 10))
        if not 0.2 <= self.job_track_tol < self.job_track_hard <= 15 \
                or not 0.5 <= self.job_stall_s <= 30:
            raise ValueError('job_track_tolerance_deg must be 0.2-15 and below job_track_hard_deg '
                             '(at most 15), and job_stall_s 0.5-30')
        if not 0.2 <= self.job_limit_fraction <= 1.0:
            raise ValueError('job_limit_fraction must be between 0.2 and 1')
        if not 0 <= self.job_lookahead_ms <= 300 or not 0 <= self.job_sag_rate <= 10 \
                or not 0 <= self.job_sag_limit <= 20:
            raise ValueError('job_lookahead_ms must be 0-300, job_sag_correction_per_s 0-10 '
                             'and job_sag_limit_deg 0-20')
        self.homing_lead = float(config.get('homing_lead_deg', float(self.lead_vec[:3].max())))
        if not 0 < self.homing_lead <= 360:
            raise ValueError('homing_lead_deg must be greater than zero and at most 360')
        self.timeout = float(config.get('command_timeout_s', .3))
        if not 0 < self.speed <= 90 or not 0 < self.timeout <= 1:
            raise ValueError('Invalid speed or timeout')
        self.model = mujoco.MjModel.from_xml_path(str(Path(__file__).with_name('so101.xml')))
        self.data = mujoco.MjData(self.model)
        self.scratch = mujoco.MjData(self.model)
        self.joints = [self.model.joint(n) for n in JOINTS]
        model_limits = np.rad2deg([joint.range for joint in self.joints])
        self.feedback_limits = np.sort(
            (model_limits - self.offset[:, None]) / self.sign[:, None], axis=1)
        if config.get('calibration_dir'):
            path = Path(config['calibration_dir']) / (config['id'] + '.json')
            calibration = json.loads(path.read_text())
            for i, name in enumerate(JOINTS):
                entry = calibration[name]
                low, high = entry['range_min'], entry['range_max']
                if not 0 <= low < high <= 4095:
                    raise ValueError(f'Invalid STS3215 calibration range for {name}')
                half_span = (high - low) * 180 / 4095
                self.feedback_limits[i] = [-half_span, half_span]
        speed = {'shoulder_pan': 90, 'shoulder_lift': 60, 'elbow_flex': 60,
                 'wrist_flex': 90, 'wrist_roll': 90}
        accel = {'shoulder_pan': 150, 'shoulder_lift': 80, 'elbow_flex': 80,
                 'wrist_flex': 150, 'wrist_roll': 200}
        speed.update(config.get('max_joint_speed_deg_s', {}))
        accel.update(config.get('max_joint_accel_deg_s2', {}))
        self.max_speed = np.array([speed[n] for n in JOINTS], float)
        self.max_accel = np.array([accel[n] for n in JOINTS], float)
        if not (np.all(self.max_speed > 0) and np.all(self.max_accel > 0)
                and np.all(self.max_speed <= 720)):
            raise ValueError('Invalid joint speed or acceleration limit')
        self.motion_limits = bool(config.get('motion_limits', True))
        self.traj_pos = self.traj_vel = self.bias = None
        gains = config.get('gravity_ff_deg_per_nm', {})
        self.gravity_ff = np.array([float(gains.get(n, 0.)) for n in JOINTS])
        if not np.all(np.isfinite(self.gravity_ff)) or np.any(self.gravity_ff < 0):
            raise ValueError('gravity_ff_deg_per_nm must be finite and non-negative')
        self.dofs = [j.dofadr[0] for j in self.joints]
        self.watchdog = bool(config.get('watchdog', True))
        self.min_voltage = float(config.get('min_voltage_v', 4.5))
        self.watchdog_period = .1
        self.next_check = 0.
        self.lowest_voltage = None
        self.gripper_trips = []
        self.load_scale = 1.
        self.retreating = self.retreated = False
        self.grip_floor = None
        self.qids = [j.qposadr[0] for j in self.joints]
        self.site = self.model.site('gripperframe').id
        self.last_send = None
        self.trace_pose = os.environ.get('SO101_TRACE') == '1'
        self.next_trace = 0.

    def _make_follower(self):
        from lerobot.robots.so_follower import SO101Follower, SO101FollowerConfig
        cfg = SO101FollowerConfig(
            port=self.config['port'], id=self.config['id'], use_degrees=True,
            max_relative_target=MAX_RELATIVE_TARGET, disable_torque_on_disconnect=True,
            **({'calibration_dir': Path(self.config['calibration_dir'])}
               if self.config.get('calibration_dir') else {}))
        return SO101Follower(cfg)

    def connect(self):
        if self.connected:
            raise RuntimeError('Already connected')
        if self.robot is None:
            self.robot = self._make_follower()
        try:
            self.robot.connect(calibrate=False)
            if not self.robot.is_calibrated:
                raise RuntimeError('Calibrate this robot with lerobot-calibrate before teleoperation')
            self._apply_servo_gains()
            self._go_to_start_pose()
            self.last_target = self.measured.copy()
            self.traj_pos = self.bias = None
            self.connected = True
            self.last_send = self.clock()
        except BaseException:
            self.close()
            raise

    def _apply_servo_gains(self):
        bus = getattr(self.robot, 'bus', None)
        for name, gains in self.config.get('servo_gains', {}).items():
            if bus is None:
                break
            for key, register in (('p', 'P_Coefficient'), ('i', 'I_Coefficient'),
                                  ('d', 'D_Coefficient'), ('torque_limit', 'Torque_Limit'),
                                  ('acceleration', 'Acceleration')):
                if key in gains:
                    if not 0 <= int(gains[key]) <= (1000 if key == 'torque_limit' else 254):
                        raise ValueError(f'Invalid servo {key} for {name}')
                    bus.write(register, name, int(gains[key]))

    def _health_check(self, now):
        bus = getattr(self.robot, 'bus', None)
        if not self.watchdog or bus is None or self.retreating or now < self.next_check:
            return
        self.next_check = now + self.watchdog_period
        names = [*JOINTS, 'gripper']
        try:
            volts = bus.sync_read('Present_Voltage', normalize=False)
            torque = bus.sync_read('Torque_Enable', normalize=False)
            status = bus.sync_read('Status', normalize=False)
        except ConnectionError as error:
            raise RuntimeError('Lost contact with the servos (power dip or loose cable?)') from error
        low = min(volts[n] for n in (*JOINTS, 'gripper')) / 10
        self.lowest_voltage = low if self.lowest_voltage is None else min(self.lowest_voltage, low)
        soft = self.min_voltage + SOFT_VOLTAGE_MARGIN
        self.load_scale = float(np.clip((low - self.min_voltage) / SOFT_VOLTAGE_MARGIN, .3, 1.))
        if low >= soft:
            self.load_scale = 1.
        self._recover_gripper(bus, now, torque, status)
        names = list(JOINTS)
        off = [n for n in names if not torque[n]]
        if off:
            raise RuntimeError(f'{", ".join(off)} lost torque: the servo reset or shut down '
                               f'(supply was {low:.1f} V). Check the supply, connectors and cables.')
        bad = {n: status[n] for n in names if status[n]}
        if bad:
            self._fault(f'Servo error flags {bad} (bit 0 voltage, 1 sensor, 2 temperature, '
                        '3 current, 5 overload).')
        if low < self.min_voltage:
            self._fault(f'Supply voltage fell to {low:.1f} V (limit {self.min_voltage:.1f} V).')

    def _fault(self, message):
        self._safe_retreat(message)
        raise RuntimeError(message + ' The arm was moved to home before stopping.'
                           if self.retreated else message)

    def _safe_retreat(self, reason):
        self.retreated = False
        if self.retreating or 'home_joint_deg' not in self.config:
            return
        self.retreating = True
        print(f'FAULT: {reason} Retreating to home slowly...', flush=True)
        saved = (self.max_speed, self.max_accel, self.motion_limits, self.homing_rate,
                 self.config.get('homing_servo_accel'))
        try:
            self.max_speed = np.minimum(self.max_speed, 20.)
            self.max_accel = np.minimum(self.max_accel, 40.)
            self.motion_limits, self.homing_rate = True, 'paced'
            self.config['homing_servo_accel'] = 10
            self.next_check = 0.
            self._read()
            self._move_to_home()
            self.retreated = True
        except Exception as error:
            print(f'Retreat to home failed: {error}', flush=True)
        finally:
            (self.max_speed, self.max_accel, self.motion_limits, self.homing_rate, accel) = saved
            if accel is None:
                self.config.pop('homing_servo_accel', None)
            else:
                self.config['homing_servo_accel'] = accel
            self.retreating = False

    def _recover_gripper(self, bus, now, torque, status):
        if torque['gripper'] and not status['gripper']:
            return
        self.gripper_trips = [t for t in self.gripper_trips if now - t < 5.] + [now]
        if len(self.gripper_trips) > 4:
            raise RuntimeError('Gripper keeps tripping its overload protection '
                               f'(flags {status["gripper"]}); check for a jam or a loose cable.')
        present = bus.read('Present_Position', 'gripper', normalize=False)
        bus.write('Torque_Enable', 'gripper', 0)
        bus.write('Goal_Position', 'gripper', present, normalize=False)
        bus.write('Torque_Enable', 'gripper', 1)
        self._read()
        self.grip_floor = self.grip
        print(f'Gripper overload (holding something?) at {self.grip:.0f}%: re-enabled, '
              'squeeze limited until you open your hand.', flush=True)

    def _gravity_ff(self):
        if not self.gravity_ff.any():
            return np.zeros(len(JOINTS))
        torque = self.data.qfrc_bias[self.dofs]
        return np.clip(self.gravity_ff * torque * self.sign, -GRAVITY_FF_LIMIT_DEG, GRAVITY_FF_LIMIT_DEG)

    def _smooth(self, target, dt, reset, force=False):
        if reset or self.traj_pos is None:
            self.traj_pos, self.traj_vel = self.measured.copy(), np.zeros(len(JOINTS))
        if not self.motion_limits and not force:
            self.traj_pos, self.traj_vel = np.asarray(target, float).copy(), np.zeros(len(JOINTS))
            return self.traj_pos.copy()
        error = target - self.traj_pos
        wanted = np.sign(error) * np.minimum(
            self.max_speed, np.sqrt(2 * self.max_accel * np.abs(error)))
        self.traj_vel += np.clip(wanted - self.traj_vel, -self.max_accel * dt, self.max_accel * dt)
        self.traj_pos = self.traj_pos + self.traj_vel * dt
        settled = (np.abs(target - self.traj_pos) < .002) & (np.abs(self.traj_vel) < self.max_accel * dt)
        self.traj_pos = np.where(settled, target, self.traj_pos)
        self.traj_vel = np.where(settled, 0., self.traj_vel)
        free = self.max_accel >= UNLIMITED_ACCEL_DEG_S2
        if free.any():
            self.traj_pos = np.where(free, target, self.traj_pos)
            self.traj_vel = np.where(free, 0., self.traj_vel)
        return self.traj_pos.copy()

    def _read(self):
        try:
            obs = self.robot.get_observation()
        except ConnectionError as error:
            raise RuntimeError('Lost contact with the servos (power dip or loose cable?)') from error
        values = np.array([obs[n + '.pos'] for n in JOINTS], float)
        grip = float(obs['gripper.pos'])
        if not np.all(np.isfinite(values)) or not np.isfinite(grip) or not 0 <= grip <= 100:
            raise ValueError('Invalid robot feedback')
        angles = np.deg2rad(self.sign * values + self.offset)
        self._validate_positions(values)
        self.data.qpos[self.qids] = angles
        mujoco.mj_forward(self.model, self.data)
        self.measured = values
        self.grip = grip
        self.read_at = self.clock()

    def _validate_positions(self, values):
        for name, value, (low, high) in zip(JOINTS, values, self.feedback_limits):
            if not low <= value <= high:
                raise ValueError(f'{name} {value:.2f}° outside hardware range '
                                 f'[{low:.2f}, {high:.2f}]°')

    def _move_to_home(self):
        goal = np.array([self.config['home_joint_deg'][n] for n in JOINTS], float)
        self._move_to_pose(goal, 'saved home', self.homing_lead,
                           self.config.get('home_gripper_pct'))

    def _go_to_start_pose(self):
        """Saved home and, unless `tracking_start_pose` is off, the tracking start pose after it.
        Relay turns the second step off: there the arm should simply go home."""
        self._set_tracking_limits(False)
        self._read()
        if 'home_joint_deg' in self.config:
            self._move_to_home()
        if self.tracking_start_pose and 'tracking_start_model_deg' in self.config:
            model_angles = np.array([self.config['tracking_start_model_deg'][n] for n in JOINTS])
            self._move_to_pose((model_angles - self.offset) / self.sign, 'tracking start',
                               self.homing_lead, self.config.get('tracking_start_gripper_pct'))
        self._set_tracking_limits(True)

    def _return_to_start_pose(self):
        """Blocking move back to the start pose (home), then forget any stale tracking state."""
        self.moving_home = True
        try:
            self._go_to_start_pose()
        finally:
            self.moving_home = False
        self.last_target = self.measured.copy()
        self.traj_pos = self.bias = None
        self.last_send = self.clock()

    def _set_tracking_limits(self, enabled):
        if self.robot is not None and hasattr(self.robot, 'config'):
            self.robot.config.max_relative_target = (
                {**dict(zip(JOINTS, map(float, self.lead_vec))), 'gripper': self.gripper_step}
                if enabled else MAX_RELATIVE_TARGET)

    def _move_to_pose(self, goal, label, lead, grip_goal=None):
        saved_caps = (self.max_speed, self.max_accel)
        self.max_speed = np.minimum(self.max_speed, HOMING_SPEED_DEG_S)
        self.max_accel = np.minimum(self.max_accel, HOMING_ACCEL_DEG_S2)
        try:
            bus = getattr(self.robot, 'bus', None)
            accel = self.config.get('homing_servo_accel')
            if bus is None or accel is None:
                return self._move_to_pose_impl(goal, label, lead, grip_goal)
            if not 1 <= int(accel) <= 254:
                raise ValueError('homing_servo_accel must be between 1 and 254')
            for name in JOINTS:
                bus.write('Acceleration', name, int(accel))
            try:
                return self._move_to_pose_impl(goal, label, lead, grip_goal)
            finally:
                for name in JOINTS:
                    bus.write('Acceleration', name, 254)
        finally:
            self.max_speed, self.max_accel = saved_caps

    def _move_to_pose_impl(self, goal, label, lead, grip_goal=None):
        self._validate_positions(goal)
        if grip_goal is not None and not 0 <= grip_goal <= 100:
            raise ValueError('Gripper pose must be between 0 and 100')
        if hasattr(self.robot, 'config'):
            self.robot.config.max_relative_target = lead
        start = self.measured.copy()
        distance = np.max(np.abs(goal - start))
        speed = self.speed
        started = self.clock()
        progress_time = started
        next_elbow_trace = started
        best_error = distance
        bias = np.zeros(len(JOINTS))
        self.traj_pos = None
        last_tick = started
        print(f'Moving to {label} pose...', flush=True)
        while np.max(np.abs(goal - self.measured)) > POSE_TOLERANCE_DEG:
            now = self.clock()
            self._health_check(now)
            elapsed = now - started
            errors = np.abs(goal - self.measured)
            if best_error - errors.max() >= .5:
                best_error = errors.max()
                progress_time = now
            if now - progress_time > max(4., 2. / speed) or elapsed > 30 + 10 * distance / speed:
                remaining = ', '.join(
                    f'{n}: measured {v:.1f}°, goal {g:.1f}°'
                    for n, v, g, e in zip(JOINTS, self.measured, goal, errors)
                    if e > POSE_TOLERANCE_DEG)
                raise RuntimeError(f'Arm stopped before reaching {label}: {remaining}')
            target = goal if self.homing_rate == 'servo' else self._smooth(
                goal, min(.05, max(1e-3, now - last_tick)), self.traj_pos is None, force=True)
            last_tick = now
            near = (goal - self.measured) * (np.abs(goal - self.measured) < 8)
            bias = np.clip(bias + .03 * near, -BIAS_LIMIT_DEG, BIAS_LIMIT_DEG)
            target = np.clip(target + bias + self._gravity_ff(), *self.feedback_limits.T)
            target = self.measured + np.clip(target - self.measured, -lead, lead)
            action = {n + '.pos': float(v) for n, v in zip(JOINTS, target)}
            if grip_goal is not None:
                action['gripper.pos'] = float(grip_goal)
            self.robot.send_action(action)
            self._read()
            if self.trace_pose and now >= next_elbow_trace and hasattr(self.robot, 'bus'):
                bus = self.robot.bus
                motor = 'elbow_flex'
                goal_deg = bus.read('Goal_Position', motor)
                load = bus.read('Present_Load', motor)
                current = bus.read('Present_Current', motor)
                voltage = bus.read('Present_Voltage', motor)
                print(f'Elbow: final={goal[JOINTS.index(motor)]:.1f}° '
                      f'servo_goal={goal_deg:.1f}° measured={self.measured[JOINTS.index(motor)]:.1f}° '
                      f'raw_load={load} raw_current={current} raw_voltage={voltage}', flush=True)
                next_elbow_trace = now + 1.
            remaining_period = .01 - (self.clock() - now)
            if remaining_period > 0:
                sleep(remaining_period)
        if grip_goal is not None:
            settle_until = self.clock() + 1.
            while abs(grip_goal - self.grip) > 5 and self.clock() < settle_until:
                action = {n + '.pos': float(v) for n, v in zip(JOINTS, goal)}
                action['gripper.pos'] = float(grip_goal)
                self.robot.send_action(action)
                self._read()
                sleep(.01)
        print(f'Reached {label} in {self.clock() - started:.2f}s.', flush=True)

    def return_to_saved_home(self):
        if 'home_joint_deg' in self.config:
            self._set_tracking_limits(False)
            self._read()
            self._move_to_home()

    def home(self):
        self._read()
        pitch = gripper_pitch(self.data, self.site)
        self.pitch_ref = float(pitch)
        self.wrist_ref = float(self.data.qpos[self.qids[3]])
        if self.reachable_clamp and self.tilt_mode == 'direct' and self.workspace is None:
            self.workspace = ReachableWorkspace(self.model, self.site, self.joints, self.qids,
                                                self.wrist_ref, margin_m=self.workspace_margin,
                                                min_z_m=self.min_height)
            tip = self.data.site_xpos[self.site]
            r = float(np.hypot(tip[0] - self.workspace.axis[0], tip[1] - self.workspace.axis[1]))
            bounds = self.workspace.z_bounds(r)
            if bounds:
                down = (tip[2] - bounds[0]) / (self.hand_height_range[0] / 100)
                up = (bounds[1] - tip[2]) / (self.hand_height_range[1] / 100)
                self.height_gains = (float(np.clip(down, 1., 6.)), float(np.clip(up, 1., 6.)))
        return (*map(float, self.data.site_xpos[self.site]),
                pitch, float(self.data.qpos[self.qids[-1]]))

    def _wrist_per_pitch(self, angles, roll):
        work = self.scratch
        work.qpos[:] = self.data.qpos
        work.qpos[self.qids[:4]] = angles
        work.qpos[self.qids[4]] = roll
        mujoco.mj_forward(self.model, work)
        base = gripper_pitch(work, self.site)
        work.qpos[self.qids[3]] += 1e-3
        mujoco.mj_forward(self.model, work)
        return (gripper_pitch(work, self.site) - base) / 1e-3

    def gripper_position(self):
        return self.grip / 100

    def send(self, command):
        if not self.running():
            raise RuntimeError('Robot is not connected')
        command.validate()
        if self.teaching or self._pl is not None:
            return  # a person or a recorded job is moving the arm; don't fight either
        now = self.clock()
        if not 0 <= now - command.timestamp <= self.timeout:
            return
        self._health_check(now)
        self._read()
        roll = float(np.clip(command.roll_rad, *self.joints[-1].range))
        tilt = 0.
        pitch = command.pitch_rad
        if self.tilt_mode == 'direct' and self.pitch_ref is not None and self.wrist_ref is not None:
            tilt = pitch - self.pitch_ref
            target_xyz = np.array(command.position_m)
            if self.workspace is not None:
                target_xyz, moved = self.workspace.clamp(target_xyz)
                self.last_clamp_cm = moved * 100
            if now - self.last_send > self.timeout:
                self.last_ik = None
            arm = solve_point_ik(self.model, self.data, self.site, self.joints[:3],
                                 target_xyz, scratch=self.scratch, start=self.last_ik,
                                 fixed={self.qids[3]: self.wrist_ref, self.qids[4]: roll})
            self.last_ik = np.array(arm)
            angles = np.r_[arm, self.wrist_ref]
            slope = self._wrist_per_pitch(angles, roll)
            if abs(slope) > .2:
                angles[3] = np.clip(self.wrist_ref + tilt / slope, *self.joints[3].range)
            if self.tilt_in_ik > 0 and angles[3] != self.wrist_ref:
                wrist_ik = self.wrist_ref + self.tilt_in_ik * (angles[3] - self.wrist_ref)
                arm = solve_point_ik(self.model, self.data, self.site, self.joints[:3],
                                     target_xyz, scratch=self.scratch, start=arm,
                                     fixed={self.qids[3]: wrist_ik, self.qids[4]: roll})
                self.last_ik = np.array(arm)
                angles[:3] = arm
            solved = self.scratch
            solved.qpos[:] = self.data.qpos
            solved.qpos[self.qids[:4]] = angles
            solved.qpos[self.qids[4]] = roll
            mujoco.mj_forward(self.model, solved)
        else:
            if self.tilt_mode == 'overlay' and self.pitch_ref is not None:
                tilt, pitch = pitch - self.pitch_ref, self.pitch_ref
            angles, solved = solve_position_ik(self.model, self.data, self.site, self.joints[:4],
                np.array(command.position_m), pitch, roll,
                position_priority=True, scratch=self.scratch)
            if tilt:
                angles = np.array(angles, float)
                slope = self._wrist_per_pitch(angles, roll)
                if abs(slope) > .2:
                    angles[3] = np.clip(angles[3] + tilt / slope, *self.joints[3].range)
        target = (np.rad2deg(np.r_[angles, roll]) - self.offset) / self.sign
        target = np.clip(target, *self.feedback_limits.T)
        stale = now - self.last_send > self.timeout
        dt_s = min(.05, max(1e-3, now - self.last_send))
        traj = self._smooth(target, dt_s, stale)
        if stale or self.bias is None:
            self.bias = np.zeros(len(JOINTS))
        prev = getattr(self, 'prev_goal', None)
        rate = np.zeros(len(JOINTS)) if prev is None or stale else np.abs(traj - prev) / dt_s
        self.prev_goal = traj.copy()
        still = rate < 10
        self.bias = np.clip(self.bias + 3. * (traj - self.measured) * dt_s * still,
                            -BIAS_LIMIT_DEG, BIAS_LIMIT_DEG)
        ff = self._gravity_ff()
        target = np.clip(traj + self.bias + ff, *self.feedback_limits.T)
        if self.direct_targets:
            reach = self.lead_vec * self.load_scale
            delta = np.clip(target - self.measured, -reach, reach)
            target = self.measured + delta
            step = self.gripper_step * self.load_scale
            grip = self.grip + float(np.clip(command.gripper * 100 - self.grip, -step, step))
        else:
            dt = min(.05, max(0, now - self.last_send))
            delta = target - self.measured
            lead = np.zeros_like(delta)
            if now - self.last_send <= self.timeout:
                lead = np.clip(self.last_target - self.measured,
                               np.minimum(delta, 0), np.maximum(delta, 0))
            step = lead + np.clip(delta - lead, -self.speed * dt, self.speed * dt)
            reach = self.lead_vec * self.load_scale
            target = self.measured + np.clip(step, -reach, reach)
            grip = self.grip + float(np.clip(command.gripper * 100 - self.grip, -self.gripper_speed * self.load_scale * dt,
                                                          self.gripper_speed * self.load_scale * dt))
        grip = max(grip, self.gripper_min)
        if self.grip_floor is not None:
            if command.gripper * 100 > self.grip_floor + 15:
                self.grip_floor = None
            else:
                grip = max(grip, self.grip_floor)
        if self.clock() - command.timestamp > self.timeout:
            return
        action = {n + '.pos': float(v) for n, v in zip(JOINTS, target)}
        action['gripper.pos'] = grip
        sent = self.robot.send_action(action)
        self.last_target = np.array([sent[n + '.pos'] for n in JOINTS])
        clamped = np.abs(self.last_target - target) > 1e-9
        self.traj_pos = np.where(clamped, self.last_target - self.bias - ff, self.traj_pos)
        if self.trace_pose and now >= self.next_trace:
            self.next_trace = now + .5
            requested = np.round(np.asarray(command.position_m) * 100, 1)
            estimated = np.round(self.data.site_xpos[self.site] * 100, 1)
            ik_height = solved.site_xpos[self.site, 2] * 100
            print(f'height cm requested={requested[2]:.1f} IK={ik_height:.1f} '
                  f'encoder_estimate={estimated[2]:.1f} | '
                  f'lift/elbow deg sent={self.last_target[1:3].round(1)} '
                  f'read={self.measured[1:3].round(1)} | '
                  f'pitch cmd={np.degrees(command.pitch_rad):.0f} '
                  f'got={np.degrees(gripper_pitch(self.data, self.site)):.0f} deg, '
                  f'wrist sent={self.last_target[3]:.0f} read={self.measured[3]:.0f}', flush=True)
        self.last_send = now

    def telemetry(self):
        return {'measured': self.measured, 'target': self.last_target, 'grip': self.grip,
                'volts_min': self.lowest_voltage, 'load_scale': self.load_scale,
                'pitch_ref': self.pitch_ref, 'wrist_sign': float(self.sign[3]),
                'clamp_cm': self.last_clamp_cm}

    def request_teach(self, enabled):
        """Ask for teach mode on/off. Safe from any thread; applied by the next update()."""
        self.teach_error = None
        self._requests.put(('teach', bool(enabled)))

    def validate_trajectory(self, samples):
        """Reject a recording before the arm moves at all. Raises ValueError."""
        if not isinstance(samples, list) or len(samples) < 2:
            raise ValueError('a job needs at least two samples')
        if len(samples) > MAX_JOB_SAMPLES:
            raise ValueError('job is too long')

        def number(v):
            return isinstance(v, (int, float)) and not isinstance(v, bool) and isfinite(v)

        previous = None
        for i, sample in enumerate(samples):
            if not isinstance(sample, dict):
                raise ValueError(f'sample {i} is not an object')
            t, joints, grip = sample.get('t_ms'), sample.get('joints_rad'), sample.get('gripper')
            if not number(t) or t < 0 or (previous is not None and t < previous):
                raise ValueError(f'sample {i} has a bad or out-of-order time')
            previous = t
            if not isinstance(joints, list) or len(joints) != len(JOINTS) \
                    or not all(number(v) for v in joints):
                raise ValueError(f'sample {i} needs {len(JOINTS)} joint angles')
            try:
                self._validate_positions(np.rad2deg(joints))
            except ValueError as error:
                raise ValueError(f'sample {i}: {error}') from error
            if grip is not None and (not number(grip) or not 0 <= grip <= 1):
                raise ValueError(f'sample {i} has a bad gripper value')
        if samples[-1]['t_ms'] <= samples[0]['t_ms']:
            raise ValueError('job has no duration')

    def request_play(self, command_id, samples, speed=1.0):
        """Queue a recorded job. Validates first (ValueError), moves nothing until update()."""
        if isinstance(speed, bool) or not isinstance(speed, (int, float)) \
                or not MIN_JOB_SPEED <= speed <= MAX_JOB_SPEED:
            raise ValueError(f'speed must be between {MIN_JOB_SPEED} and {MAX_JOB_SPEED}')
        self.validate_trajectory(samples)
        self._requests.put(('play', command_id, samples, float(speed)))

    def request_abort(self):
        self._requests.put(('abort',))

    def request_home(self):
        """Queue a return to the saved home (e.g. when a run finishes)."""
        self._requests.put(('home',))

    def joint_state(self):
        """State for Relay: servo-frame joint angles (radians, in JOINTS order), gripper
        0..1 and the tip position in metres. Empty until the first reading."""
        measured, grip = self.measured, self.grip
        if measured is None or grip is None:
            return {}
        return {'joints_rad': [float(v) for v in np.deg2rad(measured)],
                'gripper': float(np.clip(grip / 100, 0., 1.)),
                # when these angles were really read, so a recorder can time samples by the
                # reading rather than by when it happened to ask
                'read_at': self.read_at,
                'position_m': [float(v) for v in self.data.site_xpos[self.site]]}

    def _apply_teach(self, enabled):
        if enabled == self.teaching:
            return
        if enabled and self._pl is not None:
            raise RuntimeError('a job is running')
        bus = getattr(self.robot, 'bus', None)
        if bus is None:
            raise RuntimeError('This robot has no servo bus to release')
        if enabled:
            # Release torque at the current pose. Returning home is an explicit Home command.
            bus.disable_torque(num_retry=3)
            self.teaching = True
            print('Teach mode: torque off, move the arm by hand', flush=True)
            return
        # Hold wherever the hand left the arm. Without this the servos would snap back to
        # their previous goal the moment torque comes on.
        obs = self.robot.get_observation()
        names = (*JOINTS, 'gripper')
        bus.sync_write('Goal_Position', {n: float(obs[n + '.pos']) for n in names})
        bus.enable_torque(num_retry=3)
        self.teaching = False
        self._read()
        self.last_target = self.measured.copy()
        self.traj_pos = self.bias = None
        self.last_send = self.clock()
        self._home_after_teach = False
        print('Teach mode off: torque restored', flush=True)

    def _sample_teach(self):
        try:
            self._read()
        except (ValueError, RuntimeError) as error:
            # A hand-guided arm can briefly leave the hardware range or glitch a read; keep the
            # last good sample instead of crashing the control loop.
            now = self.clock()
            if now - getattr(self, '_teach_warned', -10.) > 5.:
                self._teach_warned = now
                print(f'Teach mode: skipping a reading ({error})', flush=True)

    # --- playback of recorded jobs ----------------------------------------------------

    def _set_playback(self, command_id, state, reason=None, elapsed_ms=0, duration_ms=0, **stats):
        self.playback = {'command_id': command_id, 'state': state, 'reason': reason,
                         'elapsed_ms': int(elapsed_ms), 'duration_ms': int(duration_ms), **stats}

    def _planned_times(self, samples, speed):
        """Playback timing: the recorded timing, slowed wherever it asks for more speed or
        acceleration than this arm is configured for (the same limits live teleop obeys)."""
        if not self.motion_limits:
            return np.array([x['t_ms'] - samples[0]['t_ms'] for x in samples], float) / speed
        fraction = self.job_limit_fraction
        free = self.max_accel >= UNLIMITED_ACCEL_DEG_S2
        a_limit = np.where(free, np.inf, self.max_accel * fraction)
        return plan_timing(samples, speed, self.max_speed * fraction, a_limit)

    def _begin_playback(self, command_id, samples, speed):
        wall = self._planned_times(samples, speed)
        duration = float(wall[-1])
        recorded = samples[-1]['t_ms'] - samples[0]['t_ms']
        if self.teaching or self._pl is not None:
            self._set_playback(command_id, 'failed', 'arm is busy', 0, duration)
            return
        self._set_playback(command_id, 'starting', None, 0, duration)
        grip = samples[0].get('gripper')
        grip_pct = None if grip is None else float(np.clip(grip * 100, self.gripper_min, 100))
        self.moving_home = True
        try:
            self._set_tracking_limits(False)
            self._read()
            self._move_to_pose(np.rad2deg(samples[0]['joints_rad']), 'job start',
                               self.homing_lead, grip_pct)
            self._set_tracking_limits(True)
        except Exception as error:
            self._set_playback(command_id, 'failed', f'could not reach the start pose: {error}',
                               0, duration)
            return
        finally:
            self.moving_home = False
        t0 = self.clock()
        self._pl = {'id': command_id, 'samples': samples, 'speed': speed, 'duration': duration,
                    'recorded_ms': recorded, 'planned_ratio': duration / max(recorded / speed, 1e-9),
                    'origin': 0., 't0': t0, 's': 0.,
                    # playback runs on wall-clock ms; `orig` maps that back to recorded time
                    'times': [float(v) for v in wall],
                    'orig': np.array([x['t_ms'] - samples[0]['t_ms'] for x in samples], float),
                    'hold': hold_weights(samples),
                    'bias': np.zeros(len(JOINTS)), 'last': t0, 'steps': 0, 'stalled_for': 0.,
                    'lead': self.job_lookahead_ms if self._lead_prior is None or self.job_lookahead_ms == 0
                    else self._lead_prior,
                    'max_err': np.zeros(len(JOINTS)), 'max_grip_err': 0., 'settling_since': None}
        self._set_playback(command_id, 'running', None, 0, duration)
        slowed = self._pl['planned_ratio']
        print(f'Job started ({duration / 1000:.1f} s at x{speed:g}'
              + (f'; slowed {slowed:.2f}x where it exceeds this arm\'s speed/acceleration limits'
                 if slowed > 1.02 else '') + ')', flush=True)

    def _tracking_stats(self, pl, final_error=None):
        worst = int(np.argmax(pl['max_err']))
        done_ms = float(np.interp(pl['s'], pl['times'], pl['orig']))   # recorded time covered
        elapsed_s = self.clock() - pl['t0']
        stats = {'max_error_deg': round(float(pl['max_err'][worst]), 2),
                 'worst_joint': JOINTS[worst],
                 'max_gripper_error_pct': round(pl['max_grip_err'], 2),
                 # >1 means the job took longer than recorded (at this speed): slowed on purpose
                 # where it exceeded the arm's limits (planned_ratio), or because the arm lagged
                 'time_ratio': round(elapsed_s / (done_ms / 1000 / pl['speed']), 2)
                 if done_ms > 200 else 1.0,
                 'planned_ratio': round(pl['planned_ratio'], 2),
                 'lead_ms': round(float(pl['lead']), 1),   # the servos' lag, as learned during the job
                 'loop_hz': round(pl['steps'] / max(elapsed_s, 1e-6), 1)}
        if self.lowest_voltage is not None:
            stats['volts_min'] = round(float(self.lowest_voltage), 1)
        if final_error is not None:
            stats['final_error_deg'] = round(float(final_error), 2)
        return stats

    def _servo_snapshot(self, joint):
        """What the servos report right now, to say *why* an arm will not follow."""
        bus = getattr(self.robot, 'bus', None)
        if bus is None:
            return ''
        try:
            volts = bus.sync_read('Present_Voltage', normalize=False)
            low = min(volts[n] for n in (*JOINTS, 'gripper')) / 10
            load = bus.read('Present_Load', joint, normalize=False)
            status = bus.read('Status', joint, normalize=False)
            return f' [supply {low:.1f} V, {joint} load {load}, status {status}]'
        except Exception:
            return ''

    def _finish_playback(self, state, reason=None, final_error=None):
        pl, self._pl = self._pl, None
        if pl is None:
            return
        if state != 'finished':
            self._hold_here()  # make the servo goal the present pose so it stops where it is
        stats = self._tracking_stats(pl, final_error)
        if state == 'finished' and self.job_lookahead_ms > 0 and pl['s'] > 500 and pl['steps'] > 50:
            self._lead_prior = float(pl['lead'])   # the servos' lag does not change between jobs
        self._set_playback(pl['id'], state, reason,
                           pl['duration'] if state == 'finished' else self.playback['elapsed_ms'],
                           pl['duration'], **stats)
        self.last_target = self.measured.copy()
        self.traj_pos = self.bias = None
        self.last_send = self.clock()
        print(f'Job {state}' + (f': {reason}' if reason else '')
              + f' (path error {stats["max_error_deg"]}° at worst, on {stats["worst_joint"]}; '
              f'took {stats["time_ratio"]}x the recorded time; control loop {stats["loop_hz"]} Hz)',
              flush=True)

    def _hold_here(self):
        try:
            obs = self.robot.get_observation()
            action = {n + '.pos': float(obs[n + '.pos']) for n in (*JOINTS, 'gripper')}
            self.robot.send_action(action)
        except Exception as error:
            print(f'WARNING: could not hold position: {error}', flush=True)

    def _playback_gripper(self, grip, hold):
        """Gripper goal (percent) for a recorded value (0..1), squeezing while it holds something."""
        pct = grip * 100
        goal = max(pct - self.job_grip_squeeze * hold, self.gripper_min)
        if self.grip_floor is not None:
            # The servo overloaded while holding something: don't ask for more than it can take.
            # Released again once the recording opens clearly past it (on a small-range gripper
            # the live tracker's 15 points would never be reached).
            if pct > self.grip_floor + HOLD_CLOSED_BY_PCT:
                self.grip_floor = None
            else:
                goal = max(goal, self.grip_floor)
        return float(np.clip(goal, 0., 100.))

    def _gripper_tracking_error(self, grip, hold):
        if grip is None:
            return 0.
        # Contact may stop closure between the squeeze goal and recorded aperture.
        # Respect the overload floor; never demand extra force to advance the job.
        goal = self._playback_gripper(grip, hold)
        low, high = sorted((goal, grip * 100))
        return max(low - self.grip, self.grip - high, 0.)

    def _step_playback(self):
        pl = self._pl
        now = self.clock()
        dt = float(np.clip(now - pl['last'], 1e-3, .1))  # a hiccup must not make time jump
        pl['last'] = now
        pl['steps'] += 1
        samples, times, hold = pl['samples'], pl['times'], pl['hold']
        end = times[-1]

        # Where the arm should be on the recorded path, and how it differs from that. The
        # difference has two parts that mean different things:
        #   * across the path (cross-track): the arm is off the recorded path. This must stay small.
        #   * along the path: behind schedule means the servos are lagging (slow down and let them
        #     catch up); ahead of schedule is not a path error at all, just early.
        want_deg = np.rad2deg(sample_at(samples, times, hold, pl['s'])[0])
        probe = np.rad2deg(sample_at(samples, times, hold,
                                     min(pl['s'] + TANGENT_PROBE_MS, float(end)))[0])
        tangent = (probe - want_deg) / TANGENT_PROBE_MS          # deg per ms along the path
        along = float(tangent @ tangent)
        error = want_deg - self.measured
        if along > 1e-12:
            behind_ms = float(error @ tangent) / along             # >0: the arm is behind schedule
            across = error - behind_ms * tangent
            lag = max(behind_ms, 0.) * np.abs(tangent)             # per-joint degrees behind
        else:
            behind_ms, across, lag = 0., error, np.zeros(len(JOINTS))
        track = np.maximum(np.abs(across), lag)
        worst_error = float(np.max(track))
        if now - pl['t0'] >= STATS_WARMUP_S:
            pl['max_err'] = np.maximum(pl['max_err'], track)

        # Progress along the path is gated by that error: full speed inside the tolerance, slower
        # as the arm falls behind or strays, stopped at the hard limit. The arm is never asked to
        # be further along the path than it can follow, so the path it takes is the recorded one.
        _, recorded_grip, recorded_hold = sample_at(samples, times, hold, pl['s'])
        # Compare to the recorded aperture, not the extra squeeze goal used during a hold.
        grip_error = self._gripper_tracking_error(recorded_grip, recorded_hold)
        pl['max_grip_err'] = max(pl['max_grip_err'], grip_error)
        span = self.job_track_hard - self.job_track_tol
        rate = float(np.clip((self.job_track_hard - worst_error) / span, 0., 1.))
        # a sagging supply slows the whole motion, exactly as it softens live tracking
        rate = min(rate, float(self.load_scale), float(np.clip((5. - grip_error) / 3., 0., 1.)))
        pl['s'] = min(pl['s'] + dt * 1000 * rate, float(end))

        if rate < STALL_BELOW_RATE:
            # Keep the path position fixed and continue commanding corrections until the arm
            # catches up. A joint tracking stall is recoverable; only explicit aborts and
            # hardware/connection faults should end the run.
            pl['stalled_for'] += dt
        else:
            pl['stalled_for'] = 0.

        # Learn the servos' lag: aim further ahead while the arm trails the path, less when it is
        # early. Only while the path is really moving, and only if lookahead is enabled.
        if self.job_lookahead_ms > 0 and np.sqrt(along) > LEAD_MIN_SPEED_DEG_MS:
            pl['lead'] = float(np.clip(pl['lead'] + LEAD_ADAPT_PER_S * behind_ms * dt,
                                       0., LEAD_MAX_MS))

        # Learn the slowly changing offset (gravity, friction) the P-only servos leave behind. It
        # integrates the cross-track error only (lag is along the path, not a sag), grows only
        # while the error is small enough to be sag, and may always unwind: otherwise a bias that
        # pushed the arm out of that window could never be taken back.
        if self.job_sag_rate > 0:
            unwinding = across * pl['bias'] < 0
            learn = (np.abs(across) < SAG_WINDOW_DEG) | unwinding
            pl['bias'] = np.clip(pl['bias'] + learn * self.job_sag_rate * across * dt,
                                 -self.job_sag_limit, self.job_sag_limit)

        # Command a little ahead of the path position: the servos trail a moving goal by their lag.
        ahead = min(pl['s'] + pl['lead'], float(end))
        joints, _, _ = sample_at(samples, times, hold, ahead)
        _, grip, grip_hold = sample_at(samples, times, hold, pl['s'])
        target = np.clip(np.rad2deg(joints) + pl['bias'] + self._gravity_ff(),
                         *self.feedback_limits.T)
        action = {n + '.pos': float(v) for n, v in zip(JOINTS, target)}
        if grip is not None:
            action['gripper.pos'] = self._playback_gripper(grip, grip_hold)
        self._health_check(now)
        self.robot.send_action(action)
        try:
            self._read()
        except (ValueError, RuntimeError) as error_:
            self._finish_playback('failed', f'bad servo reading: {error_}')
            return
        self._set_playback(pl['id'], 'running', None, min(pl['s'] - pl['origin'], pl['duration']),
                           pl['duration'], **self._tracking_stats(pl))

        if pl['s'] < end:
            return
        # The path is complete; stay on the last pose until the arm is really there so the next
        # job or the trip home starts from where this one meant to end.
        if pl['settling_since'] is None:
            pl['settling_since'] = now
        gap = float(np.max(np.abs(np.rad2deg(sample_at(samples, times, hold, end)[0])
                                  - self.measured)))
        final_grip = samples[-1].get('gripper')
        grip_gap = self._gripper_tracking_error(final_grip, hold[-1])
        if gap <= self.job_track_tol and grip_gap <= 2.:
            self._finish_playback('finished', final_error=gap)
        # If the final pose is still out of tolerance, keep holding and correcting it.

    def _handle_request(self, request):
        kind = request[0]
        if kind == 'teach':
            try:
                self._apply_teach(request[1])
            except Exception as error:
                self.teach_error = f'{type(error).__name__}: {error}'
                print(f'WARNING: could not change teach mode: {self.teach_error}', flush=True)
        elif kind == 'play':
            self._begin_playback(*request[1:])
        elif kind == 'abort' and self._pl is not None:
            self._finish_playback('aborted', 'aborted by request')
        elif kind == 'home':
            if self._pl is not None:
                print('Not going home: a job is running', flush=True)
                return
            try:
                if self.teaching:
                    self._apply_teach(False)
                self._return_to_start_pose()
            except Exception as error:
                print(f'WARNING: could not go home: {error}', flush=True)

    def update(self, dt):
        while True:
            try:
                request = self._requests.get_nowait()
            except Empty:
                break
            self._handle_request(request)
        if self._pl is not None:
            self._step_playback()
        elif self.teaching:
            self._sample_teach()
        elif self._home_after_teach:
            self._home_after_teach = False
            try:
                self._return_to_start_pose()
            except Exception as error:
                print(f'WARNING: could not return home after teaching: {error}', flush=True)

    def running(self):
        return self.connected and self.robot.is_connected

    def close(self):
        self.connected = False
        if self.lowest_voltage is not None:
            print(f'Lowest supply voltage seen this session: {self.lowest_voltage:.1f} V', flush=True)
        if self.robot is not None and self.robot.is_connected:
            try:
                self.robot.disconnect()
            except Exception as error:
                print(f'WARNING: could not release the servo bus cleanly: {error}', flush=True)


def merge_config(base, overlay):
    merged = dict(base)
    for key, value in overlay.items():
        merged[key] = (merge_config(merged[key], value)
                       if isinstance(value, dict) and isinstance(merged.get(key), dict) else value)
    return merged


def load_config(path, profile=None):
    with open(path) as source:
        config = json.load(source)
    if profile:
        if not profile.isidentifier():
            raise ValueError('SO101_PROFILE must be a plain name such as safe or fast')
        overlay = Path(__file__).with_name('profiles') / f'{profile}.json'
        if not overlay.exists():
            raise RuntimeError(f'No profile {profile!r}; expected {overlay}')
        config = merge_config(config, json.loads(overlay.read_text()))
    return config


def create_robot():
    path = os.environ.get('SO101_CONFIG')
    if not path:
        raise RuntimeError('Set SO101_CONFIG to your robot JSON configuration')
    return SO101Adapter(load_config(path, os.environ.get('SO101_PROFILE')))


if __name__ == '__main__':
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument('--save-home', action='store_true', help='Save current arm angles as the startup pose')
    args = parser.parse_args()
    adapter = create_robot()
    bus = adapter._make_follower().bus
    bus.connect(handshake=False)
    try:
        readings = bus.sync_read('Present_Position')
        angles = np.array([readings[name] for name in JOINTS]) * adapter.sign + adapter.offset
        adapter.data.qpos[adapter.qids] = np.deg2rad(angles)
        mujoco.mj_forward(adapter.model, adapter.data)
        xyz = adapter.data.site_xpos[adapter.site] * 100
        print(f'Model pose (cm): forward={xyz[0]:.1f}  sideways={xyz[1]:.1f}  height={xyz[2]:.1f}')
        for i, name in enumerate(JOINTS):
            low, high = adapter.feedback_limits[i]
            angle = readings[name]
            status = 'OK' if low <= angle <= high else 'OUTSIDE'
            print(f'{name:16} {angle:7.2f}°  [{low:7.2f}, {high:7.2f}]  {status}')
    finally:
        bus.disconnect(disable_torque=False)
    if args.save_home:
        goal = np.array([readings[n] for n in JOINTS], float)
        adapter._validate_positions(goal)
        if abs(goal[-1]) > ROLL_SEAM_MARGIN_DEG:
            raise SystemExit(
                f'wrist_roll is {goal[-1]:.1f} deg, next to the encoder wrap at +/-180 where '
                'the same physical pose reads as either side and the wrist cannot reach both. '
                f'Twist the wrist to within {ROLL_SEAM_MARGIN_DEG:.0f} deg of centre and save again.')
        adapter.config['home_joint_deg'] = dict(zip(JOINTS, goal.tolist()))
        adapter.config['home_gripper_pct'] = float(readings['gripper'])
        path = Path(os.environ['SO101_CONFIG'])
        with NamedTemporaryFile('w', dir=path.parent, delete=False) as tmp:
            json.dump(adapter.config, tmp, indent=2)
            tmp.write('\n')
        os.replace(tmp.name, path)
        print(f'Saved startup home to {path}')
