"""LeRobot SO-101 transport with model-based FK/IK (no physics or viewer)."""
import json
import logging
import os
from pathlib import Path
from time import monotonic, sleep
from tempfile import NamedTemporaryFile

import numpy as np
import mujoco
from so101_kinematics import gripper_pitch, solve_point_ik, solve_position_ik
from workspace import ReachableWorkspace

JOINTS = ('shoulder_pan', 'shoulder_lift', 'elbow_flex', 'wrist_flex', 'wrist_roll')
MAX_RELATIVE_TARGET = 2.0
# Per-cycle goal clamping is intentional; don't warn about it on every cycle.
logging.getLogger('lerobot.robots.utils').setLevel(logging.ERROR)
POSE_TOLERANCE_DEG = 2.0
BIAS_LIMIT_DEG = 6.0
UNLIMITED_ACCEL_DEG_S2 = 1000.
HOMING_SPEED_DEG_S = np.array([90., 90., 90., 90., 90.])
HOMING_ACCEL_DEG_S2 = np.array([150., 80., 80., 150., 200.])
GRAVITY_FF_LIMIT_DEG = 8.0
SOFT_VOLTAGE_MARGIN = 0.5   # volts above min_voltage over which commands are scaled back
ROLL_SEAM_MARGIN_DEG = 150.0


class SO101Adapter:
    # Use the same camera-to-target mapping as the MuJoCo adapter.
    height_gain = 4.0
    wrist_roll_direction = -1.0

    def __init__(self, config, transport=None, clock=monotonic):
        self.config = config
        self.robot = transport
        self.clock = clock
        self.connected = False
        # model degrees = sign * SDK degrees + offset
        mapping = config['joint_mapping']
        self.sign = np.array([mapping[n]['sign'] for n in JOINTS], float)
        self.offset = np.array([mapping[n]['offset_deg'] for n in JOINTS], float)
        if not np.all(np.isin(self.sign, [-1, 1])) or not np.all(np.isfinite(self.offset)):
            raise ValueError('Invalid joint mapping')
        self.direct_targets = config.get('direct_targets', False)
        # Hand tilt -> gripper pitch: flip the sign or scale it without touching code.
        self.pitch_direction = float(config.get('pitch_direction', 1.))
        self.pitch_gain = float(config.get('pitch_gain', 1.))
        # Tilt only the tip: lift/elbow/pan follow the position as if there were no tilt and
        # the wrist alone adds the tilt, instead of the whole arm moving to keep the tip put.
        # tilt_mode: 'direct'   - pan/lift/elbow place the tip with the wrist at its neutral angle;
        #                         the wrist follows hand tilt alone (arm position never moves it);
        #            'overlay'  - IK keeps the gripper level, tilt is added on the wrist;
        #            'hold_tip' - IK holds the tip position while pitching (arm compensates).
        legacy = {True: 'overlay', False: 'hold_tip'}.get(config.get('tilt_wrist_only'))
        self.tilt_mode = config.get('tilt_mode', legacy or 'direct')
        if self.tilt_mode not in ('direct', 'overlay', 'hold_tip'):
            raise ValueError('tilt_mode must be direct, overlay or hold_tip')
        # How much of the tilt the arm solve includes (0..1). 1: pan/lift/elbow solve for the tip with
        # the tilted wrist already in place, so the tip stays where the hand put it while tilting; 0: the
        # wrist tilts afterwards and the tip swings about the wrist pivot (several cm).
        self.tilt_in_ik = float(config.get('tilt_in_ik', 1.))
        if not 0 <= self.tilt_in_ik <= 1:
            raise ValueError('tilt_in_ik must be between 0 and 1')
        self.pitch_ref = self.wrist_ref = None
        # Reachable-workspace clamp: commanded points the arm cannot reach are pulled to the nearest
        # reachable one (direct tilt mode), and the IK continues from its previous solution.
        self.reachable_clamp = bool(config.get('reachable_clamp', True))
        self.workspace_margin = float(config.get('workspace_margin_cm', 2.)) / 100
        self.min_height = float(config.get('min_height_cm', 2.)) / 100
        hand = config.get('hand_height_range_cm', [8., 12.])          # comfortable hand travel down/up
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
        # How far each joint's goal may run ahead of its measured angle per cycle; this is the
        # tracking speed limit. A number applies to every joint; a dict sets joints separately.
        # The structural joints stay small (a shoulder cracked from fast moves), the wrist
        # carries only the gripper so it can be much larger.
        lead = config.get('tracking_lead_deg', MAX_RELATIVE_TARGET)
        if not isinstance(lead, dict):
            lead = dict.fromkeys(JOINTS, lead)
        self.lead_vec = np.array([float(lead.get(n, MAX_RELATIVE_TARGET)) for n in JOINTS])
        caps = np.array([10., 10., 10., 60., 60.])
        if not np.all((self.lead_vec > 0) & (self.lead_vec <= caps)):
            raise ValueError('tracking_lead_deg must be > 0 and at most 10 for pan/lift/elbow, '
                             '60 for the wrist joints')
        self.tracking_lead = float(self.lead_vec.max())
        # Gripper moves are % of travel per control cycle; it carries no arm load,
        # so it is allowed to move much faster than the structural joints.
        self.gripper_step = float(config.get('gripper_step_pct', 20))
        self.gripper_speed = float(config.get('gripper_speed_pct_s', 600))
        # Never command the gripper tighter than this (% open): a fist maps to fully closed, and
        # driving it against an object or its own stop is what trips the overload protection.
        self.gripper_min = float(config.get('gripper_min_pct', 0))
        if not 0 < self.gripper_step <= 50 or not 0 < self.gripper_speed <= 1000:
            raise ValueError('Invalid gripper step or speed')
        if not 0 <= self.gripper_min <= 50:
            raise ValueError('gripper_min_pct must be between 0 and 50')
        # Goal distance allowed per cycle while homing / moving to saved poses.
        # 360 means the goal goes straight to the target at full servo speed.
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
                # LeRobot reports degrees about the midpoint of the encoder range.
                half_span = (high - low) * 180 / 4095
                self.feedback_limits[i] = [-half_span, half_span]
        # Trajectory limits protect the printed structure from large moments:
        # lift/elbow carry the whole arm, so they get the gentlest limits.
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
        # Gravity feedforward: model degrees of goal offset per N*m of gravity torque
        # (measured by tools/calibrate_gravity.py). Zero disables it.
        gains = config.get('gravity_ff_deg_per_nm', {})
        self.gravity_ff = np.array([float(gains.get(n, 0.)) for n in JOINTS])
        if not np.all(np.isfinite(self.gravity_ff)) or np.any(self.gravity_ff < 0):
            raise ValueError('gravity_ff_deg_per_nm must be finite and non-negative')
        self.dofs = [j.dofadr[0] for j in self.joints]
        # Watchdog: stop on servo reset (torque lost), error flags or a sagging supply.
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
            self._set_tracking_limits(False)
            self._read()
            if 'home_joint_deg' in self.config:
                self._move_to_home()
            if 'tracking_start_model_deg' in self.config:
                model_angles = np.array([self.config['tracking_start_model_deg'][n] for n in JOINTS])
                self._move_to_pose((model_angles - self.offset) / self.sign, 'tracking start',
                                   self.homing_lead, self.config.get('tracking_start_gripper_pct'))
            self._set_tracking_limits(True)
            self.last_target = self.measured.copy()
            self.traj_pos = self.bias = None
            self.connected = True
            self.last_send = self.clock()
        except BaseException:
            self.close()
            raise

    def _apply_servo_gains(self):
        # LeRobot's connect() resets every servo to P=16, which leaves 2-4 deg of
        # steady-state error and makes tracking slow (see tools/tune_servos.py).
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
        """Raise if a servo reset, reports an error, or the supply sags."""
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
        # Shed load as the supply sags: shrink each command's reach before a fault is needed.
        soft = self.min_voltage + SOFT_VOLTAGE_MARGIN
        self.load_scale = float(np.clip((low - self.min_voltage) / SOFT_VOLTAGE_MARGIN, .3, 1.))
        if low >= soft:
            self.load_scale = 1.
        self._recover_gripper(bus, now, torque, status)
        names = list(JOINTS)          # the gripper is handled above; arm faults are fatal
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
        """Servos still respond, so get the arm somewhere safe before stopping."""
        self._safe_retreat(message)
        raise RuntimeError(message + ' The arm was moved to home before stopping.'
                           if self.retreated else message)

    def _safe_retreat(self, reason):
        """Slowly move to the saved home with low servo acceleration (low current)."""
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
        except Exception as error:   # servos may have dropped out; the original fault still raises
            print(f'Retreat to home failed: {error}', flush=True)
        finally:
            (self.max_speed, self.max_accel, self.motion_limits, self.homing_rate, accel) = saved
            if accel is None:
                self.config.pop('homing_servo_accel', None)
            else:
                self.config['homing_servo_accel'] = accel
            self.retreating = False

    def _recover_gripper(self, bus, now, torque, status):
        """Gripping an object (or its end stop) can trip the gripper's overload protection.
        That is expected, so re-enable it, hold where it is, and limit further squeezing."""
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
        # Do not close further than where it stalled until the hand opens again.
        self.grip_floor = self.grip
        print(f'Gripper overload (holding something?) at {self.grip:.0f}%: re-enabled, '
              'squeeze limited until you open your hand.', flush=True)

    def _gravity_ff(self):
        """Goal offset (SDK degrees) that makes the servos carry the arm's weight."""
        if not self.gravity_ff.any():
            return np.zeros(len(JOINTS))
        torque = self.data.qfrc_bias[self.dofs]       # static hold torque at the measured pose
        return np.clip(self.gravity_ff * torque * self.sign, -GRAVITY_FF_LIMIT_DEG, GRAVITY_FF_LIMIT_DEG)

    def _smooth(self, target, dt, reset, force=False):
        """Advance a velocity- and acceleration-limited trajectory toward target
        (a pass-through when config motion_limits is false).

        The commanded goal follows this trajectory, never the raw (noisy) target.
        It decelerates early enough to stop on the target without overshoot."""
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
        # Settle: once within 0.002 deg and nearly stopped, land exactly on target.
        settled = (np.abs(target - self.traj_pos) < .002) & (np.abs(self.traj_vel) < self.max_accel * dt)
        self.traj_pos = np.where(settled, target, self.traj_pos)
        self.traj_vel = np.where(settled, 0., self.traj_vel)
        # A joint with an acceleration limit of UNLIMITED_ACCEL_DEG_S2 or more is not limited:
        # a huge limit would only make the trajectory chatter around its target.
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

    def _validate_positions(self, values):
        for name, value, (low, high) in zip(JOINTS, values, self.feedback_limits):
            if not low <= value <= high:
                raise ValueError(f'{name} {value:.2f}° outside hardware range '
                                 f'[{low:.2f}, {high:.2f}]°')

    def _move_to_home(self):
        goal = np.array([self.config['home_joint_deg'][n] for n in JOINTS], float)
        self._move_to_pose(goal, 'saved home', self.homing_lead,
                           self.config.get('home_gripper_pct'))

    def _set_tracking_limits(self, enabled):
        # LeRobot requires one limit per action key. Homing sends five joints,
        # while hand tracking also sends the gripper (in percentage points).
        if self.robot is not None and hasattr(self.robot, 'config'):
            self.robot.config.max_relative_target = (
                {**dict(zip(JOINTS, map(float, self.lead_vec))), 'gripper': self.gripper_step}
                if enabled else MAX_RELATIVE_TARGET)

    def _move_to_pose(self, goal, label, lead, grip_goal=None):
        # Homing and saved-pose moves keep gentle caps however generous the tracking limits are.
        saved_caps = (self.max_speed, self.max_accel)
        self.max_speed = np.minimum(self.max_speed, HOMING_SPEED_DEG_S)
        self.max_accel = np.minimum(self.max_accel, HOMING_ACCEL_DEG_S2)
        try:
            # Goals stay unlimited, but a lower servo acceleration register removes the
            # current spike of a full-speed start that can brown out a 5 V bus.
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
            # In servo mode each bus cycle requests the full permitted step.
            # Actual angular velocity depends on the servo under load.
            # Paced moves follow the same speed/acceleration-limited trajectory as
            # tracking: quick across the travel, gentle at start and stop.
            target = goal if self.homing_rate == 'servo' else self._smooth(
                goal, min(.05, max(1e-3, now - last_tick)), self.traj_pos is None, force=True)
            last_tick = now
            # Servo stiction leaves a few degrees of residual error at gentle gains.
            # Slowly integrate it into the goal (bounded) so the pose is actually reached.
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
            # Count serial I/O toward the 10 ms update period.
            remaining_period = .01 - (self.clock() - now)
            if remaining_period > 0:
                sleep(remaining_period)
        if grip_goal is not None:
            # The gripper may stop on an object or its end stop, so it can't fail the
            # move: give it up to a second to get close, holding the joints in place.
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
                # Hand-up/down gains that map the comfortable hand range onto the reachable height
                # range at the home radius, instead of a fixed gain that asks for the impossible.
                down = (tip[2] - bounds[0]) / (self.hand_height_range[0] / 100)
                up = (bounds[1] - tip[2]) / (self.hand_height_range[1] / 100)
                self.height_gains = (float(np.clip(down, 1., 6.)), float(np.clip(up, 1., 6.)))
        return (*map(float, self.data.site_xpos[self.site]),
                pitch, float(self.data.qpos[self.qids[-1]]))

    def _wrist_per_pitch(self, angles, roll):
        """d(gripper pitch)/d(wrist angle) at the given arm pose (about -1 for this arm)."""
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
            # Place the TIP with pan/lift/elbow while the wrist sits at its neutral angle, so
            # position is exact at zero tilt; tilt then rotates the wrist alone.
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
                # Second pass: solve pan/lift/elbow again with the tilted wrist in place, so the
                # tip stays on target while the wrist tilts.
                wrist_ik = self.wrist_ref + self.tilt_in_ik * (angles[3] - self.wrist_ref)
                arm = solve_point_ik(self.model, self.data, self.site, self.joints[:3],
                                     target_xyz, scratch=self.scratch, start=arm,
                                     fixed={self.qids[3]: wrist_ik, self.qids[4]: roll})
                self.last_ik = np.array(arm)
                angles[:3] = arm
            solved = self.scratch                      # for the trace line below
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
        # Remove servo stiction/sag error only while the trajectory is nearly still.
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
            step = self.gripper_step * self.load_scale          # shed load as the supply sags
            grip = self.grip + float(np.clip(command.gripper * 100 - self.grip, -step, step))
        else:
            dt = min(.05, max(0, now - self.last_send))
            # Carry forward the last accepted goal so a slow servo can build up
            # tracking error. Discard that lead on reversal or after a pause.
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
                self.grip_floor = None                      # hand opened: squeeze limit released
            else:
                grip = max(grip, self.grip_floor)
        # IK/read latency must not make an expired command eligible for transmission.
        if self.clock() - command.timestamp > self.timeout:
            return
        action = {n + '.pos': float(v) for n, v in zip(JOINTS, target)}
        action['gripper.pos'] = grip
        sent = self.robot.send_action(action)
        self.last_target = np.array([sent[n + '.pos'] for n in JOINTS])
        # If LeRobot clamped the goal, don't let trajectory or bias wind up past it.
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
        """Compact state for the session recorder."""
        return {'measured': self.measured, 'target': self.last_target, 'grip': self.grip,
                'volts_min': self.lowest_voltage, 'load_scale': self.load_scale,
                'pitch_ref': self.pitch_ref, 'wrist_sign': float(self.sign[3]),
                'clamp_cm': self.last_clamp_cm}

    def update(self, dt):
        # Servos hold their last position target when input expires. No retransmission.
        pass

    def running(self):
        return self.connected and self.robot.is_connected

    def close(self):
        self.connected = False
        if self.lowest_voltage is not None:
            print(f'Lowest supply voltage seen this session: {self.lowest_voltage:.1f} V', flush=True)
        if self.robot is not None and self.robot.is_connected:
            try:
                self.robot.disconnect()
            except Exception as error:   # e.g. servos stopped answering (power loss)
                print(f'WARNING: could not release the servo bus cleanly: {error}', flush=True)


def merge_config(base, overlay):
    """Recursively overlay `overlay` on `base` (nested dicts merge, everything else replaces)."""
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
