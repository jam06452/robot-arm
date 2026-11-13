"""LeRobot SO-101 transport with model-based FK/IK (no physics or viewer)."""
import json
import os
from pathlib import Path
from time import monotonic

import numpy as np
import mujoco
from so101_kinematics import gripper_pitch, solve_position_ik

JOINTS = ('shoulder_pan', 'shoulder_lift', 'elbow_flex', 'wrist_flex', 'wrist_roll')


class SO101Adapter:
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
        self.speed = float(config.get('joint_speed_deg_s', 20))
        self.timeout = float(config.get('command_timeout_s', .3))
        if not 0 < self.speed <= 90 or not 0 < self.timeout <= 1:
            raise ValueError('Invalid speed or timeout')
        self.model = mujoco.MjModel.from_xml_path(str(Path(__file__).with_name('so101.xml')))
        self.data = mujoco.MjData(self.model)
        self.scratch = mujoco.MjData(self.model)
        self.joints = [self.model.joint(n) for n in JOINTS]
        self.qids = [j.qposadr[0] for j in self.joints]
        self.site = self.model.site('gripperframe').id
        self.last_send = None

    def connect(self):
        if self.connected:
            raise RuntimeError('Already connected')
        if self.robot is None:
            from lerobot.robots.so_follower import SO101Follower, SO101FollowerConfig
            cfg = SO101FollowerConfig(
                port=self.config['port'], id=self.config['id'], use_degrees=True,
                max_relative_target=2.0, disable_torque_on_disconnect=True,
                **({'calibration_dir': Path(self.config['calibration_dir'])}
                   if self.config.get('calibration_dir') else {}))
            self.robot = SO101Follower(cfg)
        try:
            self.robot.connect(calibrate=False)
            if not self.robot.is_calibrated:
                raise RuntimeError('Calibrate this robot with lerobot-calibrate before teleoperation')
            self._read()
            self.connected = True
            self.last_send = self.clock()
        except BaseException:
            self.close()
            raise

    def _read(self):
        obs = self.robot.get_observation()
        values = np.array([obs[n + '.pos'] for n in JOINTS], float)
        grip = float(obs['gripper.pos'])
        if not np.all(np.isfinite(values)) or not np.isfinite(grip) or not 0 <= grip <= 100:
            raise ValueError('Invalid robot feedback')
        angles = np.deg2rad(self.sign * values + self.offset)
        for joint, value in zip(self.joints, angles):
            if not joint.range[0] <= value <= joint.range[1]:
                raise ValueError('Measured joint outside model limits; check joint_mapping calibration')
        self.data.qpos[self.qids] = angles
        mujoco.mj_forward(self.model, self.data)
        self.measured = values
        self.grip = grip

    def home(self):
        self._read()
        return (*map(float, self.data.site_xpos[self.site]),
                gripper_pitch(self.data, self.site), float(self.data.qpos[self.qids[-1]]))

    def gripper_position(self):
        return self.grip / 100

    def send(self, command):
        if not self.running():
            raise RuntimeError('Robot is not connected')
        command.validate()
        now = self.clock()
        if not 0 <= now - command.timestamp <= self.timeout:
            return
        self._read()
        roll = float(np.clip(command.roll_rad, *self.joints[-1].range))
        angles, _ = solve_position_ik(self.model, self.data, self.site, self.joints[:4],
            np.array(command.position_m), command.pitch_rad, roll,
            position_priority=True, scratch=self.scratch)
        target = (np.rad2deg(np.r_[angles, roll]) - self.offset) / self.sign
        dt = min(.05, max(0, now - self.last_send))
        target = self.measured + np.clip(target - self.measured, -self.speed * dt, self.speed * dt)
        grip = self.grip + float(np.clip(command.gripper * 100 - self.grip, -100 * dt, 100 * dt))
        # IK/read latency must not make an expired command eligible for transmission.
        if self.clock() - command.timestamp > self.timeout:
            return
        action = {n + '.pos': float(v) for n, v in zip(JOINTS, target)}
        action['gripper.pos'] = grip
        self.robot.send_action(action)
        self.last_send = now

    def update(self, dt):
        # Servos hold their last position target when input expires. No retransmission.
        pass

    def running(self):
        return self.connected and self.robot.is_connected

    def close(self):
        self.connected = False
        if self.robot is not None and self.robot.is_connected:
            self.robot.disconnect()


def create_robot():
    path = os.environ.get('SO101_CONFIG')
    if not path:
        raise RuntimeError('Set SO101_CONFIG to your robot JSON configuration')
    with open(path) as source:
        return SO101Adapter(json.load(source))
