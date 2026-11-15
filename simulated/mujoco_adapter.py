"""MuJoCo implementation of the robot adapter; owns simulation and IK."""
from math import atan2, hypot
import numpy as np
import mujoco

from so101_kinematics import gripper_pitch, solve_position_ik

class MujocoSO101Adapter:
    """SO-101 simulator backend; simulation details stay behind adapter API."""
    height_gain = 4.0  # 1 cm of vertical hand movement requests 4 cm in simulation.
    wrist_roll_direction = -1.0  # Match the mirrored camera's perceived hand twist.
    def __init__(self, scene, viewer=True):
        self.show_viewer = viewer
        self.scene = str(scene)
        self.model = self.data = self.viewer = None
        self.site = None
        self.joints = self.actuators = None
        self.roll_actuator = self.gripper_actuator = None

    def connect(self):
        import mujoco
        import mujoco.viewer
        self.mujoco = mujoco
        self.model = mujoco.MjModel.from_xml_path(self.scene)
        self.data = mujoco.MjData(self.model)
        for name, angle in (("shoulder_lift", -.7), ("elbow_flex", .5)):
            joint = self.model.joint(name)
            self.data.qpos[joint.qposadr[0]] = angle
            self.data.ctrl[self.model.actuator(name).id] = angle
        self.site = self.model.site("gripperframe").id
        self.joints = [self.model.joint(n) for n in ("shoulder_pan", "shoulder_lift", "elbow_flex", "wrist_flex")]
        self.actuators = [self.model.actuator(n).id for n in ("shoulder_pan", "shoulder_lift", "elbow_flex", "wrist_flex")]
        self.roll_actuator = self.model.actuator("wrist_roll").id
        self.gripper_actuator = self.model.actuator("gripper").id
        self.data.ctrl[self.gripper_actuator] = self.model.actuator_ctrlrange[self.gripper_actuator, 1]
        mujoco.mj_forward(self.model, self.data)
        self.scratch = mujoco.MjData(self.model)
        if self.show_viewer:
            self.viewer = mujoco.viewer.launch_passive(self.model, self.data)

    def home(self):
        p = self.data.site_xpos[self.site]
        return (float(p[0]), float(p[1]), float(p[2]),
                gripper_pitch(self.data, self.site),
                float(self.data.qpos[self.model.joint("wrist_roll").qposadr[0]]))

    def telemetry(self):
        """Return measured end-effector position, five arm joints, and normalized gripper."""
        p = self.data.site_xpos[self.site]
        joint_names = ("shoulder_pan", "shoulder_lift", "elbow_flex", "wrist_flex", "wrist_roll")
        joints = [float(self.data.qpos[self.model.joint(n).qposadr[0]]) for n in joint_names]
        actuator = self.gripper_actuator
        low, high = self.model.actuator_ctrlrange[actuator]
        gripper = float(np.clip((self.data.ctrl[actuator] - low) / (high - low), 0, 1))
        return {"position_m": [float(v) for v in p], "joints_rad": joints, "gripper": gripper}

    def send(self, command):
        command.validate()
        target = command.position_m
        angles, _ = solve_position_ik(self.model, self.data, self.site, self.joints,
            np.asarray(target), command.pitch_rad, command.roll_rad,
            position_priority=True, scratch=self.scratch)
        for actuator, angle in zip(self.actuators, angles):
            self.data.ctrl[actuator] = angle
        self.data.ctrl[self.roll_actuator] = np.clip(command.roll_rad, *self.model.actuator_ctrlrange[self.roll_actuator])
        low, high = self.model.actuator_ctrlrange[self.gripper_actuator]
        self.data.ctrl[self.gripper_actuator] = low + command.gripper * (high - low)

    def update(self, dt):
        for _ in range(min(20, max(1, round(dt / self.model.opt.timestep)))):
            self.mujoco.mj_step(self.model, self.data)
        if self.viewer is not None:
            self.viewer.sync()

    def running(self):
        return self.data is not None and (self.viewer is None or self.viewer.is_running())

    def close(self):
        if self.viewer is not None:
            self.viewer.close()



def create_robot():
    from pathlib import Path
    return MujocoSO101Adapter(Path(__file__).with_name("robotstudio_so101") / "scene.xml")
