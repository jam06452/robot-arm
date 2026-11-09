import json
from collections import deque
from math import atan2, hypot, pi, radians, tan
from pathlib import Path
import subprocess
from threading import Thread
from time import monotonic, sleep

import mujoco
import mujoco.viewer
import numpy as np

SCENE = Path(__file__).with_name("robotstudio_so101") / "scene.xml"
PREVIEW = Path(__file__).with_name("hand_preview.py")
ARM_JOINTS = ("shoulder_pan", "shoulder_lift", "elbow_flex")
SITE = "gripperframe"
WRIST_BODY = "wrist"
PINCH_CLOSED_RATIO = 0.55
PINCH_TEN_PERCENT_RATIO = 1.00
PINCH_OPEN_RATIO = 1.10
# Robot metres per estimated metre of hand movement. Swap a sign if an axis
# moves opposite to your expectation.
SIDE_GAIN = 10.0
HEIGHT_GAIN = 10.0
HORIZONTAL_FOV_DEG = 60.0
CAMERA_IMAGE_ASPECT = 640 / 480
FALLBACK_HAND_DEPTH_M = 0.5
MIN_CALIBRATION_DEPTH_M = 0.25
MAX_CALIBRATION_DEPTH_M = 0.8
MAX_TARGET_SPEED_M_S = 1.0
WRIST_ROLL_GAIN = 1.0
MAX_WRIST_ROLL_SPEED_RAD_S = 2.0
FINGERTIP_PITCH_GAIN = 1.0
MAX_GRIPPER_PITCH_RAD = 1.4


def gripper_closed_fraction(pinch):
    """Map pinch gap to jaw closure, with 10% closure at a gap of 1.00."""
    if pinch >= PINCH_TEN_PERCENT_RATIO:
        return 0.1 * np.clip(
            (PINCH_OPEN_RATIO - pinch) /
            (PINCH_OPEN_RATIO - PINCH_TEN_PERCENT_RATIO), 0.0, 1.0
        )
    return 0.1 + 0.9 * np.clip(
        (PINCH_TEN_PERCENT_RATIO - pinch) /
        (PINCH_TEN_PERCENT_RATIO - PINCH_CLOSED_RATIO), 0.0, 1.0
    )


def gripper_pitch(data, site_id):
    """World up/down angle of the gripper's forward axis."""
    forward = data.site_xmat[site_id].reshape(3, 3)[:, 0]
    return atan2(forward[2], hypot(forward[0], forward[1]))


def solve_position_ik(model, sim_data, wrist_body_id, joints, target,
                      wrist_flex_qid, wrist_flex_angle):
    """Move the wrist centre while leaving its flex joint free to tip."""
    work = mujoco.MjData(model)
    work.qpos[:] = sim_data.qpos
    work.qpos[wrist_flex_qid] = wrist_flex_angle
    dofs = [joint.dofadr[0] for joint in joints]
    qids = [joint.qposadr[0] for joint in joints]

    for _ in range(40):
        mujoco.mj_forward(model, work)
        error = target - work.xpos[wrist_body_id]
        if np.linalg.norm(error) < 0.002:
            break
        jacp = np.zeros((3, model.nv))
        mujoco.mj_jacBody(model, work, jacp, None, wrist_body_id)
        jac = jacp[:, dofs]
        delta = jac.T @ np.linalg.solve(
            jac @ jac.T + 0.03**2 * np.eye(3), error
        )
        for joint, qid, step in zip(joints, qids, np.clip(delta, -0.08, 0.08)):
            work.qpos[qid] = np.clip(work.qpos[qid] + step, *joint.range)

    mujoco.mj_forward(model, work)
    return work.qpos[qids].copy(), work


def main():
    model = mujoco.MjModel.from_xml_path(str(SCENE))
    data = mujoco.MjData(model)
    site_id = model.site(SITE).id
    wrist_body_id = model.body(WRIST_BODY).id
    joints = [model.joint(name) for name in ARM_JOINTS]
    actuators = [model.actuator(name).id for name in ARM_JOINTS]
    # Start inside the workspace so depth can move the gripper both ways.
    for name, angle in (("shoulder_lift", -0.7), ("elbow_flex", 0.5)):
        data.qpos[model.joint(name).qposadr[0]] = angle
        data.ctrl[model.actuator(name).id] = angle
    mujoco.mj_forward(model, data)
    home = data.xpos[wrist_body_id].copy()
    target_gripper_pitch = gripper_pitch(data, site_id)
    neutral_hand = None
    neutral_hand_depth = None
    commanded_target = home.copy()
    last_target_update = None
    last_step = monotonic()
    gripper_id = model.actuator("gripper").id
    wrist_roll_id = model.actuator("wrist_roll").id
    wrist_flex_id = model.actuator("wrist_flex").id
    wrist_flex_qid = model.joint("wrist_flex").qposadr[0]
    wrist_flex_command = float(data.qpos[wrist_flex_qid])
    neutral_roll = None
    wrist_roll_home = float(data.qpos[model.joint("wrist_roll").qposadr[0]])
    wrist_roll_command = wrist_roll_home
    last_roll_update = None
    gripper_command = float(model.actuator_ctrlrange[gripper_id, 1])
    data.ctrl[gripper_id] = gripper_command

    def on_hand(position, pinch, roll, pitch):
        nonlocal neutral_hand, neutral_hand_depth
        nonlocal commanded_target, last_target_update, gripper_command
        nonlocal neutral_roll, wrist_roll_command, last_roll_update
        nonlocal target_gripper_pitch, wrist_flex_command
        if pitch is not None:
            target_gripper_pitch = float(np.clip(
                FINGERTIP_PITCH_GAIN * pitch,
                -MAX_GRIPPER_PITCH_RAD, MAX_GRIPPER_PITCH_RAD,
            ))

        if position is not None:
            hand_xy = np.asarray(position[:2], dtype=float)
            if neutral_hand is None:
                neutral_hand = hand_xy.copy()
                measured_depth = position[2]
                neutral_hand_depth = (
                    measured_depth if measured_depth is not None and
                    MIN_CALIBRATION_DEPTH_M <= measured_depth <= MAX_CALIBRATION_DEPTH_M
                    else FALLBACK_HAND_DEPTH_M
                )
            offset = hand_xy - neutral_hand
            image_width_m = 2 * neutral_hand_depth * tan(
                radians(HORIZONTAL_FOV_DEG / 2))
            image_height_m = image_width_m / CAMERA_IMAGE_ASPECT
            target = home.copy()
            # Robot X stays at its starting depth. Robot Y is sideways;
            # robot Z is height. The noisy camera depth is intentionally unused.
            target[1] += SIDE_GAIN * offset[0] * image_width_m
            target[2] = max(0.04, target[2] + HEIGHT_GAIN * offset[1] * image_height_m)
            now = monotonic()
            if last_target_update is not None:
                delta = target - commanded_target
                distance = np.linalg.norm(delta)
                max_step = MAX_TARGET_SPEED_M_S * min(now - last_target_update, 0.1)
                if distance > max_step > 0:
                    target = commanded_target + delta * (max_step / distance)
            commanded_target = target
            last_target_update = now
            desired, solved = solve_position_ik(
                model, data, wrist_body_id, joints, commanded_target,
                wrist_flex_qid, wrist_flex_command)
            for actuator, angle in zip(actuators, desired):
                data.ctrl[actuator] = angle
            low_flex, high_flex = model.actuator_ctrlrange[wrist_flex_id]
            # Positive wrist flex tips the gripper downward in this model.
            wrist_flex_command = float(np.clip(
                wrist_flex_command + gripper_pitch(solved, site_id)
                - target_gripper_pitch, low_flex, high_flex,
            ))
            data.ctrl[wrist_flex_id] = wrist_flex_command

        if roll is not None:
            if neutral_roll is None:
                neutral_roll = roll
            relative_roll = (roll - neutral_roll + pi) % (2 * pi) - pi
            low_roll, high_roll = model.actuator_ctrlrange[wrist_roll_id]
            target_roll = float(np.clip(
                wrist_roll_home + WRIST_ROLL_GAIN * relative_roll,
                low_roll, high_roll,
            ))
            now = monotonic()
            if last_roll_update is not None:
                max_step = MAX_WRIST_ROLL_SPEED_RAD_S * min(
                    now - last_roll_update, 0.1)
                target_roll = float(np.clip(
                    target_roll,
                    wrist_roll_command - max_step,
                    wrist_roll_command + max_step,
                ))
            wrist_roll_command = target_roll
            last_roll_update = now
            data.ctrl[wrist_roll_id] = wrist_roll_command

        # Thumb/index fingertip separation controls the gripper.
        closure = gripper_closed_fraction(pinch)
        low, high = model.actuator_ctrlrange[gripper_id]
        target_gripper = high - closure * (high - low)
        gripper_command += 0.25 * (target_gripper - gripper_command)
        data.ctrl[gripper_id] = gripper_command

    with mujoco.viewer.launch_passive(model, data) as viewer:
        camera = subprocess.Popen(
            ["python3", str(PREVIEW)], stdout=subprocess.PIPE,
            text=True, bufsize=1,
        )
        latest = deque(maxlen=1)

        def read_camera():
            for line in camera.stdout:
                latest.append(json.loads(line))

        Thread(target=read_camera, daemon=True).start()
        try:
            while viewer.is_running() and camera.poll() is None:
                try:
                    position, pinch, roll, pitch = latest.pop()
                except IndexError:
                    pass
                else:
                    on_hand(position, pinch, roll, pitch)
                now = monotonic()
                steps = min(20, max(1, round((now - last_step) / model.opt.timestep)))
                for _ in range(steps):
                    mujoco.mj_step(model, data)
                last_step = now
                viewer.sync()
                sleep(0.01)
        finally:
            if camera.poll() is None:
                camera.terminate()
            camera.wait()


main()
