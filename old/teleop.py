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
ARM_JOINTS = ("shoulder_pan", "shoulder_lift", "elbow_flex", "wrist_flex")
SITE = "gripperframe"
WRIST_BODY = "wrist"
# All control-space distances are centimetres; MuJoCo uses metres internally.
WORKSPACE_MARGIN = 0.18
ROBOT_MIN_HEIGHT_CM = 0.0
ROBOT_MAX_HEIGHT_CM = 42.0
ROBOT_HALF_WIDTH_CM = 25.0
POSITION_GAIN = 2.0  # amplify sideways and vertical movement
DEPTH_GAIN = 2.0  # robot cm per cm moved toward the camera
ROBOT_NEAR_CM = 10.0
ROBOT_FAR_CM = 40.0
MAX_TARGET_SPEED_CM_S = 30.0
WRIST_ROLL_GAIN = 1.0
MAX_WRIST_ROLL_SPEED_RAD_S = 2.0
HAND_PITCH_GAIN = 1.0
MAX_GRIPPER_PITCH_RAD = 1.4
PITCH_IK_WEIGHT_M = 0.10  # give requested tilt meaningful weight near reach limits


def gripper_pitch(data, site_id):
    """World up/down angle of the gripper's forward axis."""
    forward = data.site_xmat[site_id].reshape(3, 3)[:, 0]
    return atan2(forward[2], hypot(forward[0], forward[1]))


def map_hand_to_robot(position, previous_cm, origin, robot_origin_cm):
    """Calibrate depth/sideways origin; map wrist height absolutely to the border."""
    x, y, depth = position
    span = 0.5 - WORKSPACE_MARGIN
    target = np.array(previous_cm, dtype=float)
    for axis, value, neutral, low, high in (
        (1, x, origin[0], -ROBOT_HALF_WIDTH_CM, ROBOT_HALF_WIDTH_CM),
    ):
        neutral = np.clip(neutral, -span + 1e-6, span - 1e-6)
        value = neutral + POSITION_GAIN * (value - neutral)
        target[axis] = np.interp(value, [-span, neutral, span],
                                 [low, robot_origin_cm[axis], high])
    target[2] = np.interp(POSITION_GAIN * y, [-span, span],
                          [ROBOT_MIN_HEIGHT_CM, ROBOT_MAX_HEIGHT_CM])
    if depth is not None and origin[2] is not None and np.isfinite(depth):
        target[0] = np.clip(robot_origin_cm[0] + DEPTH_GAIN * (origin[2] - depth),
                            ROBOT_NEAR_CM, ROBOT_FAR_CM)
    return target


def solve_position_ik(model, sim_data, site_id, joints, target, pitch, roll, *, position_priority=False):
    """Track pitch normally; relax it only when it costs position accuracy."""
    balanced = _solve_pose_ik(model, sim_data, site_id, joints, target, pitch, roll,
                              PITCH_IK_WEIGHT_M)
    error = lambda result: np.linalg.norm(result[1].site_xpos[site_id] - target)
    if not position_priority or error(balanced) <= .002:
        return balanced
    # Find the position-first solution, then preserve as much tilt as possible
    # within 2 mm of its position accuracy. These remain local IK solutions.
    candidates = [balanced]
    for weight in (.03, .01, .001):
        candidates.append(_solve_pose_ik(model, sim_data, site_id, joints,
                                         target, pitch, roll, weight))
    limit = min(map(error, candidates)) + .002
    return min((r for r in candidates if error(r) <= limit),
               key=lambda r: abs(gripper_pitch(r[1], site_id) - pitch))


def _solve_pose_ik(model, sim_data, site_id, joints, target, pitch, roll, weight):
    """Joint-limited weighted pose IK; retain the best feasible iterate."""
    work = mujoco.MjData(model)
    work.qpos[:] = sim_data.qpos
    work.qpos[model.joint("wrist_roll").qposadr[0]] = roll
    qids = [j.qposadr[0] for j in joints]
    dofs = [j.dofadr[0] for j in joints]
    best, best_cost = work.qpos.copy(), float("inf")
    for _ in range(80):
        mujoco.mj_forward(model, work)
        current_pitch = gripper_pitch(work, site_id)
        error = np.r_[target - work.site_xpos[site_id],
                      weight * (pitch - current_pitch)]
        cost = error @ error
        if cost < best_cost:
            best, best_cost = work.qpos.copy(), cost
        if np.linalg.norm(error[:3]) < .0005 and abs(pitch - current_pitch) < .005:
            break
        jacp = np.zeros((3, model.nv))
        jacr = np.zeros((3, model.nv))
        mujoco.mj_jacSite(model, work, jacp, jacr, site_id)
        forward = work.site_xmat[site_id].reshape(3, 3)[:, 0]
        horizontal = max(np.hypot(forward[0], forward[1]), 1e-8)
        # d(asin(forward.z))/dq, using df/dq = angular_axis cross forward.
        pitch_jac = weight * (jacr[0, dofs] * forward[1]
                              - jacr[1, dofs] * forward[0]) / horizontal
        jac = np.vstack((jacp[:, dofs], pitch_jac))
        delta = jac.T @ np.linalg.solve(jac @ jac.T + 0.008**2 * np.eye(4), error)
        for joint, qid, step in zip(joints, qids, np.clip(delta, -0.12, 0.12)):
            work.qpos[qid] = np.clip(work.qpos[qid] + step, *joint.range)
    work.qpos[:] = best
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
    home = data.site_xpos[site_id].copy() * 100
    target_gripper_pitch = gripper_pitch(data, site_id)
    neutral_hand = None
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

    home_ctrl = data.ctrl.copy()
    home_pitch = target_gripper_pitch
    paused = False

    def on_command(message):
        nonlocal paused, neutral_hand, neutral_roll, commanded_target
        nonlocal last_target_update, last_roll_update, wrist_roll_command
        nonlocal target_gripper_pitch, gripper_command
        command = message["command"]
        if command == "rehome":
            paused = True
            captured = message.get("hand")
            neutral_hand = list(captured[0]) if captured is not None else None
            neutral_roll = captured[2] if captured is not None else None
            commanded_target = home.copy()
            last_target_update = last_roll_update = None
            wrist_roll_command = wrist_roll_home
            target_gripper_pitch = home_pitch
            gripper_command = float(home_ctrl[gripper_id])
        elif command == "resume":
            paused = False
            last_target_update = last_roll_update = monotonic()

    def on_hand(position, closure, roll, pitch):
        nonlocal neutral_hand
        nonlocal commanded_target, last_target_update, gripper_command
        nonlocal neutral_roll, wrist_roll_command, last_roll_update
        nonlocal target_gripper_pitch, wrist_flex_command
        if pitch is not None:
            target_gripper_pitch = float(np.clip(
                HAND_PITCH_GAIN * pitch,
                -MAX_GRIPPER_PITCH_RAD, MAX_GRIPPER_PITCH_RAD,
            ))

        if position is not None:
            if neutral_hand is None:
                neutral_hand = list(position)
            # Acquire depth separately if the first palm view was edge-on.
            if neutral_hand[2] is None and position[2] is not None:
                neutral_hand[2] = position[2]
            target = map_hand_to_robot(position, commanded_target, neutral_hand, home)
            now = monotonic()
            if last_target_update is not None:
                delta = target - commanded_target
                distance = np.linalg.norm(delta)
                max_step = MAX_TARGET_SPEED_CM_S * min(now - last_target_update, 0.1)
                if distance > max_step > 0:
                    target = commanded_target + delta * (max_step / distance)
            commanded_target = target
            last_target_update = now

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

        if position is not None:
            desired, solved = solve_position_ik(
                model, data, site_id, joints, commanded_target / 100,
                target_gripper_pitch, wrist_roll_command)
            for actuator, angle in zip(actuators, desired):
                data.ctrl[actuator] = angle

        # Four-finger curl controls jaw closure.
        closure = float(np.clip(closure, 0.0, 1.0))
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
        commands = deque()

        def read_camera():
            for line in camera.stdout:
                message = json.loads(line)
                if isinstance(message, dict):
                    latest.clear()
                    commands.append(message)
                else:
                    latest.append(message)

        Thread(target=read_camera, daemon=True).start()
        try:
            while viewer.is_running() and camera.poll() is None:
                while commands:
                    on_command(commands.popleft())
                try:
                    position, closure, roll, pitch = latest.pop()
                except IndexError:
                    pass
                else:
                    if not paused:
                        on_hand(position, closure, roll, pitch)
                now = monotonic()
                if paused:
                    # Slew actuator targets back home instead of teleporting qpos.
                    max_step = 1.0 * min(now - last_step, 0.1)
                    data.ctrl[:] += np.clip(home_ctrl - data.ctrl, -max_step, max_step)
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


if __name__ == "__main__":
    main()
