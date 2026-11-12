import json
from math import acos, atan2, exp, hypot, radians, tan
from collections import deque
from pathlib import Path
import subprocess
import sys
from threading import Thread
from time import monotonic, sleep

import cv2
import mujoco
import mujoco.viewer
import numpy as np

import main as camera_feed


SCENE = Path(__file__).with_name("robotstudio_so101") / "scene.xml"
ARM_JOINTS = ("shoulder_pan", "shoulder_lift", "elbow_flex", "wrist_flex")
SITE = "gripperframe"
PITCH_IK_WEIGHT_M = 0.10


def gripper_pitch(data, site_id):
    """World up/down angle of the gripper's forward axis."""
    forward = data.site_xmat[site_id].reshape(3, 3)[:, 0]
    return atan2(forward[2], hypot(forward[0], forward[1]))


def solve_position_ik(model, sim_data, site_id, joints, target, pitch, roll, *,
                      position_priority=False, scratch=None):
    """Return joints and a borrowed scratch pose, overwritten on the next call."""
    work = mujoco.MjData(model) if scratch is None else scratch
    candidates = []
    for weight in ((PITCH_IK_WEIGHT_M, .03, .01, .001) if position_priority
                   else (PITCH_IK_WEIGHT_M,)):
        angles, work = _solve_pose_ik(model, sim_data, site_id, joints, target,
                                     pitch, roll, weight, work)
        error = np.linalg.norm(work.site_xpos[site_id] - target)
        tilt_error = abs(gripper_pitch(work, site_id) - pitch)
        # Snapshot poses: all solves share one MjData, so retaining work here
        # would make every candidate alias the final solve.
        candidates.append((error, tilt_error, work.qpos.copy(), angles))
        if len(candidates) == 1 and error <= .002:
            return angles, work
    limit = min(c[0] for c in candidates) + .002
    best = min((c for c in candidates if c[0] <= limit), key=lambda c: c[1])
    work.qpos[:] = best[2]
    mujoco.mj_forward(model, work)
    return best[3], work


def _solve_pose_ik(model, sim_data, site_id, joints, target, pitch, roll, weight, work):
    """Joint-limited weighted pose IK; retain the best feasible iterate."""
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


def fist_closed_fraction(world_hand):
    """Mean 3D PIP bend of the four fingers: straight=0, fist=1.

    Thumb position does not affect closure. Angles are independent of hand
    size, camera distance and palm orientation.
    """
    curls = []
    for mcp, pip, dip in ((5, 6, 7), (9, 10, 11), (13, 14, 15), (17, 18, 19)):
        a, b, c = world_hand[mcp], world_hand[pip], world_hand[dip]
        u = (b.x-a.x, b.y-a.y, b.z-a.z)
        v = (c.x-b.x, c.y-b.y, c.z-b.z)
        length = hypot(*u) * hypot(*v)
        if length < 1e-10:
            return None
        bend = acos(max(-1.0, min(1.0, sum(x*y for x, y in zip(u, v)) / length)))
        curls.append(max(0.0, min(1.0, (bend - radians(20)) / radians(65))))
    return sum(curls) / len(curls)


def palm_roll_rad(world_hand):
    """Twist around the palm's length, removing hand lean and pitch."""
    points = np.array([(p.x, p.y, p.z) for p in world_hand])
    longitudinal = points[[5, 9, 13, 17]].mean(axis=0) - points[0]
    length = np.linalg.norm(longitudinal)
    if length < .02:
        return None
    longitudinal /= length
    across = points[17] - points[5]
    across -= longitudinal * np.dot(across, longitudinal)
    if np.linalg.norm(across) < .025:
        return None
    # Project camera-right onto the plane normal to the palm's long axis.
    reference = np.array([1., 0., 0.]) - longitudinal * longitudinal[0]
    norm = np.linalg.norm(reference)
    if norm < .2:
        return None  # sideways palm: twist reference becomes ambiguous
    reference /= norm
    depth_axis = np.cross(longitudinal, reference)
    return float(np.arctan2(np.dot(across, depth_axis), np.dot(across, reference)))


PALM = (0, 5, 9, 13, 17)
SMOOTHING_SECONDS = 0.12


def palm_position_cm(hand, world_hand, width, height):
    """Return approximate camera-space (x, y, z), or None without depth."""
    depth = camera_feed.estimate_distance_cm(hand, world_hand, width, height)
    if depth is None:
        return None
    u = sum(hand[i].x for i in PALM) / len(PALM)
    v = sum(hand[i].y for i in PALM) / len(PALM)
    focal = width / (2 * tan(radians(camera_feed.HORIZONTAL_FOV_DEG / 2)))
    return ((u - 0.5) * width * depth / focal,
            (0.5 - v) * height * depth / focal, depth)


class HandTracker3D:
    def __init__(self):
        self.position_cm = None
        self.displacement_cm = None
        self.origin_cm = None
        self.last_timestamp = None

    def on_key(self, key):
        if key == ord("r"):
            self.origin_cm = self.position_cm

    def on_frame(self, frame, result, timestamp):
        height, width = frame.shape[:2]
        position = None
        if result.hand_landmarks and result.hand_world_landmarks:
            hand = result.hand_landmarks[0]
            position = palm_position_cm(
                hand, result.hand_world_landmarks[0], width, height)

        if position is not None:
            if self.position_cm is not None and self.last_timestamp is not None:
                dt = max(0, timestamp - self.last_timestamp)
                alpha = 1 - exp(-dt / SMOOTHING_SECONDS)
                position = tuple(old + alpha * (new - old)
                                 for old, new in zip(self.position_cm, position))
            if self.origin_cm is None:
                self.origin_cm = position
            self.displacement_cm = tuple(
                p - o for p, o in zip(position, self.origin_cm))
        else:
            self.displacement_cm = None
        self.position_cm = position
        self.last_timestamp = timestamp if position is not None else None


class HandGraph:
    """Orthographic 3D graph; only this synthetic canvas is displayed."""

    def __init__(self, tracker):
        self.tracker = tracker
        self.trail = deque(maxlen=180)
        self.span = 30.0

    def on_key(self, key):
        self.tracker.on_key(key)
        if key == ord("r"):
            self.trail.clear()
        elif key in (ord("+"), ord("=")):
            self.span = max(10, self.span / 1.25)
        elif key == ord("-"):
            self.span = min(500, self.span * 1.25)

    def on_frame(self, frame, result, timestamp):
        self.tracker.on_frame(frame, result, timestamp)
        canvas = np.full((760, 960, 3), (28, 24, 20), dtype=np.uint8)
        scale = 230 / self.span

        def project(point):
            x, y, z = point
            return (int(420 + scale * (0.866 * x + 0.5 * z)),
                    int(410 + scale * (0.25 * x - 0.866 * y - 0.433 * z)))

        def line(a, b, color, thickness=1):
            cv2.line(canvas, project(a), project(b), color, thickness, cv2.LINE_AA)

        def text(label, xy, color=(220, 220, 220), size=0.6):
            cv2.putText(canvas, label, xy, cv2.FONT_HERSHEY_SIMPLEX,
                        size, color, 1, cv2.LINE_AA)

        s = self.span
        height_color = (120, 230, 140)
        # A separate screen-space ruler makes height readable independently
        # of the perspective-induced vertical movement of X and Z.
        cv2.rectangle(canvas, (790, 125), (950, 655), (38, 35, 30), -1)
        text("Y / HEIGHT", (803, 155), height_color, 0.55)
        cv2.line(canvas, (825, 180), (825, 640), height_color, 2)
        for value in np.linspace(-s, s, 5):
            row = int(410 - value * scale)
            cv2.line(canvas, (817, row), (833, row), height_color, 2)
            text(f"{value:+.0f}", (840, row + 5), height_color, 0.45)
        text("cm from origin", (803, 675), height_color, 0.4)
        for value in np.linspace(-s, s, 7):
            line((-s, 0, value), (s, 0, value), (65, 55, 45))
            line((value, 0, -s), (value, 0, s), (65, 55, 45))
        for endpoint, label, color in [((s, 0, 0), "X right", (100, 130, 255)),
                                       ((0, s, 0), "Y up", (120, 230, 140)),
                                       ((0, 0, s), "Z away", (255, 180, 100))]:
            line(tuple(-v for v in endpoint), endpoint, color,
                 4 if label == "Y up" else 2)
            text(label, project(endpoint), color)
        cv2.circle(canvas, project((0, 0, 0)), 5, (255, 255, 255), -1)
        position = self.tracker.displacement_cm
        if position is not None:
            x, y, z = position
            ground = (x, 0, z)
            # Connect the palm to its footprint on the X/Z plane.
            line(ground, position, height_color, 3)
            cv2.circle(canvas, project(ground), 9, height_color, 2)
            px, py = project(position)
            text(f"Y {y:+.1f} cm", (px + 12, py - 12), height_color, 0.5)
            row = int(410 - max(-s, min(s, y)) * scale)
            cv2.line(canvas, (810, row), (838, row), height_color, 5)
            text(f"{y:+.1f} cm", (803, 610), height_color, 0.5)
            self.trail.append(position)
            for a, b in zip(self.trail, list(self.trail)[1:]):
                line(a, b, (140, 110, 60), 2)
            # World landmarks supply hand shape, while estimated camera depth
            # supplies translation. Center shape on the same palm reference.
            world = result.hand_world_landmarks[0]
            center = np.mean([(world[i].x, world[i].y, world[i].z)
                              for i in PALM], axis=0)
            points = [(np.array((p.x, p.y, p.z)) - center)
                      * (100, -100, 100) + position for p in world]
            for joints in camera_feed.FINGERS.values():
                for a, b in zip((0, *joints[:-1]), joints):
                    line(points[a], points[b], (230, 220, 100), 2)
            line(points[5], points[17], (230, 220, 100), 2)
            for p in points:
                cv2.circle(canvas, project(p), 3, (255, 245, 200), -1)
            cv2.circle(canvas, project(position), 7, (100, 230, 255), -1)
            x, y, z = position
            text(f"X {x:+.1f}   Y {y:+.1f}   Z {z:+.1f} cm", (30, 85))
        else:
            self.trail.clear()
            text("Tracking unavailable - show your palm to the camera", (30, 85))
        text("HAND / RELATIVE 3D POSITION", (30, 45), size=0.8)
        text(f"Axes: +/- {s:.0f} cm    |    Approximate webcam depth", (30, 690))
        text("r: reset origin    +/-: zoom    q: quit", (30, 725))
        return canvas


def load_recording(path):
    with open(path) as source:
        next(source)  # JSONL header
        rows = [json.loads(line) for line in source]
    return [(row["t"], row["displacement_cm"]) for row in rows]


class Playback:
    def __init__(self, samples):
        self.samples = samples
        self.index = -1

    def sample(self, elapsed):
        while self.index + 1 < len(self.samples) and self.samples[self.index + 1][0] <= elapsed:
            self.index += 1
        if self.index < 0:
            return None, 0
        timestamp, xyz = self.samples[self.index]
        return xyz, timestamp

FIST_FULL_CLOSE = 0.75  # tolerate under-estimated finger curl
FIST_FULL_OPEN = 0.10
GRIPPER_TRAVEL_SECONDS = 0.25
POSITION_GAIN = 2.0
MAX_SPEED_CM_S = 30.0
STALE_SECONDS = 0.3
LOW_CM = np.array([10.0, -25.0, 0.0])
HIGH_CM = np.array([40.0, 25.0, 42.0])


def gripper_target(closure, low, high):
    fraction = np.clip((closure - FIST_FULL_OPEN) /
                       (FIST_FULL_CLOSE - FIST_FULL_OPEN), 0, 1)
    return float(high - fraction * (high - low))


def advance_gripper(current, target, low, high, dt):
    step = (high - low) * max(0, min(dt, .1)) / GRIPPER_TRAVEL_SECONDS
    return float(current + np.clip(target - current, -step, step))


def map_displacement(displacement, home):
    """Hand (right, up, away) -> robot (extension, sideways, height)."""
    x, y, z = displacement
    return np.clip(np.asarray(home) + POSITION_GAIN * np.array([-z, -x, y]),
                   LOW_CM, HIGH_CM)


def advance_target(current, desired, dt):
    delta = desired - current
    distance = np.linalg.norm(delta)
    step = MAX_SPEED_CM_S * max(0.0, min(dt, 0.1))
    return current + delta * min(1.0, step / distance) if distance else current.copy()


class PalmTilt:
    """Signed wrist-to-knuckle tilt about screen X, relative to neutral."""

    def __init__(self):
        self.neutral = None
        self.filtered = None
        self.last_time = None

    def tracking_lost(self):
        self.last_time = None
        self.filtered = None

    def update(self, world, timestamp):
        direction = np.mean([(world[i].x, world[i].y, world[i].z)
                             for i in (5, 9, 13, 17)], axis=0)
        wrist = world[0]
        direction -= (wrist.x, wrist.y, wrist.z)
        # A sideways palm makes this projection ambiguous.
        if np.hypot(direction[1], direction[2]) < .02:
            self.tracking_lost()
            return None
        angle = float(np.arctan2(direction[2], -direction[1]))
        if self.neutral is None:
            self.neutral = angle
        relative = (angle - self.neutral + np.pi) % (2 * np.pi) - np.pi
        relative = float(np.clip(relative, -1.0, 1.0))
        dt = 0 if self.last_time is None else max(0, timestamp - self.last_time)
        if self.filtered is None:
            self.filtered = relative
        else:
            alpha = 1 - np.exp(-min(dt, .1) / .15)
            self.filtered += alpha * (relative - self.filtered)
        self.last_time = timestamp
        return self.filtered


class PalmRoll:
    """Calibrated wrist twist; unwrap before smoothing across +/- pi."""

    def __init__(self):
        self.neutral = self.previous = self.filtered = self.last_time = None
        self.unwrapped = 0.0

    def tracking_lost(self):
        self.last_time = None
        self.previous = None
        # Preserve the last command; motion while invisible is unknowable.
        if self.filtered is not None:
            self.unwrapped = self.filtered

    def update(self, world, timestamp):
        angle = palm_roll_rad(world)
        if angle is None:
            self.tracking_lost()
            return None
        if self.neutral is None:
            self.neutral = self.previous = angle
        if self.previous is None:
            self.previous = angle
        self.unwrapped += (angle - self.previous + np.pi) % (2 * np.pi) - np.pi
        self.unwrapped = float(np.clip(self.unwrapped, -2.0, 2.0))
        self.previous = angle
        dt = .02 if self.last_time is None else max(0, timestamp - self.last_time)
        self.last_time = timestamp
        if self.filtered is None:
            self.filtered = self.unwrapped
        else:
            self.filtered += (1 - np.exp(-min(dt, .1) / .10)) * (self.unwrapped - self.filtered)
        return self.filtered


def advance_orientation(current, relative, home, limits, dt):
    if relative is None:
        return current
    desired = float(np.clip(home + relative, *limits))
    step = 2.0 * max(0.0, min(dt, .1))
    return float(current + np.clip(desired - current, -step, step))


def track():

    tracker = HandTracker3D()
    graph = HandGraph(tracker)
    tilt = PalmTilt()
    twist = PalmRoll()

    def key(value):
        nonlocal tilt, twist
        graph.on_key(value)
        if value == ord("r"):
            tilt = PalmTilt()
            twist = PalmRoll()

    def frame(image, result, timestamp):
        canvas = graph.on_frame(image, result, timestamp)
        closure = pitch = hand_roll = None
        if result.hand_world_landmarks:
            world = result.hand_world_landmarks[0]
            closure = fist_closed_fraction(world)
            pitch = tilt.update(world, timestamp)
            hand_roll = twist.update(world, timestamp)
        else:
            tilt.tracking_lost()
            twist.tracking_lost()
        label = f"Tilt {np.degrees(pitch):+.0f} deg" if pitch is not None else "Tilt unavailable"
        cv2.putText(canvas, label + " | r: neutral tilt", (30, 115),
                    cv2.FONT_HERSHEY_SIMPLEX, .55, (220, 220, 220), 1)
        grip_label = (f"Grip command: {100 * np.clip((closure - FIST_FULL_OPEN) / (FIST_FULL_CLOSE - FIST_FULL_OPEN), 0, 1):.0f}%"
                      if closure is not None else "Grip unavailable")
        cv2.putText(canvas, grip_label, (30, 140), cv2.FONT_HERSHEY_SIMPLEX,
                    .55, (220, 220, 220), 1)
        roll_label = f"Rotation {np.degrees(hand_roll):+.0f} deg" if hand_roll is not None else "Rotation unavailable"
        cv2.putText(canvas, roll_label, (30, 165), cv2.FONT_HERSHEY_SIMPLEX,
                    .55, (220, 220, 220), 1)
        print(json.dumps([tracker.displacement_cm, timestamp, closure, pitch, hand_roll]), flush=True)
        return canvas

    camera_feed.open_feed(on_frame=frame, on_key=key,
                          draw_landmarks=False, window_name="Hand - relative 3D space")


def main(replay=None):
    playback = Playback(load_recording(replay)) if replay else None

    model = mujoco.MjModel.from_xml_path(str(SCENE))
    data = mujoco.MjData(model)
    ik_scratch = mujoco.MjData(model)
    for name, angle in (("shoulder_lift", -0.7), ("elbow_flex", 0.5)):
        data.qpos[model.joint(name).qposadr[0]] = angle
        data.ctrl[model.actuator(name).id] = angle
    gripper = model.actuator("gripper").id
    data.ctrl[gripper] = model.actuator_ctrlrange[gripper, 1]
    mujoco.mj_forward(model, data)
    site = model.site(SITE).id
    joints = [model.joint(name) for name in ARM_JOINTS]
    actuators = [model.actuator(name).id for name in ARM_JOINTS]
    home = data.site_xpos[site].copy() * 100
    commanded = home.copy()
    pitch = gripper_pitch(data, site)
    home_pitch = pitch
    roll = float(data.qpos[model.joint("wrist_roll").qposadr[0]])
    home_roll = roll
    roll_actuator = model.actuator("wrist_roll").id
    latest = deque(maxlen=1)

    with mujoco.viewer.launch_passive(model, data) as viewer:
        camera = None if playback else subprocess.Popen(
            [sys.executable, str(Path(__file__).resolve()), "--track"],
            stdout=subprocess.PIPE, text=True, bufsize=1)

        def read_camera():
            for line in camera.stdout:
                latest.append(json.loads(line))

        reader = Thread(target=read_camera, daemon=True)
        if camera is not None:
            reader.start()
        last_step = monotonic()
        started = last_step
        sample = (None, 0, None, None, None)
        try:
            while viewer.is_running() and (camera is None or camera.poll() is None):
                now = monotonic()
                dt = now - last_step
                if latest:
                    sample = latest.pop()
                if playback:
                    displacement, recorded_time = playback.sample(now - started)
                    sample = (displacement, started + recorded_time, None, None, None)
                displacement, timestamp, closure, hand_pitch, hand_roll = sample
                if closure is not None and 0 <= now - timestamp <= STALE_SECONDS:
                    low, high = model.actuator_ctrlrange[gripper]
                    requested = gripper_target(closure, low, high)
                    data.ctrl[gripper] = advance_gripper(
                        data.ctrl[gripper], requested, low, high, dt)
                if (displacement is not None or hand_pitch is not None or hand_roll is not None) and 0 <= now - timestamp <= STALE_SECONDS:
                    pitch = advance_orientation(pitch, hand_pitch, home_pitch, (-1.4, 1.4), dt)
                    roll = advance_orientation(roll, hand_roll, home_roll,
                                               model.actuator_ctrlrange[roll_actuator], dt)
                    data.ctrl[roll_actuator] = roll
                    if displacement is not None:
                        target = map_displacement(displacement, home)
                        commanded = advance_target(commanded, target, dt)
                    desired, _ = solve_position_ik(
                        model, data, site, joints, commanded / 100, pitch, roll,
                        position_priority=True, scratch=ik_scratch)
                    for actuator, angle in zip(actuators, desired):
                        data.ctrl[actuator] = angle
                # Missing/stale tracking holds the last actuator targets.
                steps = min(20, max(1, round(dt / model.opt.timestep)))
                for _ in range(steps):
                    mujoco.mj_step(model, data)
                last_step = now
                viewer.sync()
                sleep(0.01)
        finally:
            if camera is not None:
                camera.terminate()
                camera.wait()
                reader.join()
                camera.stdout.close()


if __name__ == "__main__":
    if "--track" in sys.argv:
        track()
    else:
        import argparse
        parser = argparse.ArgumentParser(description="Control the simulated arm with live or recorded hand motion")
        parser.add_argument("--replay", metavar="FILE", help="play a hand JSONL recording without a camera")
        args = parser.parse_args()
        main(replay=args.replay)
