import json
import os
from math import acos, atan2, exp, hypot, radians, tan
from collections import deque
from pathlib import Path
import subprocess
import sys
from threading import Event, Thread
from time import monotonic, sleep

import cv2
import numpy as np

import main as camera_feed
from robot_adapter import RobotAdapter, RobotCommand
from fist_guard import FistGuard, TiltGate
from session_log import NullLog, SessionLog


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
    if dt is None:
        return float(np.clip(target, low, high))
    step = (high - low) * max(0, min(dt, .1)) / GRIPPER_TRAVEL_SECONDS
    return float(current + np.clip(target - current, -step, step))


def map_displacement(displacement, home, height_gain=POSITION_GAIN):
    """Hand (right, up, away) -> robot (extension, sideways, height).

    height_gain is a number, or (down, up) gains so hand-up and hand-down can use different
    scales (the reachable height range is rarely symmetric about the home pose)."""
    x, y, z = displacement
    gain = height_gain if np.isscalar(height_gain) else height_gain[1 if y >= 0 else 0]
    return np.clip(np.asarray(home) + np.array([-z * POSITION_GAIN, -x * POSITION_GAIN, y * gain]),
                   LOW_CM, HIGH_CM)


def advance_target(current, desired, dt):
    if dt is None:
        return desired
    delta = desired - current
    distance = np.linalg.norm(delta)
    step = MAX_SPEED_CM_S * max(0.0, min(dt, 0.1))
    return current + delta * min(1.0, step / distance) if distance else current.copy()


class PalmTilt:
    """Palm elevation relative to neutral, independent of screen-space lean."""

    def __init__(self):
        self.neutral = None
        self.image_axis = None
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
        length = np.linalg.norm(direction)
        if not np.isfinite(direction).all() or length < .02:
            self.tracking_lost()
            return None
        planar = direction[:2]
        planar_length = np.linalg.norm(planar)
        # Near the camera axis the projected heading is mostly noise. Keep
        # the last reliable heading there, retaining its SIGN when crossing
        # the camera axis instead of folding pitch back at +/- 90 degrees.
        if self.image_axis is None:
            self.image_axis = (planar / planar_length if planar_length > .5 * length
                               else np.array([0., -1.]))
        elif planar_length > .5 * length:
            heading = planar / planar_length
            if np.dot(heading, self.image_axis) < 0:
                heading = -heading
            self.image_axis = heading
        angle = float(np.arctan2(direction[2], np.dot(planar, self.image_axis)))
        if self.neutral is None:
            self.neutral = angle
        relative = (angle - self.neutral + np.pi) % (2 * np.pi) - np.pi
        relative = float(np.clip(relative, -1.4, 1.4))
        dt = 0 if self.last_time is None else max(0, timestamp - self.last_time)
        if self.filtered is None:
            self.filtered = relative
        else:
            # Quiet near rest; reduce lag as the intentional movement grows.
            error = relative - self.filtered
            tau = .12 - .08 * min(1.0, abs(error) / radians(20))
            alpha = 1 - np.exp(-min(dt, .1) / tau)
            self.filtered += alpha * error
        self.last_time = timestamp
        return self.filtered


class ImageTilt:
    """Elevation of the palm's long axis above the horizon in the IMAGE plane.

    Fingers up = +90 deg, fingers sideways (either way) = 0, fingers down = -90. Uses the 2D
    landmarks, which the camera measures far better than the world-landmark depth axis.
    Reported relative to a neutral pose (first frame or the r key), smoothed like PalmTilt.
    """
    MIN_LENGTH = .04          # of image height: shorter means the palm points at the camera

    def __init__(self):
        self.neutral = self.filtered = self.last_time = None

    def tracking_lost(self):
        self.last_time = None
        self.filtered = None

    def update(self, hand, width, height, timestamp):
        points = [(hand[i].x * width, hand[i].y * height) for i in (5, 9, 13, 17)]
        mx = sum(p[0] for p in points) / 4 - hand[0].x * width
        my = sum(p[1] for p in points) / 4 - hand[0].y * height
        if not np.isfinite([mx, my]).all() or hypot(mx, my) < self.MIN_LENGTH * height:
            self.tracking_lost()
            return None
        elevation = float(np.arctan2(-my, abs(mx)))        # image y points down
        if self.neutral is None:
            self.neutral = elevation
        relative = float(np.clip(elevation - self.neutral, -1.4, 1.4))
        dt = 0 if self.last_time is None else max(0, timestamp - self.last_time)
        if self.filtered is None:
            self.filtered = relative
        else:
            error = relative - self.filtered
            tau = .12 - .08 * min(1.0, abs(error) / radians(20))
            self.filtered += (1 - np.exp(-min(dt, .1) / tau)) * error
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
    if dt is None:
        return desired
    step = 2.0 * max(0.0, min(dt, .1))
    return float(current + np.clip(desired - current, -step, step))


def track():

    tracker = HandTracker3D()
    graph = HandGraph(tracker)
    tilt = ImageTilt()
    twist = PalmRoll()

    def key(value):
        nonlocal tilt, twist
        graph.on_key(value)
        if value == ord("q"):
            # Stop reusing the last hand target while the camera shuts down.
            print(json.dumps([None, 0, None, None, None]), flush=True)
        if value == ord("r"):
            tilt = ImageTilt()
            twist = PalmRoll()

    def frame(image, result, timestamp):
        canvas = graph.on_frame(image, result, timestamp)
        closure = pitch = hand_roll = None
        if result.hand_world_landmarks:
            world = result.hand_world_landmarks[0]
            closure = fist_closed_fraction(world)
            pitch = tilt.update(result.hand_landmarks[0], image.shape[1], image.shape[0], timestamp)
            hand_roll = twist.update(world, timestamp)
        else:
            tilt.tracking_lost()
            twist.tracking_lost()
        label = f"Tilt {np.degrees(pitch):+.0f} deg" if pitch is not None else "Tilt unavailable"
        cv2.putText(canvas, label + " | r: neutral tilt (fingers up = up)", (30, 115),
                    cv2.FONT_HERSHEY_SIMPLEX, .55, (220, 220, 220), 1)
        grip_label = (f"Grip command: {100 * np.clip((closure - FIST_FULL_OPEN) / (FIST_FULL_CLOSE - FIST_FULL_OPEN), 0, 1):.0f}%"
                      if closure is not None else "Grip unavailable")
        cv2.putText(canvas, grip_label, (30, 140), cv2.FONT_HERSHEY_SIMPLEX,
                    .55, (220, 220, 220), 1)
        roll_label = f"Rotation {np.degrees(hand_roll):+.0f} deg" if hand_roll is not None else "Rotation unavailable"
        cv2.putText(canvas, roll_label, (30, 165), cv2.FONT_HERSHEY_SIMPLEX,
                    .55, (220, 220, 220), 1)
        raw = None
        if result.hand_landmarks and os.environ.get("SO101_RECORD", "1") != "0":
            raw = {"size": [image.shape[1], image.shape[0]],
                   "lm": [[round(p.x, 4), round(p.y, 4)] for p in result.hand_landmarks[0]],
                   "wl": [[round(p.x, 4), round(p.y, 4), round(p.z, 4)]
                          for p in result.hand_world_landmarks[0]]}
        print(json.dumps([tracker.displacement_cm, timestamp, closure, pitch, hand_roll, raw]), flush=True)
        return canvas

    camera_feed.open_feed(on_frame=frame, on_key=key,
                          draw_landmarks=False, window_name="Hand - relative 3D space")


def main(replay=None, robot: RobotAdapter = None, record=True, rows=None):
    if robot is None:
        from so101_adapter import create_robot
        robot = create_robot()
    playback = Playback(load_recording(replay)) if replay else None
    log = SessionLog() if record and not playback and os.environ.get("SO101_RECORD", "1") != "0" \
        else NullLog()
    if log.path:
        print(f"Recording session to {log.path}", flush=True)
    last_logged_cmd = last_telemetry = 0.
    camera = reader = None
    source_done = Event()
    latest = deque(maxlen=1)
    fist_guard = FistGuard()
    tilt_gate = TiltGate()
    try:
        robot.connect()
        x, y, z, home_pitch, home_roll = robot.home()
        home = np.array([x, y, z]) * 100
        commanded = home.copy()
        pitch, roll = home_pitch, home_roll
        gripper = robot.gripper_position() if hasattr(robot, "gripper_position") else 1.0
        if rows is not None:
            # Tests and tools can feed rows [displacement, timestamp, closure, pitch, roll]
            # (timestamps on time.monotonic()) instead of running the camera process.
            def read_rows():
                for row in rows:
                    log.write("hand", row=row[:5], raw=None)
                    latest.append(row[:5])
                source_done.set()

            reader = Thread(target=read_rows, daemon=True)
            reader.start()
        elif playback is None:
            camera = subprocess.Popen(
                [sys.executable, str(Path(__file__).resolve()), "--track"],
                stdout=subprocess.PIPE, text=True, bufsize=1)

            def read_camera():
                for line in camera.stdout:
                    row = json.loads(line)
                    log.write("hand", row=row[:5], raw=row[5] if len(row) > 5 else None)
                    latest.append(row[:5])

            reader = Thread(target=read_camera, daemon=True)
            reader.start()
        started = last_step = monotonic()
        sample = (None, 0, None, None, None)
        while robot.running() and (camera is None or camera.poll() is None) and not (
                rows is not None and source_done.is_set() and not latest):
            now = monotonic()
            dt = now - last_step
            if latest:
                sample = latest.pop()
            if playback:
                if not playback.samples or now - started > playback.samples[-1][0] + STALE_SECONDS:
                    break
                displacement, recorded_time = playback.sample(now - started)
                sample = (displacement, started + recorded_time, None, None, None)
            displacement, timestamp, closure, hand_pitch, hand_roll = sample
            fresh = 0 <= now - timestamp <= STALE_SECONDS
            if fresh:
                # Closing the hand deforms the landmarks that position/tilt/roll come from;
                # hold the pre-fist pose while the fist forms so only the gripper responds.
                displacement, hand_pitch, hand_roll = fist_guard.update(
                    timestamp, closure, (displacement, hand_pitch, hand_roll))
                if displacement is not None:
                    displacement = tuple(displacement)
                # In a fist the landmark geometry is invalid, so hold the pre-fist tilt.
                hand_pitch = tilt_gate.update(timestamp, closure, hand_pitch)
            if fresh and any(v is not None for v in (displacement, closure, hand_pitch, hand_roll)):
                ramp_dt = None if getattr(robot, 'direct_targets', False) else dt
                if closure is not None:
                    gripper = advance_gripper(gripper, gripper_target(closure, 0, 1), 0, 1, ramp_dt)
                relative_pitch = (None if hand_pitch is None else hand_pitch
                                  * getattr(robot, "pitch_direction", 1.0)
                                  * getattr(robot, "pitch_gain", 1.0))
                pitch = advance_orientation(pitch, relative_pitch, home_pitch, (-1.4, 1.4), ramp_dt)
                relative_roll = (None if hand_roll is None else
                                 hand_roll * getattr(robot, "wrist_roll_direction", 1.0))
                roll = advance_orientation(roll, relative_roll, home_roll, (-2.0, 2.0), ramp_dt)
                if displacement is not None:
                    commanded = advance_target(commanded, map_displacement(
                        displacement, home, getattr(robot, "height_gains", None)
                        or getattr(robot, "height_gain", POSITION_GAIN)), ramp_dt)
                robot.send(RobotCommand(tuple(commanded / 100), pitch, roll, gripper, timestamp))
                if timestamp != last_logged_cmd:
                    last_logged_cmd = timestamp
                    log.write("cmd", ts=timestamp, pos=commanded / 100, pitch=pitch, roll=roll,
                              grip=gripper, hand_pitch=hand_pitch, rel_pitch=relative_pitch,
                              closure=closure, guard_frozen=fist_guard.frozen)
            # No new commands on tracking loss; backend holds targets/watchdog stops hardware.
            robot.update(dt)
            if now - last_telemetry >= .05 and hasattr(robot, "telemetry"):
                last_telemetry = now
                log.write("robot", **robot.telemetry())
            last_step = now
            sleep(.01)
        # The live tracker exits successfully when q closes its window.
        if camera is not None and camera.poll() == 0 and robot.running():
            return_home = getattr(robot, "return_to_saved_home", None)
            if return_home is not None:
                return_home()
    except BaseException as error:
        log.write("error", msg=repr(error))
        raise
    finally:
        log.write("end")
        log.close()
        try:
            robot.close()
        finally:
            if camera is not None:
                if camera.poll() is None:
                    camera.terminate()
                try:
                    camera.wait(timeout=3)
                except subprocess.TimeoutExpired:
                    camera.kill()
                    camera.wait()
                if reader is not None:
                    reader.join(timeout=3)
                camera.stdout.close()


if __name__ == "__main__":
    if "--track" in sys.argv:
        track()
    else:
        import argparse
        parser = argparse.ArgumentParser(description="Control the SO-101 with live or recorded hand motion")
        parser.add_argument("--replay", metavar="FILE", help="play a hand JSONL recording without a camera")
        parser.add_argument("--adapter", help="custom zero-argument factory as module:factory")
        args = parser.parse_args()
        robot = None
        if args.adapter:
            from importlib import import_module
            module, factory = args.adapter.split(":", 1)
            robot = getattr(import_module(module), factory)()
        main(replay=args.replay, robot=robot)
