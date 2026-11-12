from math import exp, radians, tan

from collections import deque

import cv2
import numpy as np

import main


PALM = (0, 5, 9, 13, 17)
SMOOTHING_SECONDS = 0.12


def palm_position_cm(hand, world_hand, width, height):
    """Return approximate camera-space (x, y, z), or None without depth."""
    depth = main.estimate_distance_cm(hand, world_hand, width, height)
    if depth is None:
        return None
    u = sum(hand[i].x for i in PALM) / len(PALM)
    v = sum(hand[i].y for i in PALM) / len(PALM)
    focal = width / (2 * tan(radians(main.HORIZONTAL_FOV_DEG / 2)))
    return ((u - 0.5) * width * depth / focal,
            (0.5 - v) * height * depth / focal, depth)


class HandTracker3D:
    """Frame callback exposing position_cm and displacement_cm.

    on_position receives (position_cm, displacement_cm, timestamp) each frame.
    Both positions are None when tracking or depth is unavailable. The origin
    survives tracking loss; smoothing restarts on reacquisition.
    """

    def __init__(self, on_position=None):
        self.on_position = on_position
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
        if self.on_position is not None:
            self.on_position(self.position_cm, self.displacement_cm, timestamp)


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
            for joints in main.FINGERS.values():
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


def open_feed(camera_index=0, on_position=None):
    tracker = HandTracker3D(on_position)
    graph = HandGraph(tracker)
    main.open_feed(camera_index=camera_index, on_frame=graph.on_frame,
                   on_key=graph.on_key, draw_landmarks=False,
                   window_name="Hand - relative 3D space")


if __name__ == "__main__":
    import argparse
    from hand_recording import Recorder

    parser = argparse.ArgumentParser(description="3D hand graph and motion recording")
    parser.add_argument("--record", metavar="FILE", help="save coordinates to a new JSONL file")
    args = parser.parse_args()
    recorder = Recorder(args.record) if args.record else None
    if recorder:
        print(f"Recording to {args.record}. Press q in the graph to finish.")
    try:
        open_feed(on_position=recorder.write if recorder else None)
    finally:
        if recorder:
            recorder.close()
            print(f"Saved {recorder.count} frames to {args.record}")
