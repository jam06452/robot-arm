from math import atan2, hypot, pi, radians, tan
from pathlib import Path
from ssl import create_default_context
from time import monotonic_ns
from urllib.request import urlopen

import certifi
import cv2
import mediapipe as mp


FINGERS = {"thumb": (1, 2, 3, 4), "index": (5, 6, 7, 8),
           "middle": (9, 10, 11, 12), "ring": (13, 14, 15, 16),
           "pinky": (17, 18, 19, 20)}
HORIZONTAL_FOV_DEG = 60.0
PALM_WIDTH_CM = 8.0
DISTANCE_SCALE = 0.5
FILTER_MIN_CUTOFF_HZ = 1.0
POSITION_FILTER_BETA = 5.0
PINCH_FILTER_BETA = 0.5
PINCH_CONTACT_RATIO = 0.55


class OneEuroFilter:
    """Smooth a scalar while allowing faster changes to pass through."""

    def __init__(self, min_cutoff=1.0, beta=0.0, derivative_cutoff=1.0):
        self.min_cutoff = min_cutoff
        self.beta = beta
        self.derivative_cutoff = derivative_cutoff
        self.reset()

    def reset(self):
        self.previous_time = None
        self.previous_value = None
        self.filtered_value = None
        self.filtered_derivative = 0.0

    @staticmethod
    def alpha(cutoff, dt):
        return (2 * pi * cutoff * dt) / (1 + 2 * pi * cutoff * dt)

    def __call__(self, value, timestamp):
        if self.previous_time is None:
            self.previous_time = timestamp
            self.previous_value = value
            self.filtered_value = value
            return value

        dt = timestamp - self.previous_time
        if dt <= 0:
            return self.filtered_value
        derivative = (value - self.previous_value) / dt
        derivative_alpha = self.alpha(self.derivative_cutoff, dt)
        self.filtered_derivative += derivative_alpha * (
            derivative - self.filtered_derivative)
        cutoff = self.min_cutoff + self.beta * abs(self.filtered_derivative)
        value_alpha = self.alpha(cutoff, dt)
        self.filtered_value += value_alpha * (value - self.filtered_value)
        self.previous_value = value
        self.previous_time = timestamp
        return self.filtered_value


def hand_controls(hand, world_hand, width, height):
    """Palm centre as screen X/Y offsets, plus optional depth in metres.

    Screen offsets are independent of depth, so a bad depth estimate cannot
    move the sideways or height controls.
    """
    centre_x = (hand[5].x + hand[17].x) / 2 - 0.5
    centre_y = 0.5 - (hand[5].y + hand[17].y) / 2
    focal = width / (2 * tan(radians(HORIZONTAL_FOV_DEG / 2)))
    palm_px = hypot((hand[5].x - hand[17].x) * width,
                    (hand[5].y - hand[17].y) * height)
    if palm_px < 8:
        return (centre_x, centre_y, None)
    across = world_hand[5], world_hand[17]
    dx = across[0].x - across[1].x
    dy = across[0].y - across[1].y
    dz = across[0].z - across[1].z
    world_width = hypot(hypot(dx, dy), dz)
    facing = hypot(dx, dy) / max(world_width, 1e-6)
    if facing < 0.35:
        return (centre_x, centre_y, None)
    depth = (PALM_WIDTH_CM / 100) * focal * facing / palm_px * DISTANCE_SCALE
    return (centre_x, centre_y, depth)


def pinch_ratios(hand, world_hand):
    """Fingertip gaps in image and 3D coordinates, each relative to palm width."""
    def image_distance(a, b):
        return hypot(a.x - b.x, a.y - b.y)

    def world_distance(a, b):
        return hypot(hypot(a.x - b.x, a.y - b.y), a.z - b.z)

    image_gap = image_distance(hand[4], hand[8]) / max(
        image_distance(hand[5], hand[17]), 1e-6)
    world_gap = world_distance(world_hand[4], world_hand[8]) / max(
        world_distance(world_hand[5], world_hand[17]), 1e-6)
    return image_gap, world_gap


def corrected_pinch_ratio(image_gap, world_gap, contact_world_gap=None):
    """Make a measured fingertip contact count as full closure."""
    if contact_world_gap is not None:
        world_gap = max(0.0, world_gap - contact_world_gap + PINCH_CONTACT_RATIO)
    return min(image_gap, world_gap)


def palm_roll_rad(world_hand):
    """Twist of the 3D index-to-pinky knuckle bar toward/away from camera."""
    dx = world_hand[17].x - world_hand[5].x
    dz = world_hand[17].z - world_hand[5].z
    if hypot(dx, dz) < 0.025:
        return None
    return atan2(dz, dx)


def fingertip_pitch_rad(hand, width, height):
    """Visible up/down direction from the yellow knuckle bar to fingertip."""
    bar_dx = (hand[17].x - hand[5].x) * width
    bar_dy = (hand[17].y - hand[5].y) * height
    bar_length = hypot(bar_dx, bar_dy)
    if bar_length < 25:
        return None
    mid_x = (hand[5].x + hand[17].x) / 2
    mid_y = (hand[5].y + hand[17].y) / 2
    tip_dx = (hand[12].x - mid_x) * width
    tip_dy = (mid_y - hand[12].y) * height
    if hypot(tip_dx, tip_dy) < 25:
        return None
    return atan2(tip_dy, max(abs(tip_dx), 0.5 * bar_length))


def open_feed(camera_index=0, on_hand=None):
    weights = Path(__file__).with_name("hand_landmarker.task")
    if not weights.exists():
        url = (
            "https://storage.googleapis.com/mediapipe-models/hand_landmarker/"
            "hand_landmarker/float16/latest/hand_landmarker.task"
        )
        with urlopen(url, context=create_default_context(cafile=certifi.where())) as source:
            weights.write_bytes(source.read())
    options = mp.tasks.vision.HandLandmarkerOptions(
        base_options=mp.tasks.BaseOptions(model_asset_path=str(weights)),
        running_mode=mp.tasks.vision.RunningMode.VIDEO,
        num_hands=1,
    )
    camera = cv2.VideoCapture(camera_index, cv2.CAP_AVFOUNDATION)
    camera.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
    camera.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
    position_filters = [OneEuroFilter(FILTER_MIN_CUTOFF_HZ, POSITION_FILTER_BETA)
                        for _ in range(2)]
    pinch_filter = OneEuroFilter(FILTER_MIN_CUTOFF_HZ, PINCH_FILTER_BETA)
    contact_world_gap = None
    try:
        with mp.tasks.vision.HandLandmarker.create_from_options(options) as model:
            while True:
                _, frame = camera.read()
                height, width = frame.shape[:2]
                rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
                timestamp_ns = monotonic_ns()
                result = model.detect_for_video(image, timestamp_ns // 1_000_000)
                timestamp = timestamp_ns / 1_000_000_000

                if not result.hand_landmarks:
                    for position_filter in position_filters:
                        position_filter.reset()
                    pinch_filter.reset()

                for hand, world_hand in zip(result.hand_landmarks,
                                            result.hand_world_landmarks):
                    points = [(int(p.x * width), int(p.y * height)) for p in hand]
                    screen_x, screen_y, depth = hand_controls(
                        hand, world_hand, width, height)
                    position = (
                        position_filters[0](screen_x, timestamp),
                        position_filters[1](screen_y, timestamp), depth,
                    )
                    image_gap, world_gap = pinch_ratios(hand, world_hand)
                    # A side-on palm has a tiny projected width, making the
                    # image ratio unusable. The 3D ratio remains meaningful.
                    pinch = pinch_filter(corrected_pinch_ratio(
                        image_gap, world_gap, contact_world_gap), timestamp)
                    roll = palm_roll_rad(world_hand)
                    pitch = fingertip_pitch_rad(hand, width, height)
                    if on_hand is not None:
                        on_hand(position, pinch, roll, pitch)
                    for joints in FINGERS.values():
                        for start, end in zip((0, *joints[:-1]), joints):
                            cv2.line(frame, points[start], points[end], (0, 255, 0), 2)
                    cv2.line(frame, points[5], points[17], (0, 255, 255), 2)
                    for point in points:
                        cv2.circle(frame, point, 3, (0, 0, 255), -1)
                    label = (f"~{depth * 100:.0f} cm" if depth is not None
                             else "Depth unavailable; X/Y active")
                    cv2.putText(frame, label, (20, 40),
                                cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)
                    cv2.putText(
                        frame,
                        f"Pinch: {pinch:.2f}  image: {image_gap:.2f}  3D: {world_gap:.2f}",
                        (20, 78), cv2.FONT_HERSHEY_SIMPLEX, 0.65,
                        (0, 255, 0), 2,
                    )
                    calibration_label = (
                        f"Contact 3D: {contact_world_gap:.2f}  (c to recalibrate)"
                        if contact_world_gap is not None
                        else "Touch tips + press c to calibrate contact"
                    )
                    cv2.putText(
                        frame, calibration_label,
                        (20, 110), cv2.FONT_HERSHEY_SIMPLEX, 0.55,
                        (0, 255, 0), 2,
                    )
                    cv2.putText(
                        frame,
                        f"Palm roll: {roll * 180 / pi:.0f} deg" if roll is not None
                        else "Palm roll: unavailable",
                        (20, 140), cv2.FONT_HERSHEY_SIMPLEX, 0.55,
                        (0, 255, 0), 2,
                    )
                    cv2.putText(
                        frame,
                        f"Fingertips: {pitch * 180 / pi:.0f} deg" if pitch is not None
                        else "Fingertips: unavailable",
                        (20, 170), cv2.FONT_HERSHEY_SIMPLEX, 0.55,
                        (0, 255, 0), 2,
                    )
                cv2.imshow("Hand tracker", frame)
                key = cv2.waitKey(1) & 0xFF
                if key == ord("c") and result.hand_landmarks:
                    contact_world_gap = world_gap
                    pinch_filter.reset()
                if key == ord("q"):
                    break

    finally:
        camera.release()
        cv2.destroyAllWindows()

def print_readings(position, pinch, roll, pitch):
    """Print the same readings passed to an on_hand callback."""
    print(f"screen_xy_depth_m={position} pinch_ratio={pinch:.3f} "
          f"palm_roll_rad={roll} fingertip_pitch_rad={pitch}", flush=True)


if __name__ == "__main__":
    open_feed(on_hand=print_readings)
