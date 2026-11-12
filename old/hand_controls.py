from math import acos, atan2, hypot, pi, radians

import cv2

from main import estimate_distance_cm, open_feed as open_tracking_feed


WORKSPACE_MARGIN = 0.18
FILTER_MIN_CUTOFF_HZ = 1.0
POSITION_FILTER_BETA = 5.0
FIST_FILTER_BETA = 0.5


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
    """Wrist as screen X/Y offsets, plus optional depth in centimetres.

    Screen offsets are independent of depth, so a bad depth estimate cannot
    move the sideways or height controls.
    """
    centre_x = hand[0].x - 0.5
    centre_y = 0.5 - hand[0].y
    return centre_x, centre_y, estimate_distance_cm(hand, world_hand, width, height)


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
    """Twist of the 3D index-to-pinky knuckle bar toward/away from camera."""
    dx = world_hand[17].x - world_hand[5].x
    dz = world_hand[17].z - world_hand[5].z
    if hypot(dx, dz) < 0.025:
        return None
    return atan2(dz, dx)


def hand_pitch_rad(world_hand):
    """Elevation of wrist-to-knuckle direction, independent of finger curl.

    MediaPipe world Y increases downward. Use metric XYZ to avoid image
    aspect distortion and foreshortening; positive elevation means up.
    """
    wrist = world_hand[0]
    knuckles = [world_hand[i] for i in (5, 9, 13, 17)]
    dx = sum(p.x for p in knuckles) / 4 - wrist.x
    dy = sum(p.y for p in knuckles) / 4 - wrist.y
    dz = sum(p.z for p in knuckles) / 4 - wrist.z
    if hypot(dx, dy, dz) < 0.015:
        return None
    return atan2(-dy, hypot(dx, dz))


def open_feed(camera_index=0, on_hand=None, on_command=None):
    """Open tracking with processed readings and rehome/resume controls."""
    position_filters = [OneEuroFilter(FILTER_MIN_CUTOFF_HZ, POSITION_FILTER_BETA)
                        for _ in range(3)]
    pitch_filter = OneEuroFilter(1.5, 1.0)
    fist_filter = OneEuroFilter(FILTER_MIN_CUTOFF_HZ, FIST_FILTER_BETA)
    paused = False
    latest_hand = None
    button_bounds = (0, 0, 0, 0)

    def toggle_home():
        nonlocal paused
        paused = not paused
        for filter_ in (*position_filters, fist_filter, pitch_filter):
            filter_.reset()
        if on_command is not None:
            on_command({"command": "rehome" if paused else "resume",
                        "hand": latest_hand})

    def on_mouse(event, x, y, flags, param):
        left, top, right, bottom = button_bounds
        if event == cv2.EVENT_LBUTTONUP and left <= x <= right and top <= y <= bottom:
            toggle_home()

    def process_frame(frame, result, timestamp):
        nonlocal latest_hand, button_bounds
        height, width = frame.shape[:2]
        margin = WORKSPACE_MARGIN
        cv2.rectangle(frame, (int(width * margin), int(height * margin)),
                      (int(width * (1-margin)), int(height * (1-margin))),
                      (255, 180, 0), 2)
        latest_hand = None
        if not result.hand_landmarks:
            for position_filter in position_filters:
                position_filter.reset()
            fist_filter.reset()
            pitch_filter.reset()

        for hand, world_hand in zip(result.hand_landmarks,
                                    result.hand_world_landmarks):
            screen_x, screen_y, depth = hand_controls(
                hand, world_hand, width, height)
            position = (
                position_filters[0](screen_x, timestamp),
                position_filters[1](screen_y, timestamp),
                position_filters[2](depth, timestamp) if depth is not None else None,
            )
            closure = fist_closed_fraction(world_hand)
            if closure is None:
                continue
            closure = fist_filter(closure, timestamp)
            roll = palm_roll_rad(world_hand)
            pitch = hand_pitch_rad(world_hand)
            if pitch is not None:
                pitch = pitch_filter(pitch, timestamp)
            if all(0.03 < p.x < 0.97 and 0.03 < p.y < 0.97 for p in hand):
                latest_hand = [position, closure, roll, pitch]
                if not paused and on_hand is not None:
                    on_hand(position, closure, roll, pitch)
            cv2.putText(
                frame,
                f"Gripper closure: {closure:.0%} (fist closes)",
                (20, 78), cv2.FONT_HERSHEY_SIMPLEX, 0.65,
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
                f"Hand tilt: {pitch * 180 / pi:.0f} deg" if pitch is not None
                else "Hand tilt: unavailable",
                (20, 170), cv2.FONT_HERSHEY_SIMPLEX, 0.55,
                (0, 255, 0), 2,
            )
        button_bounds = (width - 190, height - 48, width - 10, height - 10)
        left, top, right, bottom = button_bounds
        cv2.rectangle(frame, (left, top), (right, bottom), (70, 70, 70), -1)
        cv2.putText(frame, "Resume [r]" if paused else "Rehome [r]",
                    (left + 12, bottom - 12), cv2.FONT_HERSHEY_SIMPLEX,
                    0.65, (255, 255, 255), 2)

    def on_key(key):
        if key == ord("r"):
            toggle_home()

    open_tracking_feed(camera_index, on_frame=process_frame,
                       on_mouse=on_mouse, on_key=on_key)


def print_readings(position, closure, roll, pitch):
    """Print the same readings passed to an on_hand callback."""
    print(f"wrist_xy_depth_cm={position} fist_closure={closure:.3f} "
          f"palm_roll_rad={roll} hand_pitch_rad={pitch}", flush=True)


if __name__ == "__main__":
    open_feed(on_hand=print_readings)
