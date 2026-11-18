from math import hypot, radians, tan
from pathlib import Path
import os
import sys
from time import monotonic_ns

import cv2
import mediapipe as mp

from tracking_filter import LandmarkFilter


FINGERS = {"thumb": (1, 2, 3, 4), "index": (5, 6, 7, 8),
           "middle": (9, 10, 11, 12), "ring": (13, 14, 15, 16),
           "pinky": (17, 18, 19, 20)}

HORIZONTAL_FOV_DEG = float(os.environ.get("HAND_CAMERA_FOV_DEG", "60"))
PALM_WIDTH_CM = float(os.environ.get("HAND_PALM_WIDTH_CM", "8"))
DISTANCE_SCALE = 1.0
# Capture size, e.g. HAND_CAMERA_SIZE=1280x720. Landmarks are normalised, so the rest of the
# pipeline does not care; smaller frames cost less to convert and flip.
CAMERA_SIZE = tuple(int(v) for v in os.environ.get("HAND_CAMERA_SIZE", "1920x1080").split("x"))


def estimate_distance_cm(hand, world_hand, width, height):
    """Estimate camera depth from palm width; return None if unreliable."""
    focal = width / (2 * tan(radians(HORIZONTAL_FOV_DEG / 2)))
    palm_px = hypot((hand[5].x - hand[17].x) * width,
                    (hand[5].y - hand[17].y) * height)
    if palm_px < 8:
        return None
    across = world_hand[5], world_hand[17]
    dx = across[0].x - across[1].x
    dy = across[0].y - across[1].y
    dz = across[0].z - across[1].z
    world_width = hypot(hypot(dx, dy), dz)
    facing = hypot(dx, dy) / max(world_width, 1e-6)
    if facing < 0.35:
        return None
    depth = PALM_WIDTH_CM * focal * facing / palm_px * DISTANCE_SCALE
    return depth

def open_feed(camera_index=0, on_frame=None, on_key=None,
              draw_landmarks=True, window_name="Hand tracker"):
    """An on_frame callback may return a replacement display image."""
    weights = Path(__file__).with_name("hand_landmarker.task")
    options = mp.tasks.vision.HandLandmarkerOptions(
        base_options=mp.tasks.BaseOptions(model_asset_path=str(weights)),
        running_mode=mp.tasks.vision.RunningMode.VIDEO,
        num_hands=1,
        min_hand_detection_confidence=0.7,
        min_hand_presence_confidence=0.7,
        min_tracking_confidence=0.7,
    )
    camera = cv2.VideoCapture(camera_index, cv2.CAP_AVFOUNDATION)
    if not camera.isOpened():
        camera.release()
        raise RuntimeError(
            "Cannot open the Mac camera. Enable camera access for your terminal "
            "in System Settings > Privacy & Security > Camera.")
    # The built-in MacBook Pro camera advertises a maximum of 30 FPS.
    camera.set(cv2.CAP_PROP_FRAME_WIDTH, CAMERA_SIZE[0])
    camera.set(cv2.CAP_PROP_FRAME_HEIGHT, CAMERA_SIZE[1])
    camera.set(cv2.CAP_PROP_FPS, 30)
    print(f"Camera {camera_index}: "
          f"{int(camera.get(cv2.CAP_PROP_FRAME_WIDTH))}x"
          f"{int(camera.get(cv2.CAP_PROP_FRAME_HEIGHT))} at "
          f"{camera.get(cv2.CAP_PROP_FPS):g} FPS (AVFoundation)", file=sys.stderr)
    landmark_filter = LandmarkFilter()
    cv2.namedWindow(window_name)
    try:
        with mp.tasks.vision.HandLandmarker.create_from_options(options) as model:
            while True:
                ok, frame = camera.read()
                if not ok:
                    raise RuntimeError("Camera frame capture failed; tracking stopped.")
                frame = cv2.flip(frame, 1)
                height, width = frame.shape[:2]
                rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
                timestamp_ns = monotonic_ns()
                result = model.detect_for_video(image, timestamp_ns // 1_000_000)
                timestamp = timestamp_ns / 1_000_000_000
                result = landmark_filter.update(result, timestamp)

                for hand, world_hand in zip(result.hand_landmarks if draw_landmarks else [],
                                            result.hand_world_landmarks):
                    points = [(int(p.x * width), int(p.y * height)) for p in hand]
                    for joints in FINGERS.values():
                        for start, end in zip((0, *joints[:-1]), joints):
                            cv2.line(frame, points[start], points[end], (0, 255, 0), 2)
                    cv2.line(frame, points[5], points[17], (0, 255, 255), 2)
                    for point in points:
                        cv2.circle(frame, point, 3, (0, 0, 255), -1)
                    depth = estimate_distance_cm(hand, world_hand, width, height)
                    label = (f"~{depth:.1f} cm" if depth is not None
                             else "Depth unavailable; X/Y active")
                    cv2.putText(frame, label, (20, 40),
                                cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)
                if on_frame is not None:
                    display = on_frame(frame, result, timestamp)
                    if display is not None:
                        frame = display
                cv2.imshow(window_name, frame)
                key = cv2.waitKey(1) & 0xFF
                if on_key is not None:
                    on_key(key)
                if key == ord("q"):
                    break
    finally:
        camera.release()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    open_feed()
