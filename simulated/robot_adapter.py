"""Cartesian robot API: base-frame metres, radians, gripper 0=closed/1=open.

Timestamps use time.monotonic(). Hardware implementations own IK, calibration,
actuator limits, and a device watchdog. update() services transport; send()
sets targets without waiting for motion completion. home() reads the initial
pose without moving the robot. close() must stop command streaming safely.
"""
from dataclasses import dataclass
from math import isfinite
from typing import Protocol, runtime_checkable

@dataclass(frozen=True)
class RobotCommand:
    position_m: tuple[float, float, float]
    pitch_rad: float
    roll_rad: float
    gripper: float
    timestamp: float

    def validate(self):
        if len(self.position_m) != 3 or not all(isfinite(v) for v in
                (*self.position_m, self.pitch_rad, self.roll_rad, self.gripper, self.timestamp)):
            raise ValueError("Robot commands must contain finite values and a 3D position")
        if not 0 <= self.gripper <= 1:
            raise ValueError("Gripper must be between 0 (closed) and 1 (open)")

@runtime_checkable
class RobotAdapter(Protocol):
    def connect(self) -> None: ...
    def home(self) -> tuple[float, float, float, float, float]: ...
    def send(self, command: RobotCommand) -> None: ...
    def update(self, dt: float) -> None: ...
    def running(self) -> bool: ...
    def close(self) -> None: ...

class JsonLineAdapter:
    """Output bridge; receiver must implement IK and a stale-command watchdog."""
    def __init__(self, home, stream=None):
        import sys
        self.stream = stream or sys.stdout
        self.initial_pose = tuple(home)
        self.connected = False

    def connect(self):
        if len(self.initial_pose) != 5 or not all(map(isfinite, self.initial_pose)):
            raise ValueError("home must be x, y, z in metres, pitch and roll in radians")
        self.connected = True

    def home(self):
        return self.initial_pose

    def send(self, command):
        import json
        from dataclasses import asdict
        command.validate()
        self.stream.write(json.dumps(asdict(command)) + "\n")
        self.stream.flush()

    def update(self, dt):
        pass

    def running(self):
        return self.connected

    def close(self):
        self.connected = False
