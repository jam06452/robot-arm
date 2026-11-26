"""Connects the SO-101 to Relay: telemetry, hand targets and teach-mode recording.

`python3 relay_controller.py` starts this (run_device) when it sits next to the arm code, so
the browser is the only interface: take-over, recording and homing all come from Relay.

Runs relay_controller.run() on its own thread. It never touches the servo bus: targets are
queued for the main loop, and teach requests are handed to the adapter, which applies them in
update(). Needs RELAY_URL, RELAY_ARM_ID and RELAY_TOKEN.
"""
import asyncio
import logging
import os
from pathlib import Path
from queue import Empty, Queue
from threading import Thread
from time import monotonic, sleep

import relay_controller
from robot_adapter import RobotCommand

log = logging.getLogger("relay_bridge")
HERE = Path(__file__).resolve().parent
LOOP_PERIOD_S = 0.01
# Teach-on first drives the arm to its start pose, which can take a while.
TEACH_CONFIRM_TIMEOUT_S = 90.0


class RelayBridge:
    def __init__(self, robot):
        self.robot = robot
        self.targets = Queue()
        self.thread = None

    def start(self):
        relay_controller.read_config()  # fail here, loudly, rather than silently in the thread
        self.thread = Thread(target=lambda: asyncio.run(self._run()), daemon=True, name="relay")
        self.thread.start()

    def stop(self):
        pass  # daemon thread; the process exiting closes the socket

    def take_target(self):
        """Newest queued target as a RobotCommand, or None."""
        latest = None
        while True:
            try:
                latest = self.targets.get_nowait()
            except Empty:
                return latest

    async def _run(self):
        await relay_controller.run(
            on_target=self._on_target, on_command=self._on_command,
            on_hold=self._on_hold, get_state=self._get_state)

    def _get_state(self):
        state = dict(self.robot.joint_state()) if hasattr(self.robot, "joint_state") else {}
        playback = getattr(self.robot, "playback", None)
        if playback is not None:
            state["playback"] = playback  # Relay's job runner follows this in telemetry
        if getattr(self.robot, "moving_home", False):
            state.update(status="busy", task_id="home")
        elif getattr(self.robot, "teaching", False):
            state.update(status="busy", task_id="teach")
        elif playback is not None and playback["state"] in ("starting", "running"):
            state.update(status="busy", task_id="job")
        else:
            state.setdefault("status", "idle")
        return state

    def _on_target(self, target):
        command = RobotCommand(
            position_m=tuple(float(v) for v in target["position_m"]),
            pitch_rad=float(target["pitch_rad"]), roll_rad=float(target["roll_rad"]),
            gripper=float(target["gripper"]), timestamp=monotonic())
        command.validate()
        self.targets.put(command)

    def _on_hold(self, reason):
        log.info("holding: %s", reason)

    def _job_command(self, name, payload, command_id, failed):
        """Accept a job for playback (the arm validates it first) or abort the current one.
        Progress and the final result are reported through telemetry's "playback"."""
        if not hasattr(self.robot, "request_play"):
            return failed("jobs_not_supported_by_this_robot")
        if name == "abort":
            self.robot.request_abort()
        else:
            try:
                self.robot.request_play(command_id, payload.get("samples"),
                                        payload.get("speed", 1.0))
            except (TypeError, ValueError) as error:
                return failed(f"invalid_job: {error}")
        return {"type": "command_completed", "command_id": command_id}

    async def _on_command(self, payload):
        command_id = payload.get("command_id")

        def failed(reason):
            return {"type": "command_failed", "command_id": command_id, "reason": reason}

        name = payload.get("name")
        if name == "home":
            if not hasattr(self.robot, "request_home"):
                return failed("home_not_supported_by_this_robot")
            self.robot.request_home()
            return {"type": "command_completed", "command_id": command_id}
        if name in ("play", "abort"):
            return self._job_command(name, payload, command_id, failed)
        if name != "teach":
            return failed("unsupported_command")
        if not hasattr(self.robot, "request_teach"):
            return failed("teach_not_supported_by_this_robot")

        enabled = bool(payload.get("enabled"))
        self.robot.request_teach(enabled)
        deadline = monotonic() + TEACH_CONFIRM_TIMEOUT_S
        while monotonic() < deadline:
            if self.robot.teach_error:
                return failed(self.robot.teach_error)
            if self.robot.teaching == enabled:
                return {"type": "command_completed", "command_id": command_id}
            await asyncio.sleep(0.02)
        return failed("teach_mode_change_timed_out")


def run_device(robot=None):
    """Own the arm and serve Relay until interrupted: the whole on-device program.

    Connects the arm (which drives it to its saved home and stops there), then loops on this thread, the only
    one that touches the servo bus, applying Relay hand targets and teach-mode requests.
    """
    relay_controller.read_config()  # fail before moving the arm if Relay is not configured
    if robot is None:
        local = HERE / "so101.local.json"
        if "SO101_CONFIG" not in os.environ and local.exists():
            os.environ["SO101_CONFIG"] = str(local)
        from so101_adapter import create_robot
        robot = create_robot()

    bridge = RelayBridge(robot)
    # Under Relay the arm goes to its saved home and stays there; the camera-tracking pose that
    # teleop_3d.py moves to afterwards is not wanted.
    if hasattr(robot, "tracking_start_pose"):
        robot.tracking_start_pose = False
    try:
        robot.connect()
        robot.home()
        bridge.start()
        log.info("arm ready; waiting for Relay")
        last = monotonic()
        while robot.running():
            now = monotonic()
            target = bridge.take_target()
            if target is not None:
                robot.send(target)
            robot.update(now - last)
            last = now
            sleep(LOOP_PERIOD_S)
        log.warning("robot stopped running")
    except KeyboardInterrupt:
        log.info("stopped")
    finally:
        robot.close()
