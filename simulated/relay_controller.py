"""Background live telemetry connection for the running simulated adapter."""
import asyncio
from datetime import datetime, timezone
import json
import os
from queue import Queue, Empty
from threading import Thread
from time import monotonic
from urllib.parse import urlencode, urlsplit, urlunsplit, parse_qsl
from robot_adapter import RobotCommand

import websockets


def controller_url(base_url, arm_id):
    parts = urlsplit(base_url)
    query = dict(parse_qsl(parts.query))
    query["arm_id"] = arm_id
    return urlunsplit((parts.scheme, parts.netloc, parts.path or "/controller",
                       urlencode(query), parts.fragment))


class RelayTelemetry:
    def __init__(self, robot):
        self.robot = robot
        self.arm_id = os.environ.get("RELAY_ARM_ID", "test-arm-01")
        self.url = controller_url(os.environ["RELAY_URL"], self.arm_id)
        self.token = os.environ["RELAY_TOKEN"]
        self.targets = Queue()
        self.last_sequence = -1
        self.thread = Thread(target=lambda: asyncio.run(self._run()), daemon=True)

    def start(self):
        self.thread.start()

    def stop(self):
        pass

    def take_target(self):
        """Return only the newest queued target, discarding older ones.

        Targets arrive faster than the control loop (IK + sleep) can apply them;
        popping one per iteration lets the queue grow and adds seconds of lag.
        """
        latest = None
        while True:
            try:
                latest = self.targets.get_nowait()
            except Empty:
                return latest

    async def _run(self):
        while True:
            try:
                async with websockets.connect(
                    self.url, additional_headers={"Authorization": f"Bearer {self.token}"},
                    ping_interval=20, ping_timeout=20,
                ) as socket:
                    print(f"Connected to Relay as {self.arm_id}", flush=True)
                    async def publish():
                        while True:
                            await socket.send(json.dumps({
                                "type": "telemetry", "arm_id": self.arm_id,
                                "timestamp": datetime.now(timezone.utc).isoformat().replace("+00:00", "Z"),
                                "status": "idle", "task_id": None,
                                "active_command_id": None, **self.robot.telemetry(),
                            }))
                            await asyncio.sleep(1 / 30)

                    async def receive():
                        async for raw in socket:
                            try:
                                message = json.loads(raw)
                            except json.JSONDecodeError as error:
                                print(f"Ignoring invalid Relay JSON: {error}", flush=True)
                                continue
                            if message.get("type") != "target":
                                continue
                            if message.get("arm_id") != self.arm_id:
                                print(f"Ignoring target for arm {message.get('arm_id')!r}; connected as {self.arm_id!r}", flush=True)
                                continue
                            sequence = message.get("sequence")
                            if isinstance(sequence, bool) or not isinstance(sequence, int):
                                print(f"Ignoring target with invalid sequence {sequence!r}", flush=True)
                                continue
                            if sequence <= self.last_sequence:
                                print(f"Ignoring duplicate/old target sequence {sequence}; last accepted is {self.last_sequence}", flush=True)
                                continue
                            try:
                                command = RobotCommand(
                                    position_m=tuple(float(v) for v in message["position_m"]),
                                    pitch_rad=float(message["pitch_rad"]),
                                    roll_rad=float(message["roll_rad"]),
                                    gripper=float(message["gripper"]), timestamp=monotonic(),
                                )
                                command.validate()
                                self.last_sequence = sequence
                                self.targets.put(command)
                                try:
                                    sent = datetime.fromisoformat(str(message.get("captured_at")).replace("Z", "+00:00"))
                                    age_ms = (datetime.now(timezone.utc) - sent).total_seconds() * 1000
                                except ValueError:
                                    age_ms = float("nan")
                                print(
                                    f"[latency] browser->controller {age_ms:.0f} ms, "
                                    f"queued targets {self.targets.qsize()}", flush=True,
                                )
                                print(
                                    f"Relay target {sequence}: position_m={list(command.position_m)}, "
                                    f"pitch_rad={command.pitch_rad}, roll_rad={command.roll_rad}, "
                                    f"gripper={command.gripper}", flush=True,
                                )
                            except (KeyError, TypeError, ValueError) as error:
                                print(f"Invalid Relay target: {error}", flush=True)

                    tasks = [asyncio.create_task(publish()), asyncio.create_task(receive())]
                    done, pending = await asyncio.wait(tasks, return_when=asyncio.FIRST_COMPLETED)
                    for task in pending:
                        task.cancel()
                    for task in done:
                        task.result()
            except asyncio.CancelledError:
                raise
            except Exception as error:
                print(f"Relay connection error: {error}; retrying in 3s", flush=True)
                await asyncio.sleep(3)
