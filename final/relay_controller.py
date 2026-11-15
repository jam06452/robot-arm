"""Barebones outbound JSON WebSocket client for a Relay arm controller.

Install the small extra dependency with ``python3 -m pip install websockets``.
Configure RELAY_URL (wss://host/controller), RELAY_ARM_ID and RELAY_TOKEN.
This client reports connection/telemetry and acknowledges commands; it does not
move the robot until an application-specific command handler is supplied.
"""
import asyncio
import json
import os
import time
from urllib.parse import urlencode, urlsplit, urlunsplit, parse_qsl

import websockets


def validate_telemetry(message, expected_arm_id):
    """Validate Relay's arm telemetry shape; mode is intentionally omitted."""
    if not isinstance(message, dict) or message.get("type") != "telemetry":
        raise ValueError("message type must be telemetry")
    if message.get("arm_id") != expected_arm_id:
        raise ValueError("arm_id does not match this controller")
    if message.get("status") not in {"idle", "busy", "fault", "online"}:
        raise ValueError("status must be idle, busy, fault, or online")
    if not isinstance(message.get("timestamp"), str):
        raise ValueError("timestamp must be an ISO-8601 string")
    for key, size in (("position_m", 3), ("joints_rad", 5)):
        values = message.get(key)
        if values is not None and (not isinstance(values, list) or len(values) != size
                                   or any(not isinstance(v, (int, float)) for v in values)):
            raise ValueError(f"{key} must contain {size} numbers")
    if message.get("gripper") is not None and not isinstance(message["gripper"], (int, float)):
        raise ValueError("gripper must be numeric or null")
    for key in ("task_id", "active_command_id"):
        if key in message and message[key] is not None and not isinstance(message[key], str):
            raise ValueError(f"{key} must be a string or null")
    return message


def validate_target(message, expected_arm_id):
    if message.get("type") != "target" or message.get("arm_id") != expected_arm_id:
        raise ValueError("target type or arm_id is invalid")
    if not isinstance(message.get("sequence"), int) or message["sequence"] < 0:
        raise ValueError("sequence must be a non-negative integer")
    if not isinstance(message.get("captured_at"), str):
        raise ValueError("captured_at must be an ISO-8601 string")
    position = message.get("position_m")
    if (not isinstance(position, list) or len(position) != 3
            or any(not isinstance(value, (int, float)) for value in position)):
        raise ValueError("position_m must contain three numbers")
    for key in ("pitch_rad", "roll_rad"):
        if not isinstance(message.get(key), (int, float)):
            raise ValueError(f"{key} must be numeric")
    gripper = message.get("gripper")
    if not isinstance(gripper, (int, float)) or not 0 <= gripper <= 1:
        raise ValueError("gripper must be between 0 (closed) and 1 (open)")
    return message


def controller_url(base_url, arm_id):
    parts = urlsplit(base_url)
    query = dict(parse_qsl(parts.query))
    query["arm_id"] = arm_id
    return urlunsplit((parts.scheme, parts.netloc, parts.path or "/controller",
                       urlencode(query), parts.fragment))


async def run():
    base_url = os.environ["RELAY_URL"]
    arm_id = os.environ["RELAY_ARM_ID"]
    token = os.environ["RELAY_TOKEN"]
    url = controller_url(base_url, arm_id)

    while True:
        try:
            async with websockets.connect(
                url,
                additional_headers={"Authorization": f"Bearer {token}"},
                ping_interval=20,
                ping_timeout=20,
            ) as socket:
                print(f"Connected to Relay as {arm_id}", flush=True)
                await socket.send(json.dumps({
                    "type": "telemetry",
                    "arm_id": arm_id,
                    "status": "online",
                    "controller_time": time.time(),
                }))

                async for raw in socket:
                    message = json.loads(raw)
                    if message.get("type") == "telemetry":
                        try:
                            telemetry = validate_telemetry(message, arm_id)
                            print(json.dumps(telemetry, indent=2), flush=True)
                        except ValueError as error:
                            print(f"Invalid telemetry: {error}", flush=True)
                        continue
                    if message.get("type") == "target":
                        try:
                            target = validate_target(message, arm_id)
                            print("Cartesian target (motion disabled):", flush=True)
                            print(json.dumps(target, indent=2), flush=True)
                        except ValueError as error:
                            print(f"Invalid target: {error}", flush=True)
                        continue
                    if message.get("type") != "command":
                        print(f"Relay message: {message}", flush=True)
                        continue

                    command_id = message.get("command_id")
                    print(f"Received command {command_id}: {message}", flush=True)
                    # Wire an explicit, safety-checked adapter command handler here.
                    await socket.send(json.dumps({
                        "type": "command_failed",
                        "command_id": command_id,
                        "reason": "no_command_handler_configured",
                    }))
        except asyncio.CancelledError:
            raise
        except Exception as error:
            print(f"Relay connection error: {error}; retrying in 3s", flush=True)
            await asyncio.sleep(3)


if __name__ == "__main__":
    asyncio.run(run())
