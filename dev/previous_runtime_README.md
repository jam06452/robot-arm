# Hand teleoperation adapters

Run the SO-101 simulator with `python3 final/teleoperation/teleop_3d.py` (on macOS use
`mjpython` for the MuJoCo viewer). Use `--replay path.jsonl` for recorded
translation input. Replay exits after the last sample expires.

`teleop_3d.py` processes hand motion and sends Cartesian targets through
`RobotAdapter`. `mujoco_adapter.py` owns the model, IK, actuator conversion,
physics stepping and viewer. The controller does not import MuJoCo directly. The simulator uses MuJoCo
for physics; the SO-101 hardware driver uses it for FK/IK only.

To connect hardware, implement the protocol in `robot_adapter.py` and expose a
zero-argument factory, then run:

```sh
PYTHONPATH=final/teleoperation:/path/to/driver python3 final/teleoperation/teleop_3d.py --adapter my_driver:create_robot
```

The factory configures the SDK connection, robot calibration and limits.
`connect()` opens the connection. `home()` reads the starting tool pose without
moving: `(x, y, z, pitch, roll)`, in base-frame metres and radians. `send()` sets
a Cartesian target without waiting for completion. Gripper values are normalized:
0 closed, 1 open. `update(dt)` services the backend (or does nothing for a device
with its own control loop); `running()` reports connection health; `close()`
stops streaming and releases resources. All methods run on the controller thread.

Command timestamps are the original hand sample's local monotonic time.
Tracking loss stops new commands after 0.3 seconds. Hardware drivers must enforce
command age and actuator limits, and translate Cartesian commands through
their IK/SDK. The included hardware driver has no device-side watchdog. The simulator holds its last actuator targets.
The JSON line adapter is an output bridge with an explicitly supplied initial
pose; its receiver is responsible for these device behaviors.

The hand mapping currently retains the SO-101 workspace (centimetres: x 10–40,
y -25–25, z 0–42), 2x displacement gain and 30 cm/s target speed in
`teleop_3d.py`. Adapt those settings and the base-frame mapping for other arms.
The LeRobot SO-101 driver is described below. Camera tracking also requires
`final/teleoperation/hand_landmarker.task`.

## Physical SO-101

Install in your Python environment:

```sh
python3 -m pip install -r final/teleoperation/requirements-hardware.txt
cp final/teleoperation/so101.example.json final/teleoperation/so101.local.json
```

When the robot is available, connect USB and the appropriate power supply, run
`lerobot-find-port`, and set `port` in the local JSON. Set `id` to the same name
used with `lerobot-calibrate --robot.type=so101_follower --robot.port=YOUR_PORT
--robot.id=my_so101`. Configure motor IDs first if the motors are new, following
the [official setup guide](https://huggingface.co/docs/lerobot/en/so101).
The driver requires existing calibration and does not run interactive calibration.

```sh
SO101_CONFIG=final/teleoperation/so101.local.json python3 final/teleoperation/teleop_3d.py --adapter so101_adapter:create_robot
```

This uses LeRobot's serial connection with degrees for arm joints and 0–100 for
the gripper. MuJoCo is still a dependency for model FK/IK, but no physics stepping
or viewer runs. Shared model math lives in `so101_kinematics.py`.

The example joint mapping is an **unverified identity mapping**. Before hand
control, compare your calibrated robot's joint zeros and positive directions
with the bundled model. For each joint the mapping is:
`model_degrees = sign * lerobot_degrees + offset_deg`.
Adjust signs/offsets in the JSON for your calibration. Feedback outside model
limits is rejected, but this alone cannot detect incorrect alignment.

Startup reads the current pose and gripper without sending motion targets.
LeRobot connection configures motors and can change torque state; support the
arm during connection/disconnection. Targets are limited to 20 degrees/second
by default, plus LeRobot's 2-unit relative-target cap. Gripper targets are
limited to 100 percentage points/second. These limit target increments relative
to feedback, not measured physical velocity. Tracking loss rejects further stale
commands; servos hold their last target. There is no device-side watchdog or
collision avoidance. Disconnect disables torque, so support the arm before exit.

The four offline transport tests pass, but serial communication, installed SDK
integration, calibration alignment and physical motion remain untested:

```sh
PYTHONPATH=final/teleoperation python3 -m unittest discover -s final/teleoperation/tests -v
```

SDK API references: [configuration](https://github.com/huggingface/lerobot/blob/main/src/lerobot/robots/so_follower/config_so_follower.py)
and [follower implementation](https://github.com/huggingface/lerobot/blob/main/src/lerobot/robots/so_follower/so_follower.py).


## Folder contents

- `main.py`: camera capture and MediaPipe hand landmarks.
- `teleop_3d.py`: hand gestures, target mapping and adapter control loop.
- `robot_adapter.py`: shared command contract and JSON output bridge.
- `mujoco_adapter.py`: simulator backend.
- `so101_adapter.py`: physical SO-101 backend using LeRobot.
- `so101_kinematics.py`: shared forward/inverse kinematics.
- `robotstudio_so101/`: model XML, meshes and upstream license.
- `hand_landmarker.task`: local MediaPipe weights (ignored by Git).
- `tests/`: offline driver tests using a fake transport.

Commands above run from the repository root. For hand tracking alone:

```sh
python3 final/teleoperation/main.py
```

## Testing with a controller board but no motors

A compatible USB-to-servo adapter lets you check USB enumeration, port discovery
and whether software can open its serial port. It cannot supply servo position
feedback: calibration and the full SO-101 connection require the motors. The
adapter board is a transport bridge, not a simulated arm.

Install the hardware dependencies and run `lerobot-find-port`, following its
unplug/reconnect instructions. Serial port discovery does not prove the servo
bus works. With no motors, missing-motor/time-out errors from a full robot
connection are expected. Use the offline tests above to exercise command
conversion and limits while waiting for the arm.

Board wiring and power requirements depend on the exact model; for the
Waveshare Bus Servo Adapter (A), see its
[manufacturer documentation](https://docs.waveshare.com/Bus_Servo_Adapter_A).
