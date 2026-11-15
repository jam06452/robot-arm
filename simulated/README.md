# Simulated arm runtime

This folder mirrors `final/` tracking controller, adapter contract, SO-101
kinematics and model, with a MuJoCo backend in place of the physical LeRobot
driver. Run from the repository root:

```sh
python3 -m pip install -r simulated/requirements.txt
PYTHONPATH=simulated mjpython simulated/teleop_3d.py --adapter mujoco_adapter:create_robot
```

Press `q` in the hand tracking window to stop. `r` resets the hand reference.
The simulator scene and assets are in `simulated/robotstudio_so101/`.

For hardware use the parallel `final/` folder and its `SO101_CONFIG` setup.

## Relay telemetry

The simulated adapter can publish measured position, joint angles and gripper
state to Relay. Configure `RELAY_URL`, `RELAY_ARM_ID`, and `RELAY_TOKEN`, then
run:

```sh
PYTHONPATH=simulated python3 simulated/relay_controller.py
```

It sends the telemetry schema once per second with status `idle`. This client
also accepts `type: "target"` messages for the running simulated arm. Start the
simulator in Relay target mode (configure `RELAY_URL`, `RELAY_TOKEN`, and
optionally `RELAY_ARM_ID`):

```sh
PYTHONPATH=simulated mjpython simulated/teleop_3d.py --adapter mujoco_adapter:create_robot --relay-targets
```

Target messages must include a newer integer `sequence`, matching `arm_id`,
`position_m` (three base-frame metres), `pitch_rad`, `roll_rad`, and `gripper`
(0 closed to 1 open). Invalid or stale sequence messages are ignored.
