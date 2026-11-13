# Final runtime

This folder contains camera hand tracking, the robot adapter interface, the
SO-101 hardware driver, its kinematic model and camera weights.
The teleoperation controller and simulator are in `dev/`.

From the repository root:

```sh
python3 -m pip install -r final/requirements.txt
python3 final/main.py  # camera hand tracking only
PYTHONPATH=final mjpython dev/teleop_3d.py --adapter mujoco_adapter:create_robot
```

For hardware, copy `final/so101.example.json` to `final/so101.local.json`, set
its port and calibration ID, and verify joint mapping against the arm. Then:

```sh
SO101_CONFIG=final/so101.local.json PYTHONPATH=final python3 dev/teleop_3d.py
```

Hardware requires prior LeRobot motor setup and calibration. Physical alignment
has not been tested. The example joint mapping is unverified. On tracking loss,
servos hold the last target; disconnect disables torque. No device watchdog or
collision avoidance is provided.
