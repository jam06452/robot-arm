# simulated

The same hand-tracking teleoperation as `final/`, but driving a MuJoCo model of the SO-101 instead of hardware. No arm needed, just a webcam.

```
pip install -r requirements.txt
python3 teleop_3d.py --adapter mujoco_adapter:create_robot
```

`python3 main.py` only opens the camera feed.
