# Webcam control of the SO-101 in MuJoCo

Install dependencies, then run:

```sh
python3 -m pip install -r requirements.txt
mjpython teleop.py
```

Allow camera access and show one hand. The first detected hand position becomes
neutral. Move your hand right/left to move the wrist sideways, and up/down to
change its height. The wrist's forward position stays fixed at its starting
position. Twist your hand so the yellow knuckle bar turns toward or away from
the camera to rotate the gripper around its axis. Point your fingertips down/up
to point the gripper down/up. The roll signal uses the 3D direction between the
yellow bar's endpoints and takes the first clear angle as neutral. Tilt uses
the middle fingertip's visible up/down direction relative to the yellow bar.
Pinch your thumb and index finger to close the gripper.
Press `q` in the camera window to quit.

The camera window shows the active `Pinch` value plus image and 3D fingertip
gap ratios, each divided by palm width. The controller uses the smaller ratio
so the 3D reading can detect a pinch when the palm is side-on. At a value of
1.00 the gripper targets 10% closure. It closes further as the value falls,
reaching fully closed at 0.55 or below. It is fully open at 1.10 or above.
Adjust the `PINCH_*_RATIO` values in `teleop.py` if your hand produces a
different range.

Tracked fingertip positions can remain separated when your fingers physically
touch. Touch your thumb and index finger and press `c` in the camera window to
calibrate that 3D contact gap as fully closed. The window shows the saved
contact value; press `c` again to recalibrate. Calibration lasts until you
close the camera window.

The controller estimates sideways and vertical hand movement in metres at the
initial hand depth, then multiplies it by 10: about 1 cm of hand movement
requests 10 cm of wrist-centre movement. `SIDE_GAIN` and `HEIGHT_GAIN` in `teleop.py`
set those multipliers; a negative value reverses an axis. The initial depth is
held fixed for the session, so changing apparent hand size later cannot change
the X/Y gain. The estimate depends on the camera's field of view and depth
calibration; adjust `HORIZONTAL_FOV_DEG` or `FALLBACK_HAND_DEPTH_M` if the scale
is off. `MAX_TARGET_SPEED_M_S` limits abrupt target movement.
`WRIST_ROLL_GAIN` changes the wrist rotation direction and scale. The wrist
holds its last roll angle when the palm is too edge-on to measure it reliably.
`FINGERTIP_PITCH_GAIN` changes how much the gripper tips. Position IK moves the
wrist centre with the shoulder and elbow; the wrist-flex motor then aims the
gripper up or down. This lets the gripper tip swing while its wrist centre
stays near the position target. The wrist motor's range limits extreme angles.

Run `python3 main.py` to see the tracking readings. The first two values are
the palm centre's normalized image offsets from the centre: X increases right,
Y increases up. The third value is an approximate depth in metres, or `None`
when depth cannot be estimated. This experiment does not use depth to control
the arm; image X and Y remain usable when depth is unavailable. A missing hand
holds the last commanded arm position.
