# Webcam control of the SO-101 in MuJoCo

Record a hand session once, then replay it without a camera:

```sh
python3 hand_3d.py --record motion.jsonl
# Move your hand, then press q in the graph to save and exit.
mjpython teleop_3d.py --replay motion.jsonl
```

Recordings contain processed absolute/relative XYZ coordinates in centimetres
and elapsed seconds, not video. Tracking gaps are saved as null coordinates;
origin resets are reflected in the relative coordinates. Existing files are
never overwritten. Playback preserves recorded timing and uses the same
workspace and speed limits as live control. Gaps over 0.3 seconds hold the
last actuator commands. At the end the arm holds and the simulator stays open;
close its window to exit. Replay again by rerunning the command. The replay
opens only the simulator, without the hand graph or camera.

For relative 3D palm control, run `mjpython teleop_3d.py` (macOS). This opens
the robot simulator and the `hand_3d.py` graph, without camera video. The first
valid hand position corresponds to the robot's starting tip position. Hand X
moves sideways with reversed direction (hand right moves robot left when viewed
from behind), Y moves vertically, and moving toward the camera extends the
arm. Each centimetre of hand movement requests 2 cm of robot movement;
adjust `POSITION_GAIN` in `teleop_3d.py` to change this. Targets are bounded
to the workspace and limited to 30 cm/s. Missing or stale tracking holds
actuator commands. In live control, making a fist closes the gripper and opening the hand opens it.
Signed palm bending toward/away from the camera controls gripper pitch relative
to your first tracked pose, with smoothing and a tilt speed limit. Hold your
fingers roughly upward for calibration; press `r` to recalibrate position and tilt.
The graph displays the relative tilt in degrees; sideways palms can make tilt unavailable.
Twisting your wrist controls gripper rotation relative to the first pose; `r`
recalibrates rotation too. Missing depth holds position; reliable palm tilt and fist detection can still operate
the wrist and gripper. Closure reaches 100% at a detected curl of 0.75 (adjust
`FIST_FULL_CLOSE` in `teleop_3d.py`), with full jaw travel commanded in about
0.25 seconds. The graph shows the requested closure percentage.
Existing coordinate-only recordings do not contain tilt or fist data, so replay
keeps the gripper open and holds its starting orientation.
Press `r` in the graph to reset the hand origin and request a gradual return
to the starting tip position; `+`/`-` zoom and `q` quits. This controls only the
MuJoCo simulation, with the existing joint-limited IK solver. Test the relative
mapping with `python3 -m unittest test_teleop_3d`.

Run `python3 hand_3d.py` to track the whole hand as a single smoothed palm
center using `main.py`. A dedicated 3D graph shows the hand skeleton, palm
center, and a short movement trail relative to the first valid position, in
centimetres. The camera runs in the background; no camera preview is displayed. X points right
as in a mirror, Y up, and Z away from the camera. Press `r` to zero
displacement, `+`/`-` to zoom the graph, and `q` to quit. The center averages the wrist and four knuckles
to reduce the effect of finger curl. The palm position tracks translation; the skeleton shows the detected hand pose.
It uses the same palm-width/FOV calibration as below; webcam depth is approximate.
When depth or the hand is unavailable, no 3D position is reported.
For integration, `hand_3d.open_feed(on_position=callback)` calls
`callback(position_cm, displacement_cm, timestamp)` each frame; positions are
XYZ tuples or `None` when unavailable. The origin persists through tracking loss.

Install dependencies and launch:

```sh
python3 -m pip install -r requirements.txt
mjpython teleop.py
```

Allow camera access and show one hand. The preview is mirrored. The wrist
landmark controls position: right/left moves sideways; the bottom/top of the
blue rectangle maps to minimum/maximum robot height. The rectangle reserves
18% of the frame on each edge to leave room for fingers. Wrist movement beyond
it clamps at the workspace limit. If any landmark approaches the outer 3% of
the image, commands hold until the hand returns. Missing tracking also holds.

The first detected wrist depth and sideways position become the session origin,
corresponding to the starting robot tip position on those axes. Height is
absolute: the bottom blue border requests floor level (0 cm), the centre
requests 21 cm, and the top requests 42 cm, regardless of initial hand height. For example, starting at 40 cm makes 40 cm
neutral; moving to 35 cm extends the target by 10 cm, and 45 cm retracts it by
10 cm. `DEPTH_GAIN` sets this scale, with robot X clamped to 10–40 cm.
Sideways starts at neutral, scaling separately toward each border endpoint. If depth is initially unavailable, its first valid reading
sets the depth origin. Tracking loss preserves calibration; restart to reset. Sideways range is ±25 cm and height is 0–42 cm. Configure
these limits in `teleop.py` for your desired workspace. These independent axis
limits do not imply every combination is reachable: joint-limited numerical
IK attempts the requested gripper-tip position, balancing position and tilt and retaining its best solution. It is a local solver, not a guarantee
of the globally nearest reachable point. MuJoCo alone uses metres internally;
tracking depth, workspace settings, and target speed use centimetres.

Twist your wrist to rotate the gripper; the first reliable palm angle defines
neutral roll. Point your hand up/down to tilt the gripper. Tilt uses the 3D direction from
the wrist to the four finger knuckles, so making a fist does not reverse or
freeze the tilt signal. The angle is smoothed to reduce jitter.
Position and tilt are solved together at `gripperframe`, near the jaw tips,
so flexing the wrist compensates for the tip offset. Joint limits constrain
orientation. The palm's 3D knuckle direction estimates wrist twist; this can
become unreliable when the palm is edge-on.

Make a fist to close the gripper and straighten your fingers to open it.
Intermediate finger curl gives proportional closure. The controller averages
3D bending of the index, middle, ring and pinky fingers; thumb/index contact
and finger thickness no longer affect closure. Press `q` to quit.

For distance calibration, set `PALM_WIDTH_CM` in `main.py` to your measured
index-to-pinky knuckle width and `HORIZONTAL_FOV_DEG` to your camera's field of
view. Check the displayed depth against a ruler; `DISTANCE_SCALE` allows a
measured correction (known distance / displayed distance). Depth is estimated
from apparent palm size with orientation compensation and smoothing. Changing
units to centimetres does not increase sensor accuracy. A monocular webcam
cannot guarantee precise metric 3D positions, particularly with occlusion or
edge-on hands. Depth holds its last target when unavailable; X/Y remain active.

Run `python3 main.py` for landmark tracking and estimated distance in centimetres. Its `on_frame` callback receives
the mirrored frame, raw MediaPipe result, and monotonic timestamp in seconds.
Run `python3 hand_controls.py` for processed readings and control overlays.
The `hand_controls.open_feed` callback supplies wrist normalized
image offsets (X right, Y up), depth in cm or `None`, fist closure fraction (0 open, 1 closed), roll radians,
and pitch radians. Run `python3 -m unittest test_controls` for mapping and IK
checks. This application controls the simulator; it does not implement physical
robot transport or collision-aware motion planning.

Click **Rehome** at the bottom right of the camera window (or press `r`) to
pause hand control and return all joints to their startup targets, opening
the gripper. Targets move gradually toward home. The button becomes **Resume**;
Rehome captures the hand depth, sideways position, and wrist roll at the instant
you click as the new origin corresponding to the robot home pose. Resume keeps
that origin, even if your hand moves while paused. If no valid hand is visible
at Rehome, the first valid reading after Resume supplies the origin instead.
Height remains mapped to the blue border.

Position sensitivity defaults to **2×**. `POSITION_GAIN` amplifies sideways
movement about its calibrated origin and height about the blue square centre;
`DEPTH_GAIN` amplifies distance changes. Height reaches its floor/ceiling limits
halfway from the square centre to its edges, and clamps beyond those points.
Wrist rotation and gripper closure sensitivity are unchanged.

`HAND_PITCH_GAIN` sets tilt sensitivity. `PITCH_IK_WEIGHT_M` sets the relative
importance of tilt in IK (default 0.10). Near reach limits, the solver may
trade some tip-position accuracy for the requested tilt. Some combinations of
height, extension and tilt remain physically unreachable.

Relative 3D control prioritizes tip position, including height, near reach
limits. It follows tilt when reachable and otherwise limits tilt to solutions
within 2 mm of the best position accuracy found by the local solver. Terminal
output distinguishes requested, feasible, and actual tilt. Rotation
is commanded directly to the wrist-roll motor, with joint and speed limits.
Its terminal prints tracking status, sample age, target height, and actual tip
height, and requested/actual tilt once per second to diagnose live commands.

`teleop_3d.py` contains its own tracking graph, gesture controls, IK, and replay
reader. Its only project-module import is `main` for the camera feed and depth
estimation; third-party packages and the robot XML/assets are still required.

In 3D mode, wrist rotation is measured around the palm’s wrist-to-knuckle axis
to separate twist from pitch and sideways lean. Near a sideways pointing palm,
the twist reference is ambiguous and rotation holds until tracking recovers.
