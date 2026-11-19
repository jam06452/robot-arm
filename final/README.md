# Physical arm runtime

This folder contains the hand tracking controller and SO-101 physical arm driver.
This folder is the hardware-ready runtime. The matching simulator runtime is in
`simulated/`; both use the same hand tracking controller and robot adapter API.

To connect this machine or a Raspberry Pi to Relay, install the requirements and
run the lightweight JSON WebSocket client:

```sh
python3 -m pip install -r final/requirements.txt
export RELAY_URL=wss://your-relay-host/controller
export RELAY_ARM_ID=so101-pi-01
export RELAY_TOKEN='the matching per-arm bearer token'
python3 final/relay_controller.py
```

Relay must have `CONTROLLER_CREDENTIALS` configured with the same arm ID and
token. The client reconnects automatically, reports online telemetry, and logs
commands. It reports commands as failed until you wire a safety-checked handler
to the adapter; it deliberately does not move the arm by default.

When Relay sends telemetry to the controller, the client validates and prints it
as formatted JSON; `mode` is not part of the schema:

```json
{
  "type": "telemetry",
  "arm_id": "so101-pi-01",
  "timestamp": "2026-11-16T12:00:00Z",
  "status": "idle",
  "task_id": null,
  "active_command_id": null,
  "position_m": [0.25, 0.10, 0.18],
  "joints_rad": [0.0, -0.4, 0.8, -0.3, 0.1],
  "gripper": 0.8
}
```

`position_m`, `joints_rad`, `gripper`, `task_id`, and `active_command_id` may
be omitted when unavailable; `arm_id`, `timestamp`, and `status` are required.

From the repository root:

```sh
python3 -m pip install -r final/requirements.txt
PYTHONPATH=final python3 final/teleop_3d.py
```

For hardware, copy `final/so101.example.json` to `final/so101.local.json`, set
its port and calibration ID, and verify joint mapping against the arm. Then:

```sh
SO101_CONFIG=final/so101.local.json PYTHONPATH=final python3 final/teleop_3d.py
```

Hardware requires prior LeRobot motor setup and calibration. Physical alignment
has not been tested. The example joint mapping is unverified. On tracking loss,
servos hold the last target; disconnect disables torque. No device watchdog or
collision avoidance is provided.

Tracking uses macOS AVFoundation and camera index 0 (the built-in camera on a
MacBook with no other cameras attached). It requests 1080p at 30 FPS, the maximum advertised rate verified on this
MacBook Pro camera. It prints the negotiated capture mode to stderr
(actual capture depends on the camera),
uses 0.7 detection/presence/tracking thresholds, and filters both image and
world landmarks before preview or control. A three-frame median rejects isolated
spikes; adaptive smoothing reduces stationary jitter while responding faster to
motion. This adds some latency. Missing detections clear the filter rather than
sending old landmarks as fresh measurements.

Metric depth is still a monocular estimate. Set your measured index-to-pinky
knuckle width and the camera's horizontal field of view for the active capture
mode, for example:

```sh
HAND_PALM_WIDTH_CM=8.2 HAND_CAMERA_FOV_DEG=60 python3 final/main.py
```

The same environment variables apply to `dev/teleop_3d.py`. Incorrect camera FOV
or palm width causes systematic scale errors that smoothing cannot fix. Use good,
even lighting and keep the whole hand visible; occluded fingers and edge-on palms
remain unreliable. Precision absolute 3D positioning requires calibrated depth
or multiple cameras. Live camera and hardware accuracy must be evaluated locally.

For the MacBook camera, disable Center Stage and Portrait effects in macOS
while tracking: changing crops and background effects can disrupt landmark and
depth measurements. The default 60° FOV is an estimate, not a calibration of
your MacBook camera. A higher resolution does not provide measured depth.

To distinguish camera hardware mode limits from OpenCV negotiation issues on
macOS, list the native AVFoundation formats:

```sh
swift dev/tools/camera_modes.swift
```

This reports advertised modes, not measured tracking throughput.

## Motion limits and servo tuning

Fast moves put large moments through the printed shoulder/elbow brackets, so the
adapter drives the joints through a velocity- and acceleration-limited trajectory
(`SO101Adapter._smooth`), however noisy or sudden the hand input is. Defaults
(deg/s, deg/s²) are gentlest on shoulder_lift and elbow_flex, which carry the arm:
`shoulder_lift`/`elbow_flex` 60 / 80, `shoulder_pan`/`wrist_flex` 90 / 150,
`wrist_roll` 90 / 200. Accelerations set the force on the structure, so they stay low
while speeds are generous. A bounded software integrator removes servo stiction error. Override in the config with `max_joint_speed_deg_s` and
`max_joint_accel_deg_s2` (per joint). Homing uses `homing_rate: "paced"` at
`joint_speed_deg_s`.

LeRobot resets servo P to 16 on connect (2-4° steady-state error). `servo_gains`
in the config re-applies `p/i/d` after connect. P=64 measured best on the bench
(`tools/tune_servos.py`) but is NOT used by default: keep P at 24 or lower, and
`tracking_lead_deg` at 5, until the arm structure has been inspected. Inspect the
printed parts for cracks before every session.

`tools/tracking_test.py` and `tools/check_pose.py` exercise the real arm; run
them with a hand on the power switch.

`motion_limits` (default true) turns the speed/acceleration limiter on. Set it to false to drive
joints straight at their targets. Measured on recorded sessions (finite differences of the raw
telemetry): with it off, pan/lift/elbow reached about 85-110 deg/s and 99th-percentile accelerations of
480-1400 deg/s^2; with it on, 380-670. `so101.local.json` runs it ON with limits above that (pan/lift/
elbow 200 deg/s and 600 deg/s^2), so it only clips the rare peaks and is a safeguard more than a change
in feel. (An earlier version of these notes quoted peaks of 6500-8700 deg/s^2 and 660 deg/s; those came
from edge effects in the analysis script and from interpolating 17 Hz telemetry, not from the arm.) A joint with an acceleration limit of
1000 deg/s^2 or more is treated as unlimited (the wrist joints), because a huge limit only makes the
trajectory chatter. Homing and saved-pose moves keep their own gentler caps (90 deg/s, 80-200
deg/s^2) whatever the tracking limits are.

`homing_lead_deg` (default `tracking_lead_deg`, max 360) is the per-cycle goal distance for
homing and saved-pose moves; 360 with `homing_rate: servo` sends the goal straight to the
target so the servos move at full speed. Tracking still uses `tracking_lead_deg`.

The gripper moves with the arm on homing: `home_gripper_pct` (0 closed to 100 open, saved by
`--save-home`) is used at home and the optional `tracking_start_gripper_pct` at the tracking
start pose. A gripper that stops short (on an object) never fails the move.

`homing_servo_accel` (1-254, servo default 254) caps the servos' own acceleration only during
homing/saved-pose moves, so unlimited goals don't spike the supply current. If servos drop off
the bus mid-move (`Operation timed out`), lower it or check power/cabling.

## Watchdog

While connected the adapter reads each servo's voltage, torque state and error flags about ten
times a second (tracking and homing moves). It stops with a specific message if a servo resets
(`lost torque`), reports an error flag, the supply falls below `min_voltage_v` (default 4.5 V; 4.2 in the configs, since the STS3215 trips its own undervoltage cutoff at 4.0 V),
or the bus stops answering. `Lowest supply voltage seen this session` is printed on exit, which
helps trace power dips. Set `"watchdog": false` to disable.

`servo_gains.<joint>.torque_limit` (0-1000, servo default 1000) caps peak servo current. It is 750 on the arm joints to limit supply sag; remove it if the arm lacks strength.

On a fault the adapter degrades gracefully: as the supply drops toward `min_voltage_v` it scales
each command's reach down (`load_scale`, from 0.5 V above the limit), and on a low voltage or
arm-joint error flag it retreats slowly to the saved home pose before stopping, so torque isn't
cut with the arm raised. If a servo already reset or the bus dropped there is nothing to command,
so it stops immediately.

`pitch_direction` (-1 or 1) and `pitch_gain` (0.2-3) in the config flip or scale how hand tilt drives the gripper pitch (wrist flex). The wrist moves about 2.2 deg per deg of pitch while holding position, and pitch collapses near the wrist's +/-95 deg range.

Hand tilt now measures the elevation of the palm's long axis in the image plane (fingers up +90 deg, sideways 0, down -90, relative to the neutral pose set on the first frame or with `r`), instead of the noisy world-landmark depth axis. Fingers up raises the gripper. Use `pitch_direction` / `pitch_gain` to flip or scale it.

`tilt_mode` (default `direct`): how hand tilt drives the wrist. `direct`: pan/lift/elbow place the tip with the wrist at its neutral angle, and the wrist follows hand tilt alone, so arm position never moves the wrist and tilting never makes the arm reach. `overlay`: IK keeps the gripper level as the arm moves and tilt is added on top (the wrist then moves with arm position too). `hold_tip`: the arm compensates to keep the tip still while pitching. (`tilt_wrist_only` true/false is the old spelling of overlay/hold_tip.)

## Profiles

`SO101_PROFILE=safe` or `fast` overlays `profiles/<name>.json` on top of your config (nested
settings such as `servo_gains` merge per joint). `safe` turns the speed/acceleration limits on and
lowers gains, torque and gripper speed; `fast` is the unrestricted tracking setup. Example:

```sh
SO101_PROFILE=safe SO101_CONFIG=final/so101.local.json PYTHONPATH=final python3 final/teleop_3d.py
```

## Session recording and replay

Every teleop run writes `final/recordings/<timestamp>.jsonl` (git-ignored; about 2 MB per
minute). It holds the camera's hand landmarks, the commands sent, joint readings, target angles
and supply voltage, all on one clock. Turn it off with `SO101_RECORD=0`.

```sh
PYTHONPATH=final python3 final/tools/analyze_session.py [file]   # newest by default
```

prints a diagnosis: how much of the time a hand was seen, tilt input range, fist-guard hold
fraction, lowest voltage, and how the wrist followed the commanded tilt (correlation, lag, gain,
and whether it moved opposite to the tilt). `session_replay.reprocess()` re-runs the recorded
landmarks through the current tracking code (try a new tilt or guard algorithm on old data), and
`session_replay.simulate_arm()` feeds the recorded commands to a simulated arm using the current
adapter, so IK and wrist logic can be checked offline with no camera or hardware.

## Latency (measured on an M-series Mac, recorded sessions)

Camera frame to the tracker's output, including hand inference: about 7 ms (inference alone is
5 ms on the CPU; the MediaPipe Metal GPU delegate works with RGBA frames but is no faster, 9 ms at
1080p and 5 ms at 720p, so it is not used). Row received to command sent: about 12 ms. Landmark/tilt
smoothing: about 0.18 s. The big one was the per-cycle lead cap: the goal can only run
`tracking_lead_deg` ahead of the measured angle, so with a 5 degree cap the wrist moved at
60-70 deg/s and took 0.6 s to follow a large tilt. `tracking_lead_deg` can now be a dict per joint
(the wrist joints carry only the gripper, so they use 30; pan/lift/elbow stay at 5 and are capped at
10 in code). Check where time goes in a recording with `tools/analyze_session.py`.

## Preflight check

`SO101_CONFIG=final/so101.local.json PYTHONPATH=final python3 final/preflight.py [--camera] [--no-hardware]`
is read-only (never enables torque). It checks the port, calibration, home pose (including the
wrist-roll wrap), that the adapter accepts the config, that the watchdog threshold sits above the
servos' own 4.0 V cutoff, the model file, then the servos (all answering, idle voltage, temperature,
error flags, positions inside the calibrated range), and optionally the camera. It warns about the
settings that caused trouble: limiter off, full-speed homing, stiff structural gains.

## Tests

`tests/test_teleop_e2e.py` drives the real teleop loop with a scripted hand (open, fist with corrupted
landmarks, open with a tilt) and a simulated arm: the fist must not move the arm or tilt (at most one
frame, about 33 ms, can leak before the closure moves), the gripper must close, and tilt must work
afterwards. `main(rows=...)` accepts injected camera rows for this. `HAND_CAMERA_SIZE=1280x720` sets
the capture size; it makes no measurable difference (read() blocks one frame period at every size and
processing is 4-5 ms).

`gripper_min_pct` (0-50) is the tightest the gripper may be commanded, so a fist cannot drive it
fully closed against an object or its stop.

## Reachable workspace and height mapping

A recorded run asked for positions the arm cannot reach in about a third of frames (the teleop box has
corners beyond the 44 cm radius, and height 42 cm at 40 cm out), and the tip lagged the hand by 1.5 s in
height. After this change and the per-joint lead, the same kind of run measured 0.13 s forward, 0.13 s
sideways and 0.16 s in height (correlations 0.98-1.00). In direct tilt mode the adapter now:

- builds a reachable (radius, height) map from the model at `home()` (0.2 s), with a safety margin
  (`workspace_margin_cm`, default 2) and a floor (`min_height_cm`, default 2), and pulls every target
  smoothly to the nearest reachable point before the IK (`reachable_clamp`, default true). Replaying the
  recorded commands, the IK lands within 1.7 cm of its target 95% of the time instead of 37 cm; 32% of
  frames were clamped, by 1.5 cm on average. On real commands the clamp never added more than 0.91 cm to a
  step.
- warm-starts the IK from its previous solution so consecutive solves stay on one branch. (An earlier
  claim of 82 degree IK jumps came from an offline test that re-seeded the IK from a fixed pose every frame;
  measured joint speeds on the real arm never exceeded about 110 deg/s, so no such jumps happened. This is
  a precaution, and which part of the lag improvement it accounts for was not separated.)
- computes `height_gains` (down, up) so the comfortable hand range (`hand_height_range_cm`, default
  `[8, 12]` down/up) maps onto the reachable heights at the home radius: 3.45 down and 1.2 up for the
  tracking-start pose, instead of a fixed 4.0 that pinned the command at its 42 cm ceiling for any hand rise
  above 3 cm. Lower the second number for a more sensitive upward reach.

`clamp_cm` is in the session telemetry, so `analyze_session` runs can show how often the hand asked for
the impossible.

## Tilt in the IK

`tilt_in_ik` (0..1, default 1) controls whether the arm solve includes the tilt. At 1, pan/lift/elbow
solve for the tip with the tilted wrist already in place, so the tip stays where the hand put it while
the wrist tilts. At 0 the wrist tilts after the solve and the tip swings about the wrist pivot. On the
recorded session the tip error against the commanded point went from median 3.9 cm (p95 8.8) to 0.19 cm
(p95 1.7); the price is that the elbow compensates (p95 21 deg, max 22 deg, lift p95 5 deg), since the
tilt reached -80 deg. Values in between blend the two. The reachable-workspace map assumes the neutral
wrist, so with a strongly tilted wrist right at the edge of the reach the IK can land a little short.

## Gripper and supply

The gripper reversing quickly (fully closed to open in about three frames) pulled the supply down to 3.8 V
on a recorded run, and the watchdog stopped the session. The gripper now takes part in the voltage load
shedding (its per-cycle step shrinks as the supply sags) and its servo acceleration register is 150
(`servo_gains.gripper.acceleration`, servo default 254). If it still dips, lower `gripper_step_pct` or the
acceleration, or give the board a stronger supply.
