For NVIDIA GPU physics and batched RGB training, see [MuJoCo Warp](MUJOCO_WARP.md).

# Closed-loop learned control on a Mac

The new experimental entry point is `code/learned_control.py`. It trains a small
CNN and actor/critic jointly with PPO, from scratch. Every 50 ms of simulated time,
the actor receives a fresh 64×64 overhead RGB image, six joint positions, six
joint velocities, and six previous actuator targets. It outputs bounded target
increments for all six actuators, including the gripper. There is no IK,
demonstration dataset, pretrained segmentation, waypoint sequence, motion-phase
controller, or scheduled gripper action in this path.

```sh
python3 training/code/learned_control.py train --updates 1000
python3 training/code/learned_control.py train --resume --updates 1000
python3 training/code/learned_control.py evaluate --episodes 50 --seed 20000
```

Use the Python installation with the dependencies in `requirements.txt`. Camera
rendering requires access to the macOS graphics session, even without a viewer.
On Apple Silicon, PPO learning updates automatically use MPS, while single-frame
actor inference stays on CPU with all detected logical cores available to PyTorch
(10 on this M5). Rollouts use up to eight spawned MuJoCo processes by default; each owns its
renderer and physics state. The parent batches policy inference. Preallocated
image buffers store 256 steps per environment as uint8 and transfer once per
update (2048 transitions, about 24 MiB of raw images, with eight environments).
No additional packages are needed. MPS allocations are uncapped by default
(`--gpu-memory-fraction 0`); CPU and GPU share system RAM. Use
`--gpu-memory-fraction 0.5` to restore the previous allocator limit if desired.
Training prints timings and saves atomically after each update to
`models/closed_loop_policy.pt`. Resume restores policy and optimizer, but starts
fresh episodes and random streams; it is not an exact trajectory continuation.
Stop between updates to retain the latest completed checkpoint. The commands
above are experiment budgets, not estimates of time needed to learn the task.

Environment reset, actuator limits, and reward/success definitions are still
specified in code. Simulator object state is used for scoring only, never as
actor or critic input. Reward uses discounted potential differences for reaching,
lifting and proximity to the zone, a small time cost, and a successful-placement
bonus. Success requires a prior lift, upright and settled placement of the entire
object inside the zone, no robot contact, and ten consecutive qualifying control
steps. Episodes end after success or 400 control steps (20 simulated seconds).
Initial position and yaw vary; physics, camera, and lighting are currently fixed.

Validation so far: an eight-step PPO update with episode resets, checkpoint save,
and two checkpoint-loaded evaluation episodes ran successfully. Neither short
evaluation succeeded. **This is a working experimental trainer, not a trained
pickup policy.** Learning manipulation from RGB and scratch on one Mac may be
slow or fail with these rewards and exploration settings. Evaluate on fresh seeds
before treating any training success as evidence of generalisation. Older results
below describe the previous scripted/imitation pipelines, not this new policy.

### M5 / 16 GB optimisations

Measured on this Mac using three 256-step updates with four PPO epochs and
64-sample minibatches, including camera rendering and checkpoint writes:

| Configuration | Seconds per update |
| --- | ---: |
| Original CPU trainer, full rendering | 3.0–3.1 |
| Fast rendering, CPU learner | 1.37–1.41 |
| Fast rendering, MPS learner + CPU actor | 1.07–1.09 after warm-up (first: 1.38) |

These measurements used one CPU thread, before the all-core default was enabled.
These are short throughput benchmarks, not learning-success comparisons. The
isolated compute benchmark also confirmed MPS acceleration: approximately 13 ms
versus 76 ms per 256 samples at batch size 64. Larger GPU batches were faster per
sample. The minibatch default is now 256 following an end-to-end batch sweep.

With 10 CPU threads and MPS, three updates per configuration (first excluded):

| Rollout steps | Minibatch | Environment steps/second |
| ---: | ---: | ---: |
| 256 | 64 | 239 |
| **256** | **256 (new default)** | **252** |
| 1024 | 256 | 238 |
| 1024 | 512 | 242 |
| 2048 | 512 | 242 |

The measured gain is about 5%; timings are noisy and rendering still dominates.
Results are saved in `reports/ppo_batch_benchmark.json`. With multiple environments the rollout contains `--steps × --envs` transitions;
a minibatch cannot exceed that total.
In the single-environment benchmark, batch size 256 takes four gradient steps
per update instead of sixteen, while still making four passes over each sample. This improves measured throughput;
it does not establish faster convergence or better task success. Use
`--batch-size 64` to retain the earlier optimisation schedule. Rollout size,
minibatch size and epochs are printed at startup and recorded in checkpoints
for inspection; current CLI settings apply when resuming.

```sh
python3 training/code/learned_control.py train --device mps --batch-size 256
```

Fresh training uses 64×64 offscreen buffers without MSAA, shadows or reflections.
This changes image appearance, not resolution, physics or the 20 Hz observation
and action rate. Rendering quality is saved in checkpoints; resume/evaluation
uses it automatically. Older checkpoints default to full rendering. Override with
`--render-quality fast` or `--render-quality full` deliberately when needed.

`--device mps` requires GPU access and fails clearly if unavailable; `--device cpu`
forces CPU learning. The default `--device auto` selects MPS when available to the
process. A sandbox can hide the GPU even on a supported Mac; run from a terminal
with graphics-session access. `--threads` and `--batch-size` are available for
experiments. Allowing all cores and uncapped GPU memory does not guarantee full
utilisation: rendering and synchronisation remain bottlenecks, and more threads
can add overhead for this small network. Startup prints the selected devices and rendering mode; each update
reports rollout time and total steps per second.

### Parallel MuJoCo environments

```sh
python3 training/code/learned_control.py train --device mps --envs 8
python3 training/code/learned_control.py train --device mps --envs 8 --resume
```

Watch the actual first training environment in a live, freely orbitable 3D window:

```sh
mjpython training/code/learned_control.py train --device mps --envs 8 --viewer --resume
```

Omit `--resume` for a new policy. Stop an existing trainer before launching this
command with the same checkpoint. macOS requires `mjpython` for the interactive
MuJoCo viewer. The window mirrors worker zero's real physics state, including
object and destination resets; it does not run an evaluation or scripted demo.
Display refresh is capped at 30 FPS without slowing training to real time, so
motion can play faster than real time. The robot pauses while PPO updates run.
Mouse controls orbit/zoom the view. Viewer controls only affect the display, not
the training worker. Closing the window leaves training running; Ctrl-C in the
terminal stops it, retaining the last completed update's checkpoint. Viewing adds
some rendering overhead. Without `--viewer`, no viewer state is sent.

`--envs` defaults to eight (or the logical CPU count if smaller); `--steps` now
means steps **per environment**. Workers use spawn, independent seeds, one CPU
compute thread each, and separate MuJoCo models/data/renderers. All workers receive
actions before results are gathered. The parent performs one batched CPU policy
prediction per control tick and uses MPS for PPO updates. No scripted control was
introduced. Evaluation remains single-environment for an exact episode count.

Returns are computed in [time, environment] order with a separate bootstrap for
each worker. Terminal episodes reset inside their worker and mask bootstrapping;
rollout boundaries do not reset episodes. Workers close on exit; failed workers
propagate errors, with a timeout and termination fallback for stuck workers.

Measured M5 throughput, three updates with 128 steps/environment, four PPO epochs,
batch size 256 (128 effective for one environment), excluding first update:

| Environments | Transitions/second |
| ---: | ---: |
| 1 | 264 |
| 4 | 376 |
| 6 | 406 |
| 8 | 429 |

Eight was fastest tested, about 1.63× single-worker throughput in this short run.
The runs use different total rollout sizes; this measures collection/training
throughput, not equal learning progress. Graphics/readback contention prevents
linear scaling. Detailed measurements are in `reports/ppo_env_benchmark.json`.
Older checkpoints remain loadable; current CLI rollout/batch settings apply when
resuming. Do not run multiple trainers writing to the same checkpoint path.

Regression checks (require graphics and Metal access for both tests):

```sh
python3 -m unittest discover -s training/code -p test_learned_control.py
```

Checks cover identical physics/rewards between render modes, observation buffer
ownership, action bounds, episode termination, CPU/MPS output agreement, parallel
versus serial trajectories, automatic reset, worker shutdown, and return isolation
across environments and terminal boundaries.

---

# Camera-based genetic training with a live viewer

Start training and watch a grid of population candidates:

```sh
mjpython training/code/genetic_train.py --viewer
```

The viewer displays 16 actual population candidates in a 4×4 grid, with candidate
numbers and generation/validation overlays. Press N/P (or right/left arrows)
to page through all 256 candidates. Use `--tiles 9` for a lighter 3×3 view.
Each tile independently simulates its candidate on the same RGB-observed scene
for comparison. These are population replays, while fitness training runs in
the background. The displayed population snapshot updates between episodes. Close the
window to request a stop after the current generation. Generation checkpoints
are saved to `data/genetic_state.npz`; the deployable model is `models/genetic_policy.pt`.
Resume with the same population size and base model:

```sh
mjpython training/code/genetic_train.py --viewer --resume training/data/genetic_state.npz --generations 60
```

The defaults target a 16 GB Apple Silicon Mac: population 256, eight scenes per
candidate, four native MuJoCo physics workers, and rollout chunks of 32 episodes.
Population size is independent of the number of simultaneous simulations.
Only the current chunk's trajectories are materialized. Rendering is confined
to the viewer and camera-bank generation; physics training does not render.
The native CPU rollout pool persists across generations. Tiny arm-network
inference stays on CPU. Vision retraining automatically uses MPS when available,
with 32-image microbatches and four accumulation steps (effective batch 128),
and a limit of half Metal's recommended working set. The GPU limit does not cap
total application memory. Reduce workers to 2 if the UI becomes less responsive.

This is a hybrid learned policy: an RGB segmentation network locates the table
and target, calibrated pixel coordinates feed a learned arm waypoint network,
and the GA evolves 40 bounded joint-waypoint corrections using elitism, uniform
crossover and Gaussian mutation. It starts from demonstrations, not random
neural-network weights. Gripper commands and phase timing remain scripted.
It observes one overhead image per episode; it does not yet recover from
mid-motion disturbances. Object coordinates are used only for training labels,
scene initialization and scoring, not as policy observations.

Both table and zone centres vary over X = 19–28 cm and Y = -13–13 cm, with at
least 10 cm between centres. Orientation and lighting are currently mostly fixed.
The GA evaluates every candidate on the same sampled scenes each generation,
selects the incumbent on a separate validation split, and evaluates the final
policy on a test split never used for selection. Its conservative placement
footprint bound fits the whole table within the zone.

Rebuild the camera pipeline and wider motor baseline:

```sh
python3 training/code/vision_policy.py collect --samples 300
python3 training/code/vision_policy.py train --epochs 15
python3 training/code/vision_policy.py collect-motor --samples 300
python3 training/code/train_policy.py train --dataset training/data/wide_demonstrations.npz --checkpoint training/models/wide_motor_policy.pt --epochs 5000
python3 training/code/vision_policy.py bank --samples 192 --seed 50000
```

The camera bank contains predictions from real rendered RGB observations. It
caches perception for repeated evaluations, not privileged simulator positions
as inputs. Changing the camera or visual model requires rebuilding the bank.
On macOS, rendering needs access to the graphics session.

Recorded checks: camera perception plus IK passed 50/50 wide-workspace episodes
(seed 20000); mean table/zone localization errors were 0.72/0.36 mm. A native GA
smoke test with population 8, two scenes, two workers and one generation completed
its generation in 3.7 seconds (82 physics episodes including validation), then
passed 31/31 held-out scenes. These are small-run results, not evidence of
improvement from a full genetic training run. The larger run writes its measured
generation times and fitness to `reports/genetic_log.json`.

References: [PyTorch MPS](https://docs.pytorch.org/docs/2.14/mps.html) and the
installed MuJoCo `rollout.Rollout` API documentation.

---

## Previous fixed-scene and small-range baseline

# Scripted pickup and placement

Run the animated demo on macOS using the Python installation that has MuJoCo,
NumPy and SciPy installed:

```sh
mjpython training/code/scripted_pick_place.py
```

Run the physics validation without a window:

```sh
python3 training/code/scripted_pick_place.py --headless
```

The repository's `.venv` currently does not contain MuJoCo; the system Python
installation used for validation has MuJoCo 4.0.0.

The controller starts in an overhead pose, approaches the small table, closes
its gripper, lifts, carries to the green area centred at (0.22, 0.10) metres,
lowers, releases, and retreats. It uses numerical inverse kinematics and smooth
joint position commands. After initialization, the table moves through simulated
contacts only; it is never attached to the robot or teleported.

The grasp is tuned to this fixed scene and its existing mesh collision geometry.
This is a deterministic baseline, not a trained policy or a real robot controller.
The object origin is at its bottom, so resting height is approximately zero.

Validation exits with status 0 only if the table is above 5 cm at both the lift
and carry endpoints, finishes within 2 cm of the target centre, is upright and
near floor height, and has settled after release and retreat. This is a fixed
scene smoke test, not a robustness evaluation across randomized conditions.

The successful headless run lifted the table to 10.5 cm and placed it approximately
9.3 mm from the target centre. The GUI animation has not been manually inspected.

## Learned model with randomized positions

`train_policy.py` trains a small PyTorch neural network by imitation. Its four
inputs are the table's initial XY position and the target's XY position; its
outputs are eight sets of five arm joint targets. Gripper commands, phase timing,
and smooth interpolation remain scripted. This is an open-loop, goal-conditioned
waypoint policy: it does not use vision or recover from disturbances.

Both positions are independently sampled with uniform X/Y offsets of up to 1 cm
around table `(0.25, 0.00)` and destination `(0.22, 0.10)` metres. The target marker
moves with the sampled destination. Table orientation stays fixed. These nearby,
separate regions keep pickup and placement within the demonstrated workspace.

Watch a new randomized model episode on macOS:

```sh
mjpython training/code/train_policy.py evaluate --viewer --episodes 1 --seed 12345
```

Evaluate 50 reproducible, unseen random scenes:

```sh
python3 training/code/train_policy.py evaluate --episodes 50 --seed 10000
```

Rebuild the dataset and model:

```sh
python3 training/code/train_policy.py collect --episodes 200 --radius 0.01 --seed 42
python3 training/code/train_policy.py train --epochs 3000 --seed 42
python3 training/code/train_policy.py evaluate --episodes 50 --seed 10000
```

Collection retains only successful physics demonstrations and reports the full
attempt count. Training uses an 85/15 episode split and saves the checkpoint with
the lowest validation joint-angle error. Evaluation samples fresh scenes, counts
all outcomes, and writes per-episode positions and success to `reports/evaluation.json`.
The checkpoint stores the training radius; evaluation uses that same range.
Increase `--radius` during collection to experiment with a wider workspace, then
retrain and measure success again. Wider ranges have not been validated.

Success requires lifting and carrying above 5 cm, released upright placement near
the target centre, all table mesh vertices inside the 8 cm square target, and a
settled final velocity. The learned controller never calls inverse kinematics at
inference time and never changes the table pose after episode initialization.

Dependencies are recorded in `requirements.txt`. Checkpoints use a state dictionary
and load with `weights_only=True`, following the
[PyTorch serialization documentation](https://docs.pytorch.org/docs/2.14/notes/serialization.html).

Recorded baseline: 200/200 successful demonstrations (seed 42), validation
waypoint RMSE 0.000201 radians, and 50/50 successful learned-policy physics
episodes (seed 10000, ±1 cm offsets). Additional checks confirmed repeatable
reset/replay, the target marker's position, and successful inference with the IK
method disabled. These results do not establish robustness to larger offsets,
orientation changes, physical hardware, or disturbances. GUI playback was not
manually inspected.

## Learning faster movement

The GA now evolves a motion-time multiplier alongside its 40 joint corrections.
It scales approach, grip, lift, carry, lower, release and retreat durations from
20–100% of their original values. Initialization (1 s) and final settling (2 s)
remain fixed, giving a full-episode range of 6.8–22 s. Actuator force limits and
physics timesteps are unchanged.

Successful placements receive an additional reward:

```
speed_bonus = 3 * (1 - completion_seconds / 22)
```

Failed placements receive no speed bonus. Validation selects a faster candidate
only when its success rate is at least the incumbent's and its total fitness is
higher. This protects the measured validation success rate; it does not guarantee
success on every possible scene. Fitness is measured at each candidate's own
completion time, before any padding used to batch unequal-length trajectories.

Checkpoints save `motion_time_scale`; both policy evaluation paths honor it.
Older GA states migrate automatically with the previous best kept at its original
speed and the rest of the population initialized with varied timing. Grid labels
show each candidate's full simulated episode duration. `--speed 2` changes only
viewer playback (now the default); evolved timing changes actual robot commands.

A two-generation, 16-candidate test reduced episode time to 9.555 s, with 31/31
held-out successes. Timing and batch-padding invariance tests pass:

```sh
python3 -m unittest discover -s training -p test_genetic_timing.py
```

## Random table orientation

New camera collection, motor demonstrations, evaluation episodes, and grid
replays sample an independent uniform yaw from -180 to +180 degrees. The table
starts upright; roll/pitch and upside-down starts are not included. No target
yaw is required: successful placement still means upright, released, settled,
and fully inside the zone.

The default GA bank is now `data/camera_bank_oriented.npz` (seed 60000), including
initial yaw for each scene. The renderer, native physics rollout and viewer use
the same initial quaternion. Yaw is used for scene setup only; it is not provided
as privileged input to the camera policy. Existing visual localization handled
the changed appearance without retraining: the saved camera-driven genetic policy
passed 50/50 fresh rotated episodes (seed 21000), recorded in
`reports/orientation_evaluation.json`. A separate one-generation GA smoke test achieved
30/31 held-out successes; continued training measures the new distribution.
The grid overlay displays the starting yaw shared by the visible candidates.

Rebuild the new bank with:

```sh
python3 training/code/vision_policy.py bank --samples 192 --seed 60000
```

Old GA populations can resume, but fitness is recalculated on the rotated bank.
