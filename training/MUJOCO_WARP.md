# MuJoCo Warp RGB PPO on the RTX PRO 6000

`code/learned_control_warp.py` replaces CPU simulation workers with batched
MuJoCo Warp physics and its GPU raycaster. Policy inference, PPO, rewards,
contact aggregation, observations and rollout storage run on CUDA. PyTorch and
Warp share one CUDA stream and simulation tensors through zero-copy views.
Physics substeps and rendering use separate CUDA graphs by default. Python
orchestrates collection, checks terminal/overflow flags and handles resets;
this is not a wholly captured end-to-end training graph.

This is an experimental port. The local Mac cannot execute CUDA; GPU compilation,
physics stability, rendering correctness, throughput and learning success have
not been validated. Four CPU tests cover rotations, reward parity with the
original task, GAE across terminal boundaries, and the non-colliding marker.

## Install on the NVIDIA machine

Copy the repository assets, including `training/assets` and `table/Table.stl`.
The Warp trainer is self-contained and does not import the other training scripts.
Use a separate Python environment with CUDA-enabled PyTorch working on Blackwell.
The Warp requirements deliberately do not replace your PyTorch installation:

```sh
python -m pip install -r training/requirements-warp.txt
```

The dependency file pins the inspected upstream commit rather than floating
`main`. It uses upstream's MuJoCo and NVIDIA package indexes for dependencies.
An NVIDIA driver compatible with those packages is required. No EGL renderer,
X server, CPU worker pool or large `/dev/shm` allocation is needed by this path.

## First run: verify before a long training run

```sh
python training/code/learned_control_warp.py train \
  --envs 4 --steps 8 --updates 2 --epochs 1 --horizon 8 \
  --save-every 1 --checkpoint /tmp/warp_smoke.pt --preview /tmp/warp_camera.png
```

First startup compiles physics, mesh collision and raycasting kernels and can
be slow. Inspect the PNG: it must contain the robot, object and green target.
The short horizon exercises resets, GAE, PPO and checkpoint writing; it is not
expected to produce success. Confirm `unstable=0` and no overflow warnings.
Use `--no-graph` to diagnose failures involving CUDA graph capture.

```sh
python training/code/learned_control_warp.py train \
  --envs 4 --steps 8 --updates 1 --epochs 1 --horizon 8 \
  --resume --checkpoint /tmp/warp_smoke.pt
```

## Benchmark and train

```sh
python training/code/learned_control_warp.py benchmark --envs 128
python training/code/learned_control_warp.py benchmark --envs 256
python training/code/learned_control_warp.py benchmark --envs 512
python training/code/learned_control_warp.py train --envs 256 --updates 1000
python training/code/learned_control_warp.py train --envs 256 --resume --updates 1000
python training/code/learned_control_warp.py evaluate --envs 128 --seed 20000
```

Use the best measured world count, not necessarily 256. Benchmark mode runs four
full collection-and-learning updates by default, excludes the first from its
median, and never writes a checkpoint. Timings include every collection, including
the final one; exclude initial compilation and checkpoint serialization. Increase
`--updates` for longer measurements. `collect` and `learn` timings expose the
remaining bottleneck. Compare 512/1024/2048 minibatches separately, and validate
success rates: changing PPO batch size changes the optimization schedule.

Defaults: 128 worlds, 128 control steps, two 128x128 RGB views, 1024-sample minibatches,
four PPO epochs, and the original 400-step horizon. Raw rollout images alone use
about 1.5 GiB of VRAM at these defaults. World count is independent of CPU core count. Simulation
and raycaster memory also grow with worlds; 96 GB VRAM is capacity, not a reason
to allocate the largest possible batch. The script rejects rollout storage above
half the currently free VRAM, but total simulation allocation can still OOM.

`--contacts 128` and `--constraints 512` size Warp's physics buffers. Overflows
abort the run rather than silently training on missing contacts. Increase the
relevant capacity if Warp reports overflow. Reduce these capacities only after
representative contact-heavy runs demonstrate sufficient headroom. The original
physics timestep, solver iteration limit and collision meshes are retained.
The line-search limit defaults to 50 (`--ls-iterations`) because the remote smoke
run reached the original limit of 20. Solver iteration-limit warnings remain
visible but are distinguished from fatal buffer overflows.

## Task and checkpoint differences

The actor receives two 128x128 RGB views (overhead and oblique) plus joint state; only the critic receives privileged
object/target state. The oblique camera looks across the pick-and-place workspace. Control increments, grasp shaping, lift/placement conditions,
10-step settled success, random placement/yaw and tolerance curriculum match the
original grasp-mode task. Warp computes forward kinematics after the final
substep so observations/rewards describe the current state. Floating-point and
contact solver differences mean trajectories need not match CPU MuJoCo exactly.

Warp's raycaster renders geoms rather than the original target site. A separate
non-colliding mocap box provides the green target at each world's sampled target
position. It adds no dynamic degrees of freedom. Rendering appearance differs
from OpenGL; old checkpoints are deliberately rejected. The default checkpoint
is `training/models/closed_loop_warp.pt`. Resume restores weights, optimizer,
update and tolerance, but starts fresh episodes/random streams. Use the same
`--image-size` and `--horizon` when resuming/evaluating. Evaluation uses the true
0.04 m tolerance, deterministic actions and one horizon of batched simulation;
it reports completed episodes, which can include early-success resets.

Sources: [MuJoCo Warp documentation](https://mujoco.readthedocs.io/en/latest/mjwarp/)
and [inspected source revision](https://github.com/google-deepmind/mujoco_warp/tree/31a35e5ac13a75eafd856d6abe4f0c0ac06dad31).

CUDA graph capture uses a Warp-owned stream shared with PyTorch via
`wp.stream_to_torch`. Importing PyTorch's default stream into Warp can produce
`Warp error: unknown stream` at capture start ([upstream report](https://github.com/NVIDIA/warp/issues/1266)).
Use `--no-graph` only for diagnosis; it still uses GPU physics and rendering.

## Durable checkpoints on molab

For new molab notebooks, files written by training are ephemeral. Configure a
Hugging Face model repository before training. Install the updated
`requirements-warp.txt` (or `pip install 'huggingface_hub>=0.27,<2'`). Add a
write-capable `HF_TOKEN` in molab's secrets pane. If secrets are in `.env`, load
that file in the notebook with `from dotenv import load_dotenv; load_dotenv()`
before launching the training subprocess, so it inherits the environment.

```bash
python training/code/learned_control_warp.py train --hf-repo YOUR_USERNAME/hand-policy --save-every 1
# After a shutdown, restore policy and optimizer from the remote checkpoint:
python training/code/learned_control_warp.py train --hf-repo YOUR_USERNAME/hand-policy --save-every 1 --resume
```

Alternatively set `WARP_HF_REPO=YOUR_USERNAME/hand-policy` in the environment.
Keep the same image size and horizon when resuming. `evaluate --hf-repo ...`
also downloads the remote checkpoint. New repositories are private; existing
repositories retain their visibility. Tokens are never stored in checkpoints.

Each scheduled save and final update uploads the full checkpoint synchronously
as a Hub commit. An upload failure stops training with a local recovery path;
resolve it and upload that file before shutting down. Only completed uploads
survive shutdown: `--save-every 1` minimizes lost progress at an upload cost.
The default interval remains 20 updates. Use separate repos or `--hf-path` names
for independent runs. Without a repo, training prints a local-storage warning.
No shutdown hook or cache can guarantee preservation of unfinished updates.

API reference: [Hugging Face Hub uploads](https://huggingface.co/docs/huggingface_hub/guides/upload).
