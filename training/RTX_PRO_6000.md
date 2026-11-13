# RTX PRO 6000 (96 GB VRAM / 32 GB host RAM)

Run `code/learned_control_rtx6000.py` on the NVIDIA machine. Copy the whole
`training` directory, including assets, rather than only the Python file.
The original Mac and AMD scripts are unchanged.

Use an NVIDIA driver and CUDA-enabled PyTorch build supporting your GPU, plus
the MuJoCo, NumPy and SciPy dependencies. The script refuses to silently train
on CPU when CUDA is unavailable. Linux defaults to headless EGL rendering;
for a desktop viewer set `MUJOCO_GL=glfw` before launch. Containers need NVIDIA
graphics access as well as CUDA access, and sufficient shared memory
(for example `--shm-size=2g` for the defaults).

From the repository root on that machine:

```sh
python training/code/learned_control_rtx6000.py train --updates 1000
python training/code/learned_control_rtx6000.py train --resume --updates 1000
python training/code/learned_control_rtx6000.py evaluate --episodes 50 --seed 20000
```

The separate default checkpoint is `training/models/closed_loop_rtx6000.pt`.
To continue an original trainer checkpoint, pass `--resume --checkpoint PATH`;
that path then receives subsequent saves. Architecture and state dictionaries
remain compatible. Evaluation uses CPU policy inference and the saved settings.

CUDA training enables fused Adam, TF32 and cuDNN autotuning, with channels-last
image layout, 1024-sample minibatches and batched GPU actor inference. Collection and learning alternate.
Use `--actors numpy` to compare the original overlapping CPU actor path.
Physics and rewards retain the original defaults. Rollout images stay uint8
until minibatch processing. Workers remain torch-free and single-threaded.
Default workers are capped at 16 with two logical cores reserved; learner CPU
threads default to two. The shared buffer and an estimated worker/learner RAM
allowance must fit within 24 GiB, leaving room on the 32 GB host. This estimate
is not a hard process memory limit; monitor actual RAM use on the target machine.
Linux shared-memory capacity is checked before allocation.

Find the worker count and overlap setting with best measured throughput:

```sh
python training/code/learned_control_rtx6000.py benchmark --envs 24
```

`--envs` caps the benchmark search. Apply the printed best settings to training.
Repeat with `--batch-size 512`, `1024`, and `2048` to compare minibatches.
Large minibatches change the number of PPO optimizer steps, so compare held-out
success rates as well as throughput. Filling 96 GB of VRAM is not a useful target
for this small CNN: CPU MuJoCo physics, and rendering can
dominate runtime. Physics still runs in CPU workers; this is not GPU physics.
Actual fastest settings depend on the remote CPU and rendering setup.

Local validation covers CLI parsing, NumPy/PyTorch policy agreement and a CPU
backward/optimizer step for both critic layouts. CUDA execution and end-to-end
throughput must be validated on the NVIDIA machine; no RTX speedup is claimed.

The final update reports `steps_per_second=nan` because there is no next
rollout wait to time. It is excluded from benchmark scoring. Benchmark settings
are printed, not automatically applied to subsequent training commands.
