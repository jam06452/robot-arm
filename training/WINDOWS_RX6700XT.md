# Windows 11: Ryzen 7 5700X + RX 6700 XT

`code/learned_control_rx6700xt.py` is an independent variant of the original trainer.
Copy the whole repository (including training/assets) to the PC. Install the AMD
GPU driver and Python 3.10, then run from the repository root in PowerShell:

```powershell
py -3.10 -m venv .venv-amd
.\.venv-amd\Scripts\python.exe -m pip install -r training/requirements-windows-amd.txt
.\.venv-amd\Scripts\python.exe training/code/learned_control_rx6700xt.py train --updates 2 --envs 2 --steps 32
.\.venv-amd\Scripts\python.exe training/code/learned_control_rx6700xt.py benchmark
.\.venv-amd\Scripts\python.exe training/code/learned_control_rx6700xt.py train --updates 10000
```

Use the benchmark's reported `--envs` and `--overlap` values on the final command.
Benchmark writes temporary checkpoints, not the training checkpoint. Also compare
`benchmark --batch-size 256` and `benchmark --batch-size 1024`; the default is 512.
The optimum depends on rendering/driver overhead and cannot be established remotely.
Benchmark measures throughput, not learning quality. GPU actors are now the default: all environments are inferred in one GPU batch per control step. Collection and learning alternate to keep the policy consistent. Compare with `benchmark --actors numpy` to measure whether independent CPU inference plus overlapping learning is faster on your PC; GPU utilization alone does not determine throughput.

The learner and batched actor use DirectML; MuJoCo physics uses CPU workers, while
MuJoCo rendering uses OpenGL. Observations and actions cross between CPU and GPU once per batched control step. Small scalar advantage calculations remain on CPU to avoid hundreds of tiny GPU dispatches. Eight single-threaded workers and two learner threads
are starting defaults for the 5700X. DirectML and rendering share GPU resources.
Do not enable the viewer when measuring speed. `--image-size 48` or `32` can reduce
work for a new model, at the cost of visual detail and checkpoint shape compatibility.
Physics accuracy settings remain unchanged by default.

The startup log identifies the GPU. Use `--adapter 1` if necessary to select a
second adapter. GPU errors do not silently select CPU; `--device cpu` is explicit.
Evaluate runs CPU inference. DirectML is a preview backend: unsupported operators
may warn and fall back internally, so inspect logs and benchmark on the target PC.

Checkpoints default to `training/models/closed_loop_policy_rx6700xt.pt` and contain
CPU tensors, including optimizer state. Continue with `train --resume`. To resume
an original checkpoint, pass `--resume --checkpoint PATH`; its image size, critic,
reward and physics settings are retained. Keep a backup when moving between torch
versions. The original script is unchanged. Do not install training/requirements.txt
in this environment: it pins a different torch stack. The Windows dependency set
uses MuJoCo 3.x and NumPy 1.x for the older DirectML torch ecosystem; this differs
from the original environment and may change simulation behavior.

Microsoft documents native Windows DirectML installation and device usage here:
https://learn.microsoft.com/en-us/windows/ai/directml/pytorch-windows

Local validation covers CLI and CPU smoke training only; Windows/DirectML execution
and performance have not been verified on the target hardware.
