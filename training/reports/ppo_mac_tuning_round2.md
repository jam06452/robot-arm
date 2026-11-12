# Mac MPS tuning — 2026-11-12

19 trials, 12 updates each. Excluded first two warm-up updates and final update; each trial reports median throughput over nine updates. Fixed 64px images, default physics, four epochs, seed 42. Temporary checkpoints only.

| Workers | Batch | Rollout steps | Overlap | Trial medians (steps/s) |
|---:|---:|---:|:---:|:---|
| 4 | 512 | 256 | on | 479.1, 497.3 |
| 6 | 256 | 256 | on | 493.3, 535.4 |
| 6 | 512 | 256 | on | 491.7, 491.4 |
| 6 | 1024 | 256 | on | 491.8, 537.5 |
| 8 | 512 | 128 | on | 539.0, 531.0 |
| 8 | 512 | 256 | off | 475.7, 486.4 |
| 8 | 512 | 256 | on | 497.9, 539.3, 538.1 |
| 8 | 512 | 512 | on | 529.4, 518.9 |
| 8 | 1024 | 256 | on | 493.6, 538.5 |

Recommended practical setting: eight workers, batch 512, 256 steps, overlap on. 128-step rollouts are effectively tied. Changes in rollout speed across trials exceed many configuration differences; the largest individual result is not reliable evidence of superiority. Keep four epochs and current image size/physics. No claim about convergence or success per hour.

```sh
python3 training/code/learned_control.py train --resume --device mps --envs 8 --batch-size 512 --steps 256 --epochs 4 --overlap on
```

Omit `--resume` for a new policy. No defaults were changed.
