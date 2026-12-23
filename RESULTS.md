# Results of the CPU sanity runs (Dec 14, 2026)

All runs: 4 CPU cores, no GPU, 0.8M-parameter encoder (128 wide, 4 blocks, patch 4 on
32 px images, 8x8 grid), predictor 64 wide x 2 blocks. These are pipeline checks, far too
small to say anything about JEPA quality at real scale. CIFAR-10 could not be downloaded
in the sandbox, so the first real-data run (`configs/cifar10_vit_tiny.yaml`) is still to do.

## 1. Procedural shapes, full I-JEPA recipe (EMA 0.996 -> 1.0), 30 epochs, ~8 min

5 classes (circle, ring, square, triangle, plus), random size, position and colours; 8,000
train / 2,000 test. Chance is 20%. Log: `results/shapes_ema_log.jsonl`.

| Epoch | Loss | std_norm | erank | k-NN |
| --- | --- | --- | --- | --- |
| 0 (untrained) | - | 0.62 | 10.6 | 20.7% |
| 5 | 0.070 | 0.57 | 10.3 | 20.9% |
| 10 | 0.023 | 0.32 | 13.9 | 21.7% |
| 20 | 0.019 | 0.28 | 20.6 | 24.8% |
| 30 | 0.021 | 0.28 | 22.8 | 24.6% |

Final frozen-feature evaluation (`eval.py`):

| Features | k-NN | Linear probe |
| --- | --- | --- |
| JEPA target encoder | 24.6% | 35.6% |
| Same architecture, untrained | 20.2% | 22.7% |
| Raw pixels | 53.4% | 24.4% |

Reading: no collapse (std settled, effective rank doubled) and the linear probe improved
13 points over the untrained network, but k-NN stayed near chance and far below raw pixels.
The features mostly encode colour, which dominates these images; 30 short epochs of a tiny
model were not enough to learn shape.

## 2. Collapse ablation: targets from the online encoder with gradients, 10 epochs

`--set target_mode=online_grad`. Log: `results/shapes_collapse_log.jsonl`.

| Epoch | Loss | std_norm | erank | k-NN |
| --- | --- | --- | --- | --- |
| 0 | - | 0.62 | 10.6 | 20.7% |
| 5 | 0.000 | 0.0009 | 58.5 | 28.1% |
| 10 | 0.000 | 0.0004 | 59.3 | 22.8% |

Complete collapse within 5 epochs: loss exactly zero, spread 700x smaller. Two lessons:

- **Effective rank alone is misleading under complete collapse.** It is scale-free, so on
  near-constant features it measures the leftover noise and looks *high*. Always read it
  together with std_norm.
- **A standardised linear probe can hide collapse.** On this collapsed encoder it still
  scored 36.8%, because standardising rescales the tiny leftover variation. Use std_norm and
  k-NN as the collapse alarms, not the probe.

## 3. sklearn digits, full I-JEPA recipe, stopped at epoch 30 of 100

1,797 8x8 digits upsampled to 32 px (`configs/digits_cpu.yaml`). Log: `results/digits_ema_log.jsonl`.

| Epoch | erank | k-NN |
| --- | --- | --- |
| 0 | 5.9 | 59.4% |
| 10 | 5.3 | 52.5% |
| 20 | 4.0 | 48.9% |
| 30 | 3.0 | 43.3% |

Dimensional collapse even with EMA and stop-gradient: the loss fell from 0.089 at epoch 10 to 0.018 at epoch 20 while
the features got worse than the untrained network. Tiny, low-information data is the easiest
place to collapse. Stopped early and switched to the shapes data.
