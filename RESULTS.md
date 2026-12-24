# Results

1. [CIFAR-10, ViT-Tiny, 200 epochs](#cifar-10-vit-tiny-200-epochs-dec-23-24-2026): the first run on real images.
2. [CPU sanity runs](#cpu-sanity-runs-dec-14-2026): small pipeline checks, and collapse on purpose.

# CIFAR-10, ViT-Tiny, 200 epochs (Dec 23-24, 2026)

The recipe learns useful features from real images without labels, and doesn't collapse: 74.6% with k-NN, against 31.6%
for the same network untrained and 45.7% for raw pixels. Config: `configs/cifar10_vit_tiny.yaml` (5.3M-parameter encoder,
0.7M-parameter predictor, batch 512). Log: `results/cifar10_log.jsonl`.

![Training curves](results/figures/cifar10_training.png)

| Epoch | Loss | std_norm | erank | k-NN |
| --- | --- | --- | --- | --- |
| 0 (untrained) | - | 0.44 | 17 | 31.7% |
| 10 | 0.067 | 0.44 | 40 | 39.0% |
| 20 | 0.125 | 0.52 | 57 | 48.3% |
| 50 | 0.149 | 0.58 | 85 | 61.4% |
| 100 | 0.165 | 0.72 | 107 | 69.8% |
| 150 | 0.174 | 0.80 | 117 | 73.5% |
| 200 | 0.164 | 0.79 | 120 | 74.6% |

- **The loss went up while the features got better**, from 0.067 at epoch 10 to 0.164 at the end. A likely
  reason: the targets get richer as the encoder learns, so they get harder to predict. In the digits run below it was the other way round: the loss fell
  while the features collapsed.
- **No collapse.** Effective rank rose from 17 to 120 of 192, and std_norm from 0.44 to 0.79.
- **Most of the gain came early.** Epoch 100 had 69.8%; the last 100 epochs added 4.8 points, and the last 25 only 0.2.

## Final scores

![Scores against the baselines](results/figures/cifar10_scores.png)

10,000 test images, frozen features, last checkpoint (no picking of the best epoch). Chance is 10%.

| Features | k-NN | Linear probe (`eval.py`) | Best linear probe found |
| --- | --- | --- | --- |
| JEPA target encoder | **74.6%** | **76.9%** | **77.2%** |
| Same architecture, untrained | 31.6% | 39.6% | 47.1% |
| Raw pixels | 45.7% | 39.2% | 41.4% |

**The probe in `eval.py` is unfair to the untrained network.** Its 100 epochs of AdamW aren't enough on such lopsided features, so
it reports 39.6% where a full logistic regression (scikit-learn, C=1) gets at least 47.1%. The honest gain on this
measure is therefore about 30 points, not 37. The figure uses the last column. A separate scikit-learn k-NN gave the same
k-NN score for the trained network and for raw pixels.

## What it learned

![A map of the test images](results/figures/cifar10_map.png)

k-NN accuracy by class: truck 85%, ship 84%, airplane 83%, automobile 83%, frog 82%, horse 80%, deer 68%, dog 66%, bird 59%,
cat 56%. Vehicles are easy; cats and dogs are each other's most common mistake. If the question is only animal or vehicle, k-NN is right
96% of the time (79% for the untrained network).

![Nearest neighbours](results/figures/cifar10_neighbours.png)

## How it was run

| | Epochs | Training time | Per epoch |
| --- | --- | --- | --- |
| GTX 1060 laptop, as a job on Resource Mesh (my own pool for sharing computers) | 1-17 | 3 h 25 min | 12 min |
| Apple M3 Pro, run directly | 18-200 | 9 h 8 min | 3 min |

- The laptop overheated, so its job was paused most of the time. That's why it looks so slow; the per-epoch times don't compare the two GPUs.
- It was planned for 300 epochs and shortened to 200 after epoch 17, with `--replan`. The config now says 200, so a new run
  follows a slightly different schedule for its first 17 epochs.
- `minutes` in the log also counts 5 h 14 min when the Mac was asleep with an empty battery, between epochs 165 and 170.

Limits: one run with one seed, on 32 px images. The scores aren't comparable to the I-JEPA paper, which trains much larger models on ImageNet.

# CPU sanity runs (Dec 14, 2026)

All runs: 4 CPU cores, no GPU, 0.8M-parameter encoder (128 wide, 4 blocks, patch 4 on
32 px images, 8x8 grid), predictor 64 wide x 2 blocks. These are pipeline checks, far too
small to say anything about JEPA quality at real scale.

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
