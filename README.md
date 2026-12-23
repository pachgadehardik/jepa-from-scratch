# jepa-from-scratch

A small, readable I-JEPA (Image Joint-Embedding Predictive Architecture) in plain PyTorch,
built to learn how JEPA training works and how it fails. About 600 lines, no framework.

**Before:** JEPA is something you read about in Meta papers and on X.
**After:** you can train one on one GPU (or a laptop CPU for the smallest run), watch the
collapse monitors, and compare against honest baselines.

## What it does

1. Masks 4 target blocks (15-20% of the image each) and keeps a large context block (85-100%)
   with the targets removed.
2. A ViT **context encoder** embeds only the visible patches.
3. A narrow ViT **predictor** gets the context embeddings plus mask tokens at the target
   positions and predicts the target embeddings.
4. The **target encoder**, an EMA copy of the context encoder, embeds the full image; its
   layer-normed outputs at the target positions are the regression targets (smooth L1).
5. Gradients update the context encoder and predictor; the target encoder follows by EMA
   (momentum 0.996 -> 1.0).

Schedules follow the I-JEPA paper (Assran et al., CVPR 2023, Appendix A): AdamW, LR warmup
1e-4 -> 1e-3 then cosine to 1e-6, weight decay 0.04 -> 0.4.

## Quick start

```bash
pip install -r requirements.txt

# Rung 0: CPU sanity run, ~10 min on 4 cores, no download
python train.py --config configs/shapes_cpu.yaml

# Rung 1: CIFAR-10 on one GPU (downloads into ./data)
python train.py --config configs/cifar10_vit_tiny.yaml
python eval.py --ckpt runs/cifar10_vit_tiny/ckpt.pt                # k-NN + linear probe
python eval.py --ckpt runs/cifar10_vit_tiny/ckpt.pt --random-init  # untrained baseline
python eval.py --ckpt runs/cifar10_vit_tiny/ckpt.pt --pixels       # raw-pixel baseline

# Collapse ablation: targets come from the online encoder *with* gradients
python train.py --config configs/shapes_cpu.yaml --set target_mode=online_grad optim.epochs=10 out_dir=runs/collapse
```

Override any config value with `--set key.subkey=value`.

| Config | Data | Encoder | Hardware |
| --- | --- | --- | --- |
| `shapes_cpu.yaml` | 8k procedural 5-shape images, 32 px | 0.8M params | CPU |
| `cifar10_vit_tiny.yaml` | CIFAR-10, 32 px, patch 4 | ViT-Tiny (192 x 12) | 1 GPU |
| `stl10_vit_small.yaml` | STL-10 100k unlabeled, 96 px, patch 8 | ViT-Small (384 x 12) | 1 x 40-48 GB GPU |
| `imagenet100_vit_small.yaml` | ImageNet-100 (ImageFolder), 224 px, patch 16 | ViT-Small | 1 x 40-48 GB GPU or more |

## What gets logged

Every `eval.every` epochs, `runs/<name>/log.jsonl` gets, for the target encoder's
average-pooled features on the test split:

- `loss`: training loss (do not trust it alone; it can fall because of collapse)
- `std_norm`: per-dimension std of L2-normalised features x sqrt(dim); falls toward 0 on collapse
- `erank`: effective rank of the feature matrix; a steady fall means dimensional collapse
- `knn`: weighted 20-NN accuracy (cosine, temperature 0.07)

Epoch 0 is the untrained network, so every run carries its own baseline.

## Layout

```
jepa/vit.py      ViT encoder + narrow predictor, fixed 2D sin-cos position embeddings
jepa/masks.py    I-JEPA multi-block masking
jepa/data.py     CIFAR-10, STL-10, ImageFolder, sklearn digits, procedural shapes
jepa/metrics.py  collapse monitors, k-NN, linear probe
train.py         training loop with LR / WD / EMA schedules, bf16 on GPU
eval.py          frozen-feature evaluation and baselines
configs/         one YAML per rung
RESULTS.md       what the CPU sanity runs produced
```

## References

- I-JEPA: Assran et al., *Self-Supervised Learning from Images with a Joint-Embedding Predictive Architecture*, CVPR 2023. https://arxiv.org/abs/2301.08243 (official code, archived: https://github.com/facebookresearch/ijepa)
- V-JEPA 2: https://arxiv.org/abs/2506.09985, code https://github.com/facebookresearch/vjepa2
- LeJEPA: Balestriero and LeCun, https://arxiv.org/abs/2511.08544, code https://github.com/rbalestr-lab/lejepa
- SADL: Sun et al., arXiv 2611.21596 (on encoder-side collapse)

This is an independent educational implementation, not affiliated with Meta.
