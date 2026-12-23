"""I-JEPA multi-block masking.

Per batch: sample M target blocks (each covering 15-20% of the image by default,
aspect ratio 0.75-1.5) and one large context block (85-100%, square). Target
patches are removed from the context, so the encoder never sees what it must
predict. Block *sizes* are shared across the batch (so tensors stack), block
*positions* differ per image. Index lists are truncated to the shortest one in
the batch so they can be stacked.
"""
import math
import random

import torch


def _block_size(grid, scale, aspect, rng):
    s = rng.uniform(*scale)
    a = math.exp(rng.uniform(math.log(aspect[0]), math.log(aspect[1])))
    n = s * grid * grid
    h = max(1, min(grid, round(math.sqrt(n * a))))
    w = max(1, min(grid, round(math.sqrt(n / a))))
    return h, w


def _block_indices(grid, h, w, rng):
    top = rng.randint(0, grid - h)
    left = rng.randint(0, grid - w)
    return {(top + i) * grid + (left + j) for i in range(h) for j in range(w)}


def sample_masks(batch_size, grid, num_targets=4, target_scale=(0.15, 0.2), target_aspect=(0.75, 1.5),
                 context_scale=(0.85, 1.0), min_keep=4, rng=None):
    """Returns ctx_idx (B, Kc) and a list of num_targets tensors of shape (B, Kt)."""
    rng = rng or random
    th, tw = _block_size(grid, target_scale, target_aspect, rng)
    ch, cw = _block_size(grid, context_scale, (1.0, 1.0), rng)
    ctx_all, tgt_all = [], []
    for _ in range(batch_size):
        for _attempt in range(20):
            targets = [_block_indices(grid, th, tw, rng) for _ in range(num_targets)]
            union = set().union(*targets)
            ctx = _block_indices(grid, ch, cw, rng) - union
            if len(ctx) >= min_keep:
                break
        ctx_all.append(sorted(ctx))
        tgt_all.append([sorted(t) for t in targets])
    k_ctx = min(len(c) for c in ctx_all)
    # Random subset (not the first k) so truncation does not bias toward the top-left.
    ctx_idx = torch.tensor([sorted(rng.sample(c, k_ctx)) for c in ctx_all], dtype=torch.long)
    tgt_idx = [torch.tensor([t[m] for t in tgt_all], dtype=torch.long) for m in range(num_targets)]
    return ctx_idx, tgt_idx
