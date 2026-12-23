"""Vision Transformer encoder and the JEPA predictor.

Both use fixed 2D sin-cos position embeddings, as in I-JEPA, so the predictor
can be told *where* to predict without seeing the target pixels.
"""
import math

import torch
import torch.nn as nn
import torch.nn.functional as F


def sincos_pos_embed(dim: int, grid: int) -> torch.Tensor:
    """Fixed 2D sin-cos position embedding, shape (grid*grid, dim)."""
    assert dim % 4 == 0, "embedding dim must be divisible by 4"
    ys, xs = torch.meshgrid(torch.arange(grid, dtype=torch.float32),
                            torch.arange(grid, dtype=torch.float32), indexing="ij")
    quarter = dim // 4
    omega = 1.0 / (10000 ** (torch.arange(quarter, dtype=torch.float32) / quarter))
    out = []
    for coord in (ys.flatten(), xs.flatten()):
        angles = coord[:, None] * omega[None, :]
        out += [torch.sin(angles), torch.cos(angles)]
    return torch.cat(out, dim=1)


class Attention(nn.Module):
    def __init__(self, dim, heads):
        super().__init__()
        self.heads = heads
        self.qkv = nn.Linear(dim, dim * 3)
        self.proj = nn.Linear(dim, dim)

    def forward(self, x):
        B, N, D = x.shape
        q, k, v = self.qkv(x).reshape(B, N, 3, self.heads, D // self.heads).permute(2, 0, 3, 1, 4)
        x = F.scaled_dot_product_attention(q, k, v)
        return self.proj(x.transpose(1, 2).reshape(B, N, D))


class Block(nn.Module):
    def __init__(self, dim, heads, mlp_ratio=4.0):
        super().__init__()
        self.norm1 = nn.LayerNorm(dim)
        self.attn = Attention(dim, heads)
        self.norm2 = nn.LayerNorm(dim)
        hidden = int(dim * mlp_ratio)
        self.mlp = nn.Sequential(nn.Linear(dim, hidden), nn.GELU(), nn.Linear(hidden, dim))

    def forward(self, x):
        x = x + self.attn(self.norm1(x))
        return x + self.mlp(self.norm2(x))


def gather_tokens(x: torch.Tensor, idx: torch.Tensor) -> torch.Tensor:
    """x: (B, N, D), idx: (B, K) -> (B, K, D)."""
    return torch.gather(x, 1, idx.unsqueeze(-1).expand(-1, -1, x.size(-1)))


def _init_weights(m):
    if isinstance(m, nn.Linear):
        nn.init.trunc_normal_(m.weight, std=0.02)
        if m.bias is not None:
            nn.init.zeros_(m.bias)
    elif isinstance(m, nn.LayerNorm):
        nn.init.ones_(m.weight)
        nn.init.zeros_(m.bias)


class ViTEncoder(nn.Module):
    """Plain ViT. With keep_idx it only processes the visible (context) patches."""

    def __init__(self, img_size=32, patch_size=4, in_chans=3, dim=192, depth=6, heads=3, mlp_ratio=4.0):
        super().__init__()
        assert img_size % patch_size == 0
        self.grid = img_size // patch_size
        self.num_patches = self.grid ** 2
        self.dim = dim
        self.patch_embed = nn.Conv2d(in_chans, dim, kernel_size=patch_size, stride=patch_size)
        self.register_buffer("pos", sincos_pos_embed(dim, self.grid)[None], persistent=False)
        self.blocks = nn.ModuleList([Block(dim, heads, mlp_ratio) for _ in range(depth)])
        self.norm = nn.LayerNorm(dim)
        self.apply(_init_weights)

    def embed_patches(self, imgs):
        if imgs.device.type != "mps":
            return self.patch_embed(imgs).flatten(2).transpose(1, 2)
        # The same sums as a matrix product: on a Mac's GPU, PyTorch 2.5 can't train the convolution
        # ("view size is not compatible with input tensor's size and stride").
        g, p = self.grid, self.patch_embed.kernel_size[0]
        patches = imgs.reshape(len(imgs), -1, g, p, g, p).permute(0, 2, 4, 1, 3, 5).flatten(3).flatten(1, 2)
        return F.linear(patches, self.patch_embed.weight.flatten(1), self.patch_embed.bias)

    def forward(self, imgs, keep_idx=None):
        x = self.embed_patches(imgs) + self.pos  # (B, N, D)
        if keep_idx is not None:
            x = gather_tokens(x, keep_idx)
        for blk in self.blocks:
            x = blk(x)
        return self.norm(x)


class Predictor(nn.Module):
    """Narrow transformer that predicts target-patch embeddings from context embeddings.

    It gets the context tokens plus one learned mask token per target position
    (mask token + that position's embedding), and outputs predictions for the
    mask tokens only.
    """

    def __init__(self, grid, enc_dim=192, pred_dim=96, depth=4, heads=3, mlp_ratio=4.0):
        super().__init__()
        self.proj_in = nn.Linear(enc_dim, pred_dim)
        self.mask_token = nn.Parameter(torch.zeros(1, 1, pred_dim))
        self.register_buffer("pos", sincos_pos_embed(pred_dim, grid)[None], persistent=False)
        self.blocks = nn.ModuleList([Block(pred_dim, heads, mlp_ratio) for _ in range(depth)])
        self.norm = nn.LayerNorm(pred_dim)
        self.proj_out = nn.Linear(pred_dim, enc_dim)
        self.apply(_init_weights)
        nn.init.trunc_normal_(self.mask_token, std=0.02)

    def forward(self, ctx, ctx_idx, tgt_idx):
        """ctx: (B, Kc, D_enc), ctx_idx: (B, Kc), tgt_idx: (B, Kt) -> (B, Kt, D_enc)."""
        B = ctx.size(0)
        pos = self.pos.expand(B, -1, -1)
        x = self.proj_in(ctx) + gather_tokens(pos, ctx_idx)
        m = self.mask_token.expand(B, tgt_idx.size(1), -1) + gather_tokens(pos, tgt_idx)
        x = torch.cat([x, m], dim=1)
        for blk in self.blocks:
            x = blk(x)
        x = self.norm(x[:, ctx.size(1):])
        return self.proj_out(x)
