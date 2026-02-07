"""
Vision Projection Layers — bridge vision encoder features to language model
embedding space.

Three projection strategies are provided:

* **baseline** — ``nn.Linear`` + ``LayerNorm`` (built in ``DeepSpeedViLModel``).
* **vit** — a single CLIP encoder layer followed by linear projection.
* **perceiver** — a perceiver cross-attention block with 256 learned queries and
  2-D sinusoidal positional embeddings (adopted from QWen-CLIP).
"""

import math

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn
from torch.nn.init import trunc_normal_
from transformers.models.clip.modeling_clip import CLIPEncoderLayer


class VisProjection_vit(nn.Module):
    """CLIP encoder layer + linear projection to language dimension.

    Args:
        vis_config: Vision encoder config (CLIPVisionConfig-like).
        lang_dim: Target language-model hidden size.
    """

    def __init__(self, vis_config, lang_dim: int):
        super().__init__()
        self.vis_layer = CLIPEncoderLayer(vis_config)
        self.projection = nn.Sequential(
            nn.Linear(vis_config.hidden_size, lang_dim),
            nn.LayerNorm(lang_dim, eps=1e-12),
        )

    def forward(self, vis_input: torch.Tensor) -> torch.Tensor:
        vis_feature = self.vis_layer(vis_input, None, None)[0]
        return self.projection(vis_feature)


# ── Positional embedding helpers (adopted from QWen-CLIP / MAE) ────────────


def get_abs_pos(abs_pos: torch.Tensor, tgt_size: int) -> torch.Tensor:
    """Resize positional embeddings via bicubic interpolation."""
    src_size = int(math.sqrt(abs_pos.size(0)))
    tgt_size = int(math.sqrt(tgt_size))
    dtype = abs_pos.dtype
    if src_size != tgt_size:
        return (
            F.interpolate(
                abs_pos.float().reshape(1, src_size, src_size, -1).permute(0, 3, 1, 2),
                size=(tgt_size, tgt_size),
                mode="bicubic",
                align_corners=False,
            )
            .permute(0, 2, 3, 1)
            .flatten(0, 2)
            .to(dtype=dtype)
        )
    return abs_pos


def get_2d_sincos_pos_embed(embed_dim: int, grid_size: int, cls_token: bool = False):
    """Generate 2-D sin-cos positional embeddings."""
    grid_h = np.arange(grid_size, dtype=np.float32)
    grid_w = np.arange(grid_size, dtype=np.float32)
    grid = np.meshgrid(grid_w, grid_h)
    grid = np.stack(grid, axis=0).reshape([2, 1, grid_size, grid_size])
    pos_embed = _get_2d_sincos_pos_embed_from_grid(embed_dim, grid)
    if cls_token:
        pos_embed = np.concatenate([np.zeros([1, embed_dim]), pos_embed], axis=0)
    return pos_embed


def _get_2d_sincos_pos_embed_from_grid(embed_dim: int, grid):
    assert embed_dim % 2 == 0
    emb_h = _get_1d_sincos_pos_embed_from_grid(embed_dim // 2, grid[0])
    emb_w = _get_1d_sincos_pos_embed_from_grid(embed_dim // 2, grid[1])
    return np.concatenate([emb_h, emb_w], axis=1)


def _get_1d_sincos_pos_embed_from_grid(embed_dim: int, pos):
    assert embed_dim % 2 == 0
    omega = np.arange(embed_dim // 2, dtype=np.float32)
    omega /= embed_dim / 2.0
    omega = 1.0 / 10000**omega
    pos = pos.reshape(-1)
    out = np.einsum("m,d->md", pos, omega)
    return np.concatenate([np.sin(out), np.cos(out)], axis=1)


class VisProjection_perceiver(nn.Module):
    """Perceiver cross-attention projection.

    Uses 256 learned query tokens that attend to vision features through
    multi-head attention, producing a fixed-size representation in language
    embedding space.

    Args:
        vis_config: Vision encoder config (CLIPVisionConfig-like).
        lang_dim: Target language-model hidden size.
    """

    def __init__(self, vis_config, lang_dim: int):
        super().__init__()
        grid_size = 16
        self.num_queries = grid_size**2
        self.embed_dim = lang_dim
        self.num_heads = lang_dim // 128

        self.pos_embed = nn.Parameter(
            torch.from_numpy(get_2d_sincos_pos_embed(lang_dim, grid_size)).float()
        ).requires_grad_(False)

        self.query = nn.Parameter(torch.zeros(self.num_queries, lang_dim))
        trunc_normal_(self.query, std=0.02)

        self.kv_proj = nn.Linear(vis_config.hidden_size, lang_dim)
        self.attn = nn.MultiheadAttention(lang_dim, self.num_heads)
        self.ln_q = nn.LayerNorm(lang_dim, eps=1e-12)
        self.ln_kv = nn.LayerNorm(lang_dim, eps=1e-12)
        self.projection = nn.Sequential(
            nn.LayerNorm(lang_dim, eps=1e-12),
            nn.Linear(lang_dim, lang_dim),
        )
        self.apply(self._init_weights)

    @staticmethod
    def _init_weights(m):
        if isinstance(m, nn.Linear):
            trunc_normal_(m.weight, std=0.02)
            if m.bias is not None:
                nn.init.constant_(m.bias, 0)
        elif isinstance(m, nn.LayerNorm):
            nn.init.constant_(m.bias, 0)
            nn.init.constant_(m.weight, 1.0)

    def forward(self, x: torch.Tensor, attn_mask=None) -> torch.Tensor:
        pos_embed = get_abs_pos(self.pos_embed, x.size(1))
        x = x[:, 1:, :]  # remove CLS token
        x = self.kv_proj(x)
        x = self.ln_kv(x).permute(1, 0, 2)

        N = x.shape[1]
        q = self.ln_q(self.query)
        out = self.attn(
            self._repeat(q, N) + self.pos_embed.unsqueeze(1),
            x + pos_embed.unsqueeze(1),
            x,
            attn_mask=attn_mask,
        )[0]
        return self.projection(out.permute(1, 0, 2))

    def _repeat(self, query: torch.Tensor, N: int) -> torch.Tensor:
        return query.unsqueeze(1).repeat(1, N, 1)
