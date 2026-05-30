"""
TemporalFusionRanker — 下一代截面选股模型。

架构创新（相对 AdvancedRanker）：
  1. RoPE (Rotary Position Embedding) — 旋转位置编码，相对位置感知
  2. Temporal Feature Pyramid — 多尺度膨胀卷积金字塔 (d=1,2,4)
  3. Cross-Attention Gating — 三路交叉注意力门控融合
  4. Consistency Regularization — 时序平滑约束

输入: (batch, seq_len=60, n_features=30) — 窗口内已标准化
输出: (batch,) — 预测分数，用于截面排序选股
"""

from __future__ import annotations

import math

import torch
import torch.nn as nn
import torch.nn.functional as F

from .config import DEFAULT_HIDDEN, DEFAULT_NUM_FEATURES, DEFAULT_WINDOW


# ---------------------------------------------------------------------------
# Rotary Position Embedding (RoPE)
# ---------------------------------------------------------------------------


class RotaryPositionEmbedding(nn.Module):
    """旋转位置编码：将位置信息注入 Q/K，使注意力自然具备相对位置感知。"""

    def __init__(self, dim: int, max_len: int = 200):
        super().__init__()
        inv_freq = 1.0 / (10000 ** (torch.arange(0, dim, 2).float() / dim))
        self.register_buffer("inv_freq", inv_freq)
        self._max_len = max_len

    def _build_cache(self, seq_len: int, device: torch.device):
        t = torch.arange(seq_len, device=device).float()
        freqs = torch.outer(t, self.inv_freq.to(device))  # (seq_len, dim//2)
        emb = torch.cat([freqs, freqs], dim=-1)  # (seq_len, dim)
        return emb.cos(), emb.sin()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """x: (..., D) → apply rotary to last dim. Supports any leading dims."""
        seq_len = x.size(-2)
        cos, sin = self._build_cache(seq_len, x.device)
        # Broadcast: cos/sin (1, T, 1, D) for (B, nhead, T, D) or (1, T, D) for (B, T, D)
        if x.dim() == 4:
            cos = cos.unsqueeze(0).unsqueeze(0)  # (1, 1, T, D)
            sin = sin.unsqueeze(0).unsqueeze(0)
        else:
            cos = cos.unsqueeze(0)  # (1, T, D)
            sin = sin.unsqueeze(0)

        x1, x2 = x[..., ::2], x[..., 1::2]
        c1, c2 = cos[..., ::2], sin[..., ::2]
        rot1 = x1 * c1 - x2 * c2
        rot2 = x1 * c2 + x2 * c1
        return torch.stack([rot1, rot2], dim=-1).flatten(-2)


class RoPEMultiHeadAttention(nn.Module):
    """带 RoPE 的多头自注意力。"""

    def __init__(self, d_model: int, nhead: int, dropout: float = 0.1):
        super().__init__()
        self.d_model = d_model
        self.nhead = nhead
        self.head_dim = d_model // nhead
        assert d_model % nhead == 0

        self.qkv = nn.Linear(d_model, 3 * d_model)
        self.out_proj = nn.Linear(d_model, d_model)
        self.rope = RotaryPositionEmbedding(self.head_dim)
        self.dropout = nn.Dropout(dropout)
        self.scale = math.sqrt(self.head_dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        b, t, _ = x.shape
        qkv = self.qkv(x).reshape(b, t, 3, self.nhead, self.head_dim)
        q, k, v = qkv.unbind(2)  # each: (B, T, nhead, head_dim)
        q = q.transpose(1, 2)  # (B, nhead, T, head_dim)
        k = k.transpose(1, 2)
        v = v.transpose(1, 2)

        # Apply RoPE to Q and K — handles 4D input
        q = self.rope(q)
        k = self.rope(k)

        attn = (q @ k.transpose(-2, -1)) / self.scale
        attn = F.softmax(attn, dim=-1)
        attn = self.dropout(attn)

        out = (attn @ v).transpose(1, 2).reshape(b, t, self.d_model)
        return self.out_proj(out)


class RoPETransformerBlock(nn.Module):
    """Transformer block with RoPE attention + FFN."""

    def __init__(self, d_model: int, nhead: int, dim_ff: int, dropout: float = 0.1):
        super().__init__()
        self.norm1 = nn.LayerNorm(d_model)
        self.attn = RoPEMultiHeadAttention(d_model, nhead, dropout)
        self.norm2 = nn.LayerNorm(d_model)
        self.ffn = nn.Sequential(
            nn.Linear(d_model, dim_ff),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(dim_ff, d_model),
            nn.Dropout(dropout),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x + self.attn(self.norm1(x))
        x = x + self.ffn(self.norm2(x))
        return x


# ---------------------------------------------------------------------------
# Temporal Feature Pyramid
# ---------------------------------------------------------------------------


class TemporalPyramid(nn.Module):
    """多尺度膨胀卷积金字塔：d=1,2,4 分别捕捉短期/中期/长期模式。"""

    def __init__(self, n_features: int, out_dim: int, dropout: float = 0.1):
        super().__init__()
        ch = out_dim  # 每个尺度的通道数 = out_dim
        # GroupNorm 在 AMP 下比 BatchNorm1d 更稳（BatchNorm 易在 fp16 下溢出）
        gn = min(32, ch)
        self.branches = nn.ModuleList([
            nn.Sequential(
                nn.Conv1d(n_features, ch, kernel_size=3, dilation=1, padding=1),
                nn.GroupNorm(gn, ch),
                nn.SiLU(),
                nn.Conv1d(ch, ch, kernel_size=3, dilation=1, padding=1),
                nn.GroupNorm(gn, ch),
                nn.SiLU(),
            ),
            nn.Sequential(
                nn.Conv1d(n_features, ch, kernel_size=3, dilation=2, padding=2),
                nn.GroupNorm(gn, ch),
                nn.SiLU(),
                nn.Conv1d(ch, ch, kernel_size=3, dilation=2, padding=2),
                nn.GroupNorm(gn, ch),
                nn.SiLU(),
            ),
            nn.Sequential(
                nn.Conv1d(n_features, ch, kernel_size=3, dilation=4, padding=4),
                nn.GroupNorm(gn, ch),
                nn.SiLU(),
                nn.Conv1d(ch, ch, kernel_size=3, dilation=4, padding=4),
                nn.GroupNorm(gn, ch),
                nn.SiLU(),
            ),
        ])
        # Scale attention: 学习每个尺度的权重
        self.scale_attn = nn.Sequential(
            nn.Linear(ch * 3, 3),
            nn.Softmax(dim=-1),
        )
        self.fusion = nn.Sequential(
            nn.Linear(ch * 3, out_dim),
            nn.LayerNorm(out_dim),
            nn.GELU(),
            nn.Dropout(dropout),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """x: (B, T, F) → (B, out_dim)"""
        x_conv = x.transpose(1, 2)  # (B, F, T)
        ch = self.branches[0][0].out_channels  # = out_dim

        branch_outs = []
        for branch in self.branches:
            out = branch(x_conv)  # (B, ch, T)
            # Global average + max pool
            avg = out.mean(dim=2)  # (B, ch)
            mx, _ = out.max(dim=2)  # (B, ch)
            branch_outs.append(avg + mx)  # (B, ch)

        concat = torch.cat(branch_outs, dim=-1)  # (B, ch*3)

        # Scale attention weighting
        weights = self.scale_attn(concat)  # (B, 3)
        stacked = torch.stack(branch_outs, dim=1)  # (B, 3, ch)
        weighted = (stacked * weights.unsqueeze(2)).sum(dim=1)  # (B, ch)

        return self.fusion(concat)


# ---------------------------------------------------------------------------
# Cross-Attention Gating
# ---------------------------------------------------------------------------


class CrossAttentionGate(nn.Module):
    """三路交叉注意力门控融合：让每路特征关注其他路的信息。"""

    def __init__(self, dims: list[int], fused_dim: int, dropout: float = 0.1):
        super().__init__()
        self.n_branches = len(dims)
        total = sum(dims)

        # Project all branches to same dim for cross-attention
        self.proj = nn.ModuleList([nn.Linear(d, fused_dim) for d in dims])

        # Cross-attention: each branch attends to others
        self.cross_attn = nn.MultiheadAttention(
            fused_dim, num_heads=4, dropout=dropout, batch_first=True,
        )
        self.norm = nn.LayerNorm(fused_dim)

        # Gating
        self.gate = nn.Sequential(
            nn.Linear(fused_dim * self.n_branches, fused_dim),
            nn.Sigmoid(),
        )
        self.out_proj = nn.Linear(fused_dim * self.n_branches, fused_dim)

    def forward(self, branches: list[torch.Tensor]) -> torch.Tensor:
        """branches: list of (B, dim_i) → (B, fused_dim)"""
        projected = [self.proj[i](b).unsqueeze(1) for i, b in enumerate(branches)]
        stacked = torch.cat(projected, dim=1)  # (B, n_branches, fused_dim)

        # Self-attention across branches
        attn_out, _ = self.cross_attn(stacked, stacked, stacked)
        attn_out = self.norm(attn_out + stacked)

        # Flatten and gate
        flat = attn_out.reshape(attn_out.size(0), -1)  # (B, fused * n)
        gate_weight = self.gate(flat)  # (B, fused)
        # Apply gate per branch: (B, fused) → (B, 1, fused) → broadcast
        gated = attn_out * gate_weight.unsqueeze(1)  # (B, n, fused)
        flat_gated = gated.reshape(gated.size(0), -1)  # (B, fused * n)
        return self.out_proj(flat_gated)


# ---------------------------------------------------------------------------
# Main Model
# ---------------------------------------------------------------------------


class TemporalFusionRanker(nn.Module):
    """
    下一代截面选股模型。

    输入: (batch, seq_len=60, n_features=30) — 窗口内已标准化
    输出: (batch,) — 预测分数，用于截面排序

    架构:
      ┌──────────────────────────────────────────────┐
      │ Branch 1: Patch Transformer + RoPE          │
      │   Patch(12) → RoPE → 2-Layer Transformer   │
      │   → [CLS] → h1                              │
      ├──────────────────────────────────────────────┤
      │ Branch 2: Temporal Feature Pyramid          │
      │   Dilated Conv d=1,2,4 + Scale Attention    │
      │   → h2                                      │
      ├──────────────────────────────────────────────┤
      │ Branch 3: GRU Auxiliary                     │
      │   2-Layer GRU → last hidden → h3            │
      ├──────────────────────────────────────────────┤
      │ Fusion: Cross-Attention Gating              │
      │   → Deep FNN (LayerNorm + GELU)             │
      │   → tanh output                             │
      └──────────────────────────────────────────────┘
    """

    def __init__(
        self,
        n_features: int = DEFAULT_NUM_FEATURES,
        hidden_dim: int = DEFAULT_HIDDEN,
        window: int = DEFAULT_WINDOW,
        dropout: float = 0.2,
        nhead: int = 4,
        num_transformer_layers: int = 2,
        patch_len: int = 12,
    ):
        super().__init__()
        self.n_features = n_features
        self.hidden_dim = hidden_dim
        self.window = window

        # --- Branch 1: Patch Transformer + RoPE ---
        self.patch_proj = nn.Linear(n_features * patch_len, hidden_dim)
        self.patch_norm = nn.LayerNorm(hidden_dim)
        self.pos_embed = nn.Parameter(torch.zeros(1, 1, hidden_dim))
        nn.init.trunc_normal_(self.pos_embed, std=0.02)

        self.transformer_blocks = nn.ModuleList([
            RoPETransformerBlock(
                hidden_dim, nhead,
                dim_ff=hidden_dim * 4,
                dropout=dropout,
            )
            for _ in range(num_transformer_layers)
        ])
        self.cls_token = nn.Parameter(torch.zeros(1, 1, hidden_dim))
        nn.init.trunc_normal_(self.cls_token, std=0.02)
        self.patch_len = patch_len

        # --- Branch 2: Temporal Feature Pyramid ---
        self.pyramid = TemporalPyramid(n_features, hidden_dim, dropout)

        # --- Branch 3: GRU ---
        gru_hidden = hidden_dim // 2
        self.gru = nn.GRU(
            input_size=n_features,
            hidden_size=gru_hidden,
            num_layers=2,
            batch_first=True,
            dropout=0.1,
        )

        # --- Fusion ---
        self.fusion = CrossAttentionGate(
            dims=[hidden_dim, hidden_dim, gru_hidden],
            fused_dim=hidden_dim,
            dropout=dropout,
        )

        # --- Deep FNN ---
        fnn_dims = (hidden_dim * 2, hidden_dim, hidden_dim // 2)
        fnn_layers: list[nn.Module] = [nn.Dropout(dropout)]
        cur_in = hidden_dim
        for out_dim in fnn_dims:
            fnn_layers.extend([
                nn.Linear(cur_in, out_dim),
                nn.LayerNorm(out_dim),
                nn.GELU(),
                nn.Dropout(dropout),
            ])
            cur_in = out_dim
        fnn_layers.append(nn.Linear(cur_in, 1))
        self.fnn = nn.Sequential(*fnn_layers)

    def _patch_embed(self, x: torch.Tensor) -> torch.Tensor:
        """x: (B, T, F) → (B, num_patches, hidden_dim)"""
        b, t, f = x.shape
        # Pad to multiple of patch_len
        remainder = (-t) % self.patch_len
        if remainder > 0:
            x = torch.cat([x.new_zeros(b, remainder, f), x], dim=1)
        n = x.shape[1]
        x = x.reshape(b, n // self.patch_len, -1)  # (B, P, F*patch_len)
        x = self.patch_proj(x)
        x = self.patch_norm(x) + self.pos_embed
        return x

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        b, t, f = x.shape
        assert x.dim() == 3
        assert x.size(-1) == self.n_features

        # Branch 1: Patch Transformer + RoPE
        patches = self._patch_embed(x)  # (B, P, H)
        cls = self.cls_token.expand(b, -1, -1)
        x_t = torch.cat([cls, patches], dim=1)  # (B, P+1, H)
        for block in self.transformer_blocks:
            x_t = block(x_t)
        h1 = x_t[:, 0, :]  # CLS token: (B, H)

        # Branch 2: Temporal Feature Pyramid
        h2 = self.pyramid(x)  # (B, H)

        # Branch 3: GRU
        _, h_gru = self.gru(x)
        h3 = h_gru[-1]  # (B, H/2)

        # Fusion
        fused = self.fusion([h1, h2, h3])  # (B, H)

        # FNN + tanh
        return torch.tanh(self.fnn(fused).squeeze(-1))


# ---------------------------------------------------------------------------
# Smoke test
# ---------------------------------------------------------------------------


def count_parameters(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


def _smoke_test(batch_size: int = 8, device: str = "cpu") -> None:
    window = DEFAULT_WINDOW
    n_features = DEFAULT_NUM_FEATURES
    x = torch.randn(batch_size, window, n_features, device=device)

    model = TemporalFusionRanker(n_features=n_features, window=window).to(device)
    model.eval()
    n_params = count_parameters(model)

    with torch.no_grad():
        scores = model(x)

    assert scores.shape == (batch_size,), f"输出形状错误: {scores.shape}"
    print(f"[TemporalFusionRanker] 参数量: {n_params:,}")
    print(f"[TemporalFusionRanker] 输入: {tuple(x.shape)} -> 输出: {tuple(scores.shape)}")
    print(f"[TemporalFusionRanker] 分数样例: {scores[:3].tolist()}")


if __name__ == "__main__":
    _smoke_test(device="cuda" if torch.cuda.is_available() else "cpu")
