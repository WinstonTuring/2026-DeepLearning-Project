"""
新一代截面选股模型 — Transformer + GRU 双路 + 多尺度池化。

设计思路：
  1. Patch 级 Transformer — 将 60 日窗口切为 5 段 patch，捕捉中期模式
  2. 多尺度时序池化 — 最新/最强/最弱 三路池化，让模型关注不同信号
  3. GRU 辅助分支 — 保留长程依赖
  4. 交叉注意力门控 — FNN 学习如何融合三路信息
  5. tanh 输出 + 截面正则 — 分数范围约束 + 截面对比损失
"""

from __future__ import annotations

import math

import torch
import torch.nn as nn

from .config import DEFAULT_HIDDEN, DEFAULT_NUM_FEATURES, DEFAULT_WINDOW


# ---------------------------------------------------------------------------
# 基础组件
# ---------------------------------------------------------------------------


class PatchEmbedding(nn.Module):
    """将连续窗口切为 patch 并嵌入。
    输入: (B, seq, F) → (B, num_patches, patch_dim)
    """

    def __init__(self, n_features: int, patch_len: int, embed_dim: int):
        super().__init__()
        self.patch_len = patch_len
        self.proj = nn.Sequential(
            nn.Linear(n_features * patch_len, embed_dim),
            nn.LayerNorm(embed_dim),
        )
        self.pos_embed = nn.Parameter(torch.zeros(1, 1, embed_dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        b, seq, f = x.shape
        # pad to multiple of patch_len
        remainder = (-seq) % self.patch_len
        if remainder > 0:
            x = torch.cat([x.new_zeros(b, remainder, f), x], dim=1)
        # fold: (B, seq+pad, F) → (B, num_patches, F*patch_len)
        n = x.shape[1]
        x = x.reshape(b, n // self.patch_len, -1)
        out = self.proj(x) + self.pos_embed
        return out


class PositionalEncoding(nn.Module):
    """Sinusoidal positional encoding."""

    def __init__(self, dim: int, max_len: int = 200):
        super().__init__()
        pe = torch.zeros(max_len, dim)
        pos = torch.arange(max_len).unsqueeze(1)
        div_term = torch.exp(torch.arange(0, dim, 2) * -(math.log(10000.0) / dim))
        pe[:, 0::2] = torch.sin(pos * div_term)
        pe[:, 1::2] = torch.cos(pos * div_term)
        self.register_buffer("pe", pe)

    def forward(self, x):
        return x + self.pe[: x.size(1)]


# ---------------------------------------------------------------------------
# 主模型
# ---------------------------------------------------------------------------


class AdvancedRanker(nn.Module):
    """
    新一代选股模型架构。

    输入: (batch, seq_len=60, n_features) — 窗口内已标准化
    输出: (batch,) — 预测分数，用于截面排序

    架构:
      ┌──────────────────────────────────────────┐
      │  Branch 1: Patch Transformer             │
      │    Patch(12) → 2-Layer Transformer       │
      │    → [CLS] token → h1                    │
      ├──────────────────────────────────────────┤
      │  Branch 2: Multi-Scale Temporal Pooling  │
      │    Max / Min / Last / Mean → concat      │
      │    → MLP → h2                            │
      ├──────────────────────────────────────────┤
      │  Branch 3: GRU Auxiliary                 │
      │    2-Layer GRU → last hidden → h3        │
      ├──────────────────────────────────────────┤
      │  Fusion: Concat → Gated Cross-Attention  │
      │    → Deep FNN (LayerNorm + GELU)         │
      │    → tanh output                         │
      └──────────────────────────────────────────┘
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

        # --- Branch 1: Patch Transformer ---
        self.patch_embed = PatchEmbedding(n_features, patch_len, hidden_dim)
        self.pos_enc = PositionalEncoding(hidden_dim)
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=hidden_dim,
            nhead=nhead,
            dim_feedforward=hidden_dim * 4,
            dropout=dropout,
            batch_first=True,
            activation="gelu",
        )
        self.transformer = nn.TransformerEncoder(encoder_layer, num_layers=num_transformer_layers)
        self.cls_token = nn.Parameter(torch.zeros(1, 1, hidden_dim))
        nn.init.trunc_normal_(self.cls_token, std=0.02)

        # --- Branch 2: Multi-Scale Temporal Pooling ---
        self.temporal_mlp = nn.Sequential(
            nn.Linear(n_features * 4, hidden_dim),  # 4 pool types
            nn.LayerNorm(hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, hidden_dim),
        )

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
        fusion_in = hidden_dim + hidden_dim + gru_hidden  # cls + temporal + gru
        self.ln_fusion = nn.LayerNorm(fusion_in)

        # Gated cross-feature interaction
        self.gate = nn.Sequential(
            nn.Linear(fusion_in, fusion_in),
            nn.Sigmoid(),
        )

        # Deep FNN
        fnn_dims = (hidden_dim * 2, hidden_dim, hidden_dim // 2)
        fnn_layers: list[nn.Module] = [nn.Dropout(dropout)]
        cur_in = fusion_in  # from gate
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

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        b, t, f = x.shape
        assert x.dim() == 3
        assert x.size(-1) == self.n_features

        # Branch 1: Patch Transformer
        patches = self.patch_embed(x)  # (B, P, H)
        patches = self.pos_enc(patches)
        cls = self.cls_token.expand(b, -1, -1)
        x_t = torch.cat([cls, patches], dim=1)  # (B, P+1, H)
        x_t = self.transformer(x_t)
        h1 = x_t[:, 0, :]  # CLS token: (B, H)

        # Branch 2: Multi-Scale Temporal Pooling
        h_last = x[:, -1, :]  # (B, F) — 最新时刻
        h_max, _ = x.max(dim=1)  # (B, F) — 最强信号
        h_min, _ = x.min(dim=1)  # (B, F) — 最弱信号
        h_mean = x.mean(dim=1)  # (B, F) — 均值
        h_cat = torch.cat([h_last, h_max, h_min, h_mean], dim=-1)  # (B, 4F)
        h2 = self.temporal_mlp(h_cat)  # (B, H)

        # Branch 3: GRU
        _, h_gru = self.gru(x)
        h3 = h_gru[-1]  # (B, H/2)

        # Fusion
        combined = torch.cat([h1, h2, h3], dim=-1)  # (B, 3H)
        combined = self.ln_fusion(combined)
        gated = combined * self.gate(combined)  # cross-feature gating
        out = self.fnn(gated)

        return torch.tanh(out).squeeze(-1)


# ---------------------------------------------------------------------------
# IC-感知损失函数
# ---------------------------------------------------------------------------


class ICLoss(nn.Module):
    """
    截面感知损失函数。

    组合三项：
      1. Huber 回归损失（点级拟合）
      2. 截面排序损失（最大化同 batch 内 rank correlation）
      3. 截面方差正则（防止分数塌缩）

    L = huber - alpha * ic_proxy + beta * (1 - pred_var)

    ic_proxy: 用 pairwise 方式近似 IC（可导）
    """

    def __init__(
        self,
        delta: float = 1.0,
        ic_weight: float = 0.5,
        var_weight: float = 0.01,
        reduction: str = "mean",
    ):
        super().__init__()
        self.delta = delta
        self.ic_weight = ic_weight
        self.var_weight = var_weight
        self.reduction = reduction
        self.huber = nn.HuberLoss(delta=delta, reduction=reduction)

    def forward(self, pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        # 1. Huber loss
        loss = self.huber(pred, target)

        # 2. IC proxy: pairwise ranking loss
        # For each pair (i,j), if target_i > target_j, pred_i should > pred_j
        # Use a mini pairwise sample to keep memory OK
        n = pred.size(0)
        if n > 256:
            idx = torch.randperm(n, device=pred.device)[:256]
            pred = pred[idx]
            target = target[idx]
            n = pred.size(0)

        # expand to pairwise
        diff_t = target.unsqueeze(0) - target.unsqueeze(1)  # (N, N)
        diff_p = pred.unsqueeze(0) - pred.unsqueeze(1)  # (N, N)
        # agreement: same sign → product > 0
        agreement = torch.sigmoid(diff_t * diff_p * 10)  # (N, N)
        # exclude diagonal
        mask = ~torch.eye(n, dtype=torch.bool, device=pred.device)
        ic_proxy = agreement[mask].mean() - 1.0  # negative → want to maximize

        # 3. Variance regularizer
        pred_var = pred.var()

        loss = loss - self.ic_weight * ic_proxy - self.var_weight * pred_var
        return loss


# ---------------------------------------------------------------------------
# 导出
# ---------------------------------------------------------------------------


def count_parameters(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


def _smoke_test(batch_size: int = 8, device: str = "cpu") -> None:
    window = DEFAULT_WINDOW
    n_features = DEFAULT_NUM_FEATURES
    x = torch.randn(batch_size, window, n_features, device=device)

    model = AdvancedRanker(n_features=n_features, window=window).to(device)
    model.eval()
    n_params = count_parameters(model)

    with torch.no_grad():
        scores = model(x)

    assert scores.shape == (batch_size,), f"输出形状错误: {scores.shape}"
    print(f"[AdvancedRanker] 参数量: {n_params:,}")
    print(f"[AdvancedRanker] 输入: {tuple(x.shape)} -> 输出: {tuple(scores.shape)}")
    print(f"[AdvancedRanker] 分数样例: {scores[:3].tolist()}")

    # Test IC Loss
    loss_fn = ICLoss()
    y = torch.randn(batch_size, device=device)
    loss = loss_fn(scores, y)
    print(f"[ICLoss] loss={loss.item():.6f}")


if __name__ == "__main__":
    _smoke_test(device="cuda" if torch.cuda.is_available() else "cpu")