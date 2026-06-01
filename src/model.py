# type: ignore
from __future__ import annotations

import argparse
from typing import Literal

import torch
import torch.nn as nn

from .config import DEFAULT_HIDDEN, DEFAULT_NUM_FEATURES, DEFAULT_WINDOW  # noqa: F401

class CrossSectionalRanker(nn.Module):
    """
    双路时序编码融合 — GRU + 多尺度卷积 + 注意力池化 + FNN。

    输入: (batch, seq_len=60, n_features) — 窗口内已标准化
    输出: (batch,) — 预测分数，用于截面排序选股

    架构:
      1. GRU 分支 — 捕捉长程时序依赖
      2. 多尺度 Conv1D 分支 (k=3,5,9) + 注意力池化 — 捕捉局部多尺度模式
      3. 双路拼接 + LayerNorm
      4. 深层 FNN (LayerNorm + GELU) — 学习特征非线性交互
      5. tanh 输出 — 约束分数范围，防止极端值影响排名
    """

    def __init__(
        self,
        n_features: int = DEFAULT_NUM_FEATURES,
        hidden_dim: int = DEFAULT_HIDDEN,
        window: int = DEFAULT_WINDOW,
        dropout: float = 0.25,
    ):
        super().__init__()
        self.n_features = n_features
        self.hidden_dim = hidden_dim
        self.window = window

        conv_ch = min(hidden_dim // 2, 64)
        fusion_ch = conv_ch * 3  # 3 scales
        combined = hidden_dim + fusion_ch

        # --- GRU 分支 ---
        self.gru = nn.GRU(
            input_size=n_features,
            hidden_size=hidden_dim,
            num_layers=2,
            batch_first=True,
            dropout=0.2,
        )

        # --- 多尺度 Conv1D 分支 ---
        self.conv_scales = nn.ModuleList([
            nn.Sequential(
                nn.Conv1d(n_features, conv_ch, kernel_size=k, padding=k - 1),
                nn.SiLU(),
            )
            for k in [3, 5, 9]
        ])
        self.conv_fusion = nn.Sequential(
            nn.Conv1d(fusion_ch, fusion_ch, kernel_size=1),
            nn.SiLU(),
        )

        # --- 注意力池化（用最新时刻加权全时序）---
        self.attn_proj = nn.Sequential(
            nn.Linear(n_features, fusion_ch),
            nn.Tanh(),
        )

        # --- 拼接后 LayerNorm ---
        self.ln_combine = nn.LayerNorm(combined)

        # --- 深层 FNN ---
        fnn_in = combined
        fnn_dims = (max(fnn_in * 2, 512), fnn_in, max(fnn_in // 2, 128))
        fnn_layers: list[nn.Module] = []
        for out_dim in fnn_dims:
            fnn_layers.extend([
                nn.Linear(fnn_in, out_dim),
                nn.LayerNorm(out_dim),
                nn.GELU(),
                nn.Dropout(dropout),
            ])
            fnn_in = out_dim
        fnn_layers.append(nn.Linear(fnn_in, 1))
        self.fnn = nn.Sequential(*fnn_layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: (batch, seq_len, n_features)
        if x.dim() != 3:
            raise ValueError(f"期望输入形状 (batch, seq_len, n_features)，收到 {tuple(x.shape)}")
        if x.size(-1) != self.n_features:
            raise ValueError(
                f"特征维数不匹配: 模型 n_features={self.n_features}, 输入={x.size(-1)}"
            )

        b, t, f = x.shape

        # GRU 分支 → 取最后时刻隐状态
        _, h_n = self.gru(x)
        gru_out = h_n[-1]  # (b, hidden_dim)

        # Conv 分支
        x_conv = x.transpose(1, 2)  # (b, f, t)
        scales: list[torch.Tensor] = []
        for conv in self.conv_scales:
            out = conv(x_conv)  # (b, ch, t+k-1)
            out = out[:, :, :t]  # 截断前缀补零
            scales.append(out)
        fused = self.conv_fusion(torch.cat(scales, dim=1))  # (b, fusion_ch, t)

        # 注意力池化
        last_feat = x[:, -1, :]  # (b, n_features)
        attn_query = self.attn_proj(last_feat)  # (b, fusion_ch)
        keys = fused.transpose(1, 2)  # (b, t, fusion_ch)
        scores = (keys * attn_query.unsqueeze(1)).sum(dim=-1)  # (b, t)
        attn = torch.softmax(scores, dim=-1)  # (b, t)
        conv_out = (fused * attn.unsqueeze(1)).sum(dim=2)  # (b, fusion_ch)

        # 拼接 + LayerNorm
        combined = self.ln_combine(torch.cat([gru_out, conv_out], dim=-1))

        # FNN + tanh 输出
        return torch.tanh(self.fnn(combined).squeeze(-1))


from .advanced_model import AdvancedRanker, ICLoss  # noqa: E402
from .temporal_fusion_model import TemporalFusionRanker  # noqa: E402

ModelName = Literal["gru", "mlp", "tmpc", "csr", "adv", "tfr"]


class RegressionHead(nn.Module):
    """共享回归头：隐向量 -> 下一日收益预测分数。"""

    def __init__(self, in_dim: int, hidden_dim: int = 32, dropout: float = 0.3):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_dim, hidden_dim),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, 1),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x).squeeze(-1)


class GRURanker(nn.Module):
    """
    双层 GRU 时序编码 + 回归头。

    输入: (batch, seq_len, n_features) — 过去 T 日特征序列（窗口内已标准化）
    输出: (batch,) — 预测的未来 1 日收益率分数，用于截面排序选股
    """

    def __init__(
        self,
        n_features: int = DEFAULT_NUM_FEATURES,
        hidden_dim: int = 64,
        num_layers: int = 2,
        dropout: float = 0.2,
        head_hidden: int = 32,
        head_dropout: float = 0.3,
    ):
        super().__init__()
        self.n_features = n_features
        self.hidden_dim = hidden_dim
        self.num_layers = num_layers

        self.gru = nn.GRU(
            input_size=n_features,
            hidden_size=hidden_dim,
            num_layers=num_layers,
            batch_first=True,
            dropout=dropout if num_layers > 1 else 0.0,
        )
        self.head = RegressionHead(hidden_dim, head_hidden, head_dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if x.dim() != 3:
            raise ValueError(f"期望输入形状 (batch, seq_len, n_features)，收到 {tuple(x.shape)}")
        if x.size(-1) != self.n_features:
            raise ValueError(
                f"特征维数不匹配: 模型 n_features={self.n_features}, 输入={x.size(-1)}"
            )

        _, h_n = self.gru(x)
        # h_n: (num_layers, batch, hidden_dim)，取最后一层
        last_hidden = h_n[-1]
        return self.head(last_hidden)


class WindowMLP(nn.Module):
    """
    基线模型：将滑动窗口展平后送入 MLP。

    输入: (batch, seq_len, n_features)
    输出: (batch,)
    """

    def __init__(
        self,
        window: int = DEFAULT_WINDOW,
        n_features: int = DEFAULT_NUM_FEATURES,
        hidden_dims: tuple[int, ...] = (256, 64),
        dropout: float = 0.3,
    ):
        super().__init__()
        self.window = window
        self.n_features = n_features
        in_dim = window * n_features

        layers: list[nn.Module] = []
        prev = in_dim
        for h in hidden_dims:
            layers.extend([nn.Linear(prev, h), nn.ReLU(), nn.Dropout(dropout)])
            prev = h
        layers.append(nn.Linear(prev, 1))
        self.net = nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if x.dim() != 3:
            raise ValueError(f"期望输入形状 (batch, seq_len, n_features)，收到 {tuple(x.shape)}")
        if x.size(1) != self.window or x.size(2) != self.n_features:
            raise ValueError(
                f"窗口/特征不匹配: 期望 ({self.window}, {self.n_features}), "
                f"收到 ({x.size(1)}, {x.size(2)})"
            )

        flat = x.reshape(x.size(0), -1)
        return self.net(flat).squeeze(-1)


class TempConvRanker(nn.Module):
    """
    多尺度时序卷积 + 注意力池化 + 深层特征交互网络。

    输入: (batch, seq_len=60, n_features) — 过去 60 日特征序列（窗口内已标准化）
    输出: (batch,) — 预测的未来 1 日收益率分数，用于截面排序选股

    架构:
      1. 多尺度 1D 卷积（kernel=3/5/9）并行编码短期/中期/长期模式
      2. 时序注意力池化：用最新时刻特征加权全部时间步
      3. 深层 FNN（LayerNorm + GELU）学习特征非线性交互
    """

    def __init__(
        self,
        n_features: int = DEFAULT_NUM_FEATURES,
        hidden_dim: int = DEFAULT_HIDDEN,
        window: int = DEFAULT_WINDOW,
        dropout: float = 0.25,
    ):
        super().__init__()
        self.n_features = n_features
        self.hidden_dim = hidden_dim
        self.window = window

        conv_ch = min(hidden_dim // 2, 64)
        fusion_ch = conv_ch * 3  # 3 scales

        # --- 多尺度时序编码 ---
        self.conv_scales = nn.ModuleList([
            nn.Sequential(
                nn.Conv1d(n_features, conv_ch, kernel_size=k, padding=k - 1),
                nn.SiLU(),
            )
            for k in [3, 5, 9]
        ])
        # 融合到固定通道数
        self.fusion = nn.Sequential(
            nn.Conv1d(fusion_ch, fusion_ch, kernel_size=1),
            nn.SiLU(),
        )

        # --- 时序注意力池化 ---
        self.attn_proj = nn.Sequential(
            nn.Linear(n_features, fusion_ch),
            nn.Tanh(),
        )

        # --- 深层特征交互 FNN ---
        fnn_in = fusion_ch
        fnn_dims = (max(fnn_in * 2, 256), fnn_in, max(fnn_in // 2, 64))
        fnn_layers: list[nn.Module] = []
        for out_dim in fnn_dims:
            fnn_layers.extend([
                nn.Linear(fnn_in, out_dim),
                nn.LayerNorm(out_dim),
                nn.GELU(),
                nn.Dropout(dropout),
            ])
            fnn_in = out_dim
        fnn_layers.append(nn.Linear(fnn_in, 1))
        self.fnn = nn.Sequential(*fnn_layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: (batch, seq_len, n_features)
        if x.dim() != 3:
            raise ValueError(f"期望输入形状 (batch, seq_len, n_features)，收到 {tuple(x.shape)}")
        if x.size(-1) != self.n_features:
            raise ValueError(
                f"特征维数不匹配: 模型 n_features={self.n_features}, 输入={x.size(-1)}"
            )

        b, t, f = x.shape
        x_conv = x.transpose(1, 2)  # (b, f, t)

        # 多尺度卷积
        scales: list[torch.Tensor] = []
        for conv in self.conv_scales:
            out = conv(x_conv)  # (b, ch, t+k-1)
            out = out[:, :, :t]  # 截断前缀补零部分，保持 (b, ch, t)
            scales.append(out)
        fused = self.fusion(torch.cat(scales, dim=1))  # (b, fusion_ch, t)

        # 注意力：用最新时刻（t-1）对每个时间步打分
        last_feat = x[:, -1, :]  # (b, n_features)
        attn_query = self.attn_proj(last_feat)  # (b, fusion_ch)
        # key: 每个时间步的特征 (b, fusion_ch, t) → (b, t, fusion_ch)
        keys = fused.transpose(1, 2)  # (b, t, fusion_ch)
        scores = (keys * attn_query.unsqueeze(1)).sum(dim=-1)  # (b, t)
        attn = torch.softmax(scores, dim=-1)  # (b, t)
        pooled = (fused * attn.unsqueeze(1)).sum(dim=2)  # (b, fusion_ch, t) * (b, 1, t) → sum→(b, fusion_ch)

        # FNN
        return self.fnn(pooled).squeeze(-1)


def build_model(
    name: ModelName = "gru",
    *,
    n_features: int = DEFAULT_NUM_FEATURES,
    window: int = DEFAULT_WINDOW,
    hidden_dim: int = DEFAULT_HIDDEN,
    **kwargs,
) -> nn.Module:
    """按名称构建模型。"""
    if kwargs.get("dropout") is None:
        kwargs.pop("dropout", None)
    if name == "gru":
        return GRURanker(n_features=n_features, hidden_dim=hidden_dim, **kwargs)
    if name == "mlp":
        return WindowMLP(window=window, n_features=n_features, **kwargs)
    if name == "tmpc":
        return TempConvRanker(n_features=n_features, hidden_dim=hidden_dim, window=window, **kwargs)
    if name == "csr":
        return CrossSectionalRanker(n_features=n_features, hidden_dim=hidden_dim, window=window, **kwargs)
    if name == "adv":
        return AdvancedRanker(n_features=n_features, hidden_dim=hidden_dim, window=window, **kwargs)
    if name == "tfr":
        return TemporalFusionRanker(n_features=n_features, hidden_dim=hidden_dim, window=window, **kwargs)
    raise ValueError(f"未知模型: {name!r}，可选 'gru', 'mlp', 'tmpc', 'csr', 'adv', 'tfr'")


def count_parameters(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


def _smoke_test(model_name: ModelName, batch_size: int, device: str) -> None:
    window = DEFAULT_WINDOW
    n_features = DEFAULT_NUM_FEATURES
    x = torch.randn(batch_size, window, n_features, device=device)

    model = build_model(model_name, n_features=n_features, window=window).to(device)
    model.eval()
    with torch.no_grad():
        scores = model(x)

    assert scores.shape == (batch_size,), f"输出形状错误: {scores.shape}"
    print(f"[{model_name}] 参数量: {count_parameters(model):,}")
    print(f"[{model_name}] 输入: {tuple(x.shape)} -> 输出: {tuple(scores.shape)}")
    print(f"[{model_name}] 分数样例: {scores[:3].tolist()}")


def main() -> None:
    parser = argparse.ArgumentParser(description="模型结构自检")
    parser.add_argument("--model", choices=["gru", "mlp", "tmpc", "csr", "adv", "tfr", "both"], default="both")
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument(
        "--device",
        default="cuda" if torch.cuda.is_available() else "cpu",
    )
    args = parser.parse_args()

    names: list[ModelName] = ["gru", "mlp", "tmpc"] if args.model == "both" else [args.model]
    for name in names:
        _smoke_test(name, args.batch_size, args.device)


if __name__ == "__main__":
    main()
