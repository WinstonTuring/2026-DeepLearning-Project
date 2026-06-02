from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset
from tqdm import tqdm

from .config import DEFAULT_WINDOW
from .features import feature_matrix


@dataclass
class StockSeries:
    ts_code: str
    trade_dates: np.ndarray  # int
    features: np.ndarray  # (N, F)
    labels: np.ndarray  # (N,)
    is_st: np.ndarray  # (N,) bool


def build_stock_series(
    df: pd.DataFrame,
    feature_profile: str = "extended",
) -> dict[str, StockSeries]:
    series_map: dict[str, StockSeries] = {}
    groups = list(df.groupby("ts_code", sort=False))
    for ts_code, group in tqdm(groups, desc="构建股票序列", unit="股", dynamic_ncols=True):
        group = group.sort_values("trade_date")
        series_map[ts_code] = StockSeries(
            ts_code=ts_code,
            trade_dates=group["trade_date"].to_numpy(dtype=np.int64),
            features=feature_matrix(group, feature_profile),
            labels=group["label"].to_numpy(dtype=np.float32),
            is_st=group["is_st"].to_numpy(dtype=bool),
        )
    return series_map


def _sample_indices_for_series(
    series: StockSeries,
    ts_code: str,
    window: int,
    start_date: int,
    end_date: int,
) -> list[tuple[str, int]]:
    """向量化筛选单只股票的有效样本下标。"""
    n = len(series.trade_dates)
    if n < window + 1:
        return []

    end_indices = np.arange(window - 1, n - 1, dtype=np.int64)
    dates = series.trade_dates[end_indices]

    mask = (
        (dates >= start_date)
        & (dates <= end_date)
        & (~series.is_st[end_indices])
        & ~np.isnan(series.labels[end_indices])
    )

    row_nan = np.isnan(series.features).any(axis=1)
    window_has_nan = np.lib.stride_tricks.sliding_window_view(row_nan, window).any(axis=1)
    mask &= ~window_has_nan[end_indices - (window - 1)]

    return [(ts_code, int(idx)) for idx in end_indices[mask]]


def build_sample_index(
    series_map: dict[str, StockSeries],
    window: int,
    start_date: int,
    end_date: int,
) -> list[tuple[str, int]]:
    """返回 (ts_code, end_idx) 列表，end_idx 为窗口最后一天在序列中的下标。"""
    samples: list[tuple[str, int]] = []
    for ts_code, series in tqdm(series_map.items(), desc="构建样本索引", unit="股", dynamic_ncols=True):
        samples.extend(_sample_indices_for_series(series, ts_code, window, start_date, end_date))
    return samples


def normalize_window(x: np.ndarray) -> np.ndarray:
    mean = x.mean(axis=0, keepdims=True)
    std = x.std(axis=0, keepdims=True)
    return (x - mean) / (std + 1e-8)


class StockWindowDataset(Dataset):
    def __init__(
        self,
        samples: list[tuple[str, int]],
        series_map: dict[str, StockSeries],
        window: int = DEFAULT_WINDOW,
        return_meta: bool = False,
    ):
        self.samples = samples
        self.series_map = series_map
        self.window = window
        self.return_meta = return_meta

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, index: int):
        ts_code, end_idx = self.samples[index]
        series = self.series_map[ts_code]
        x = series.features[end_idx - self.window + 1 : end_idx + 1].copy()
        x = normalize_window(x)
        y = series.labels[end_idx]

        x_tensor = torch.from_numpy(x)
        y_tensor = torch.tensor(y, dtype=torch.float32)

        if not self.return_meta:
            return x_tensor, y_tensor

        meta = {
            "ts_code": ts_code,
            "trade_date": int(series.trade_dates[end_idx]),
        }
        return x_tensor, y_tensor, meta


def collate_with_meta(batch):
    xs, ys, metas = zip(*batch)
    return torch.stack(xs), torch.stack(ys), list(metas)
