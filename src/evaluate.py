from __future__ import annotations

import json
from collections import defaultdict
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from tqdm import tqdm

from .dataset import collate_with_meta


@torch.no_grad()
def run_inference(
    model: nn.Module,
    loader: DataLoader,
    device: torch.device,
) -> tuple[np.ndarray, np.ndarray, list[dict]]:
    model.eval()
    preds: list[float] = []
    labels: list[float] = []
    metas: list[dict] = []

    for batch in tqdm(loader, desc="验证推理", unit="batch", dynamic_ncols=True, leave=False):
        if len(batch) == 3:
            x, y, batch_meta = batch
            metas.extend(batch_meta)
        else:
            x, y = batch

        x = x.to(device)
        scores = model(x).detach().cpu().numpy()
        preds.extend(scores.tolist())
        labels.extend(y.numpy().tolist())

    return np.asarray(preds), np.asarray(labels), metas


def _spearman_corr(x: np.ndarray, y: np.ndarray) -> float:
    rx = pd.Series(x).rank().to_numpy()
    ry = pd.Series(y).rank().to_numpy()
    if np.std(rx) < 1e-12 or np.std(ry) < 1e-12:
        return float("nan")
    return float(np.corrcoef(rx, ry)[0, 1])


def compute_ic_metrics(
    preds: np.ndarray,
    labels: np.ndarray,
    metas: list[dict],
) -> dict[str, float]:
    """按交易日计算 IC 与 ICIR。"""
    if not metas:
        return {"ic_mean": float("nan"), "icir": float("nan"), "rank_ic_mean": float("nan")}

    by_date: dict[int, list[tuple[float, float]]] = defaultdict(list)
    for pred, label, meta in zip(preds, labels, metas):
        by_date[int(meta["trade_date"])].append((float(pred), float(label)))

    ic_list: list[float] = []
    rank_ic_list: list[float] = []
    for pairs in by_date.values():
        if len(pairs) < 5:
            continue
        p = np.array([a for a, _ in pairs], dtype=np.float64)
        y = np.array([b for _, b in pairs], dtype=np.float64)
        if np.std(p) < 1e-12 or np.std(y) < 1e-12:
            continue
        ic_list.append(float(np.corrcoef(p, y)[0, 1]))
        rank_ic_list.append(_spearman_corr(p, y))

    pred_std_global = float(np.std(preds)) if len(preds) else 0.0

    if not ic_list:
        return {
            "ic_mean": float("nan"),
            "icir": float("nan"),
            "rank_ic_mean": float("nan"),
            "n_days": 0.0,
            "pred_std": pred_std_global,
            "ic_note": "pred 截面无波动（常数预测）或有效交易日不足",
        }

    ic_arr = np.asarray(ic_list)
    rank_ic_arr = np.asarray(rank_ic_list)
    ic_std = float(ic_arr.std(ddof=1)) if len(ic_arr) > 1 else 0.0
    icir = float(ic_arr.mean() / ic_std) if ic_std > 1e-12 else float("nan")

    return {
        "ic_mean": float(ic_arr.mean()),
        "icir": icir,
        "rank_ic_mean": float(rank_ic_arr.mean()),
        "n_days": float(len(ic_arr)),
        "pred_std": pred_std_global,
    }


def evaluate_loader(
    model: nn.Module,
    loader: DataLoader,
    device: torch.device,
    loss_fn: nn.Module | None = None,
) -> dict[str, float]:
    preds, labels, metas = run_inference(model, loader, device)

    metrics = compute_ic_metrics(preds, labels, metas)
    if loss_fn is not None and len(labels) > 0:
        pred_t = torch.tensor(preds, dtype=torch.float32)
        label_t = torch.tensor(labels, dtype=torch.float32)
        metrics["loss"] = float(loss_fn(pred_t, label_t).item())
    else:
        metrics["loss"] = float("nan")
    return metrics
