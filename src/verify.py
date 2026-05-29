from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader

from .config import (
    CACHE_DIR,
    DATA_DIR,
    DEFAULT_WINDOW,
    FULL_LOAD_START,
    OUTPUT_DIR,
    TRAIN_END,
    TRAIN_START,
    VAL_END,
    VAL_START,
)
from .dataset import StockWindowDataset, collate_with_meta
from .evaluate import evaluate_loader
from .predict import load_checkpoint
from .train import prepare_data


def _eval_ic(ckpt: Path, data_dir: Path, device: torch.device) -> dict:
    model, cfg = load_checkpoint(ckpt, device)
    n_features = int(cfg.get("n_features", 12))
    panel, series_map, _, val_samples, _, _ = prepare_data(
        data_dir,
        FULL_LOAD_START,
        VAL_END,
        TRAIN_START,
        TRAIN_END,
        VAL_START,
        VAL_END,
        DEFAULT_WINDOW,
        CACHE_DIR,
        True,
        n_features_hint=n_features,
    )
    val_ds = StockWindowDataset(
        val_samples, series_map, window=DEFAULT_WINDOW, return_meta=True
    )
    loader = DataLoader(val_ds, batch_size=512, collate_fn=collate_with_meta)
    metrics = evaluate_loader(model, loader, device)
    metrics["checkpoint"] = ckpt.name
    metrics["model"] = cfg.get("model")
    metrics["window"] = cfg.get("window")
    return metrics


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="赛前模型自检")
    p.add_argument(
        "--checkpoint",
        type=Path,
        default=OUTPUT_DIR / "best_model.pt",
        help="默认 best_model（2025 样本外 IC，用于报告）",
    )
    p.add_argument(
        "--also-deploy",
        action="store_true",
        help="额外打印 deploy_model 的 2025 IC（含训练泄露，仅供对比）",
    )
    p.add_argument("--data-dir", type=Path, default=DATA_DIR)
    return p.parse_args()


def _print_metrics_block(title: str, metrics: dict, *, sample_out: bool) -> bool:
    ic = metrics.get("ic_mean", float("nan"))
    pred_std = metrics.get("pred_std", 0.0)
    print(f"\n=== {title} ===")
    print(f"  模型: {metrics.get('checkpoint')}")
    print(f"  IC: {ic:.4f}" if np.isfinite(ic) else "  IC: nan")
    if np.isfinite(metrics.get("icir", float("nan"))):
        print(f"  ICIR: {metrics['icir']:.4f}")
    print(f"  pred_std: {pred_std:.4e}")
    if not sample_out:
        print("  ⚠ 非样本外：训练集包含 2025，不可作为报告主指标")

    ok = True
    if sample_out:
        if not np.isfinite(ic) or ic < 0.01:
            print("  ⚠ IC 偏低或无效，建议检查训练")
            ok = False
        if pred_std < 1e-5:
            print("  ⚠ 预测分数无截面差异（常数预测）")
            ok = False
    return ok


def main() -> None:
    args = parse_args()
    ckpt = args.checkpoint
    if not ckpt.exists():
        ckpt = OUTPUT_DIR / "best_model.pt"
    if not ckpt.exists():
        print("❌ 未找到 best_model.pt，请先: python -u -m src.train")
        return

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"✓ 加载: {ckpt}")
    metrics = _eval_ic(ckpt, args.data_dir, device)
    print(f"  结构={metrics.get('model')} window={metrics.get('window')}")

    report_ok = _print_metrics_block(
        "2025 验证集（报告用）",
        metrics,
        sample_out=ckpt.name == "best_model.pt",
    )

    if args.also_deploy:
        deploy = OUTPUT_DIR / "deploy_model.pt"
        if deploy.exists():
            print("\n--- deploy 对比（含泄露，勿写入报告主表）---")
            _print_metrics_block(
                "2025 验证集（deploy 参考）",
                _eval_ic(deploy, args.data_dir, device),
                sample_out=False,
            )
        else:
            print("\n⚠ 未找到 deploy_model.pt，跳过 deploy 对比")

    hist = OUTPUT_DIR / "train_history.json"
    if hist.exists():
        h = json.loads(hist.read_text(encoding="utf-8"))
        best = max(h, key=lambda x: x.get("ic_mean", -999))
        print(f"\n最近 deploy 训练记录: epoch={best['epoch']} IC={best.get('ic_mean', 0):.4f}")

    bt = OUTPUT_DIR / "backtest_metrics.json"
    if bt.exists():
        m = json.loads(bt.read_text(encoding="utf-8"))
        ck = m.get("checkpoint", "?")
        so = m.get("sample_out", ck == "best_model.pt")
        print(
            f"\n回测文件 ({ck}, sample_out={so}): "
            f"年化={m.get('annualized_return', 0):.2%} "
            f"夏普={m.get('sharpe_ratio', 0):.2f} "
            f"最大回撤={m.get('max_drawdown', 0):.2%}"
        )
        if not so:
            print("  ⚠ 当前 backtest_metrics.json 来自 deploy，请重跑: python -u -m src.backtest")

    pred_path = OUTPUT_DIR / "predictions.csv"
    deploy_path = OUTPUT_DIR / "deploy_model.pt"
    if pred_path.exists():
        print(f"\n✓ 预测文件: {pred_path}")
    else:
        print("\n⚠ 尚无 predictions.csv，请运行: python -u -m src.predict")
        report_ok = False

    if not deploy_path.exists():
        print("⚠ 尚无 deploy_model.pt，比赛前请: python -u -m src.train --deploy")
    else:
        print(f"✓ 比赛推理模型: {deploy_path}")

    if report_ok and deploy_path.exists():
        print("\n✅ 报告指标（best）与比赛模型（deploy）就绪")
    elif report_ok:
        print("\n✅ 报告指标就绪；请训练 deploy 后再参赛")
    else:
        print("\n⚠ 请先修复上述问题")


if __name__ == "__main__":
    main()
