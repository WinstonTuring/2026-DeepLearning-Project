"""六模型对比：在 2025 测试集上评估 IC/ICIR 与现实约束回测。"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader

from .backtest_engine import run_backtest_realistic
from .backtest import load_index_returns
from .config import (
    CACHE_DIR,
    DATA_DIR,
    DEFAULT_K_TRADE,
    DEFAULT_N_HOLD,
    DEFAULT_WINDOW,
    FULL_LOAD_START,
    OUTPUT_DIR,
    REPORT_TEST_END,
    REPORT_TEST_START,
    REPORT_TRAIN_END,
    REPORT_TRAIN_START,
)
from .dataset import StockWindowDataset, collate_with_meta
from .evaluate import evaluate_loader
from .predict import load_checkpoint
from .train import prepare_data

MODEL_SPECS: list[tuple[str, str, str]] = [
    ("gru", "GRU", "gru"),
    ("mlp", "WindowMLP", "mlp"),
    ("tmpc", "TempConv", "tmpc"),
    ("csr", "CrossSectionalRanker", "csr"),
    ("adv", "AdvancedRanker", "adv"),
    ("tfr", "TemporalFusionRanker", "tfr"),
]


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="六模型 2025 测试集对比（报告用）")
    p.add_argument(
        "--models-root",
        type=Path,
        default=OUTPUT_DIR / "report",
        help="各模型 best_model.pt 所在根目录，结构为 <root>/<model>/best_model.pt",
    )
    p.add_argument("--test-start", type=str, default=REPORT_TEST_START)
    p.add_argument("--test-end", type=str, default=REPORT_TEST_END)
    p.add_argument("--data-dir", type=Path, default=DATA_DIR)
    p.add_argument("--cache-dir", type=Path, default=CACHE_DIR)
    p.add_argument("--output-dir", type=Path, default=OUTPUT_DIR)
    p.add_argument("--skip-missing", action="store_true", help="跳过缺失 checkpoint 的模型")
    p.add_argument("--score-weight", action="store_true", help="回测时按分数加权分配仓位")
    p.add_argument("--max-per-industry", type=int, default=2, help="回测时同行业最多持有几只（0=不限制）")
    p.add_argument(
        "--device",
        default="cuda" if torch.cuda.is_available() else "cpu",
    )
    return p.parse_args()


def _eval_test_ic(ckpt: Path, data_dir: Path, device: torch.device, test_start: str, test_end: str) -> dict:
    model, cfg = load_checkpoint(ckpt, device)
    n_features = int(cfg.get("n_features", 12))
    panel, series_map, _, test_samples, _, _ = prepare_data(
        data_dir,
        FULL_LOAD_START,
        test_end,
        REPORT_TRAIN_START,
        REPORT_TRAIN_END,
        test_start,
        test_end,
        DEFAULT_WINDOW,
        CACHE_DIR,
        True,
        n_features_hint=n_features,
    )
    loader = DataLoader(
        StockWindowDataset(test_samples, series_map, window=DEFAULT_WINDOW, return_meta=True),
        batch_size=512,
        collate_fn=collate_with_meta,
    )
    metrics = evaluate_loader(model, loader, device)
    metrics["model"] = cfg.get("model")
    metrics["window"] = cfg.get("window")
    metrics["feature_profile"] = cfg.get("feature_profile")
    metrics["n_features"] = cfg.get("n_features")
    return metrics


def _eval_test_backtest(
    ckpt: Path,
    data_dir: Path,
    device: torch.device,
    test_start: str,
    test_end: str,
    score_weight: bool = False,
    max_per_industry: int = 0,
) -> dict:
    model, cfg = load_checkpoint(ckpt, device)
    n_features = int(cfg.get("n_features", 12))
    panel, series_map, _, _, feature_profile, _ = prepare_data(
        data_dir,
        FULL_LOAD_START,
        test_end,
        REPORT_TRAIN_START,
        REPORT_TRAIN_END,
        test_start,
        test_end,
        DEFAULT_WINDOW,
        CACHE_DIR,
        True,
        n_features_hint=n_features,
    )
    test_dates = sorted(
        panel.loc[
            panel["trade_date"].between(int(test_start), int(test_end)), "trade_date"
        ].unique()
    )

    # 加载行业映射
    industry_map = None
    if max_per_industry > 0:
        basic = pd.read_csv(data_dir / "basic.csv", dtype={"ts_code": str})
        industry_map = dict(zip(basic["ts_code"], basic["industry"]))

    curve, metrics = run_backtest_realistic(
        panel,
        series_map,
        model,
        [int(d) for d in test_dates],
        DEFAULT_WINDOW,
        device,
        DEFAULT_N_HOLD,
        DEFAULT_K_TRADE,
        score_weight=score_weight,
        max_per_industry=max_per_industry,
        industry_map=industry_map,
    )
    metrics["backtest_n_days"] = len(curve)
    metrics["feature_profile"] = feature_profile
    return metrics, curve


def main() -> None:
    args = parse_args()
    device = torch.device(args.device)
    rows: list[dict] = []

    print(
        f"报告对比 | 训练≤{REPORT_TRAIN_END} | 验证=2024 | 测试={args.test_start}~{args.test_end}",
        flush=True,
    )

    for model_key, label, subdir in MODEL_SPECS:
        ckpt = args.models_root / subdir / "best_model.pt"
        if not ckpt.exists():
            msg = f"跳过 {model_key}: 未找到 {ckpt}"
            if args.skip_missing:
                print(f"  ⚠ {msg}", flush=True)
                continue
            raise FileNotFoundError(msg)

        print(f"\n>>> 评估 {label} ({ckpt})", flush=True)
        ic_metrics = _eval_test_ic(ckpt, args.data_dir, device, args.test_start, args.test_end)
        bt_metrics, curve = _eval_test_backtest(
            ckpt, args.data_dir, device, args.test_start, args.test_end,
            score_weight=args.score_weight,
            max_per_industry=args.max_per_industry,
        )

        out_model = args.models_root / subdir
        out_model.mkdir(parents=True, exist_ok=True)
        curve.to_csv(out_model / "backtest_curve.csv", index=False)
        with open(out_model / "backtest_metrics.json", "w", encoding="utf-8") as f:
            json.dump(bt_metrics, f, ensure_ascii=False, indent=2)

        row = {
            "label": label,
            "model": model_key,
            "checkpoint": str(ckpt.resolve()),
            "checkpoint_name": ckpt.name,
            "feature_profile": ic_metrics.get("feature_profile"),
            "n_features": ic_metrics.get("n_features"),
            "window": ic_metrics.get("window"),
            "ic_mean": ic_metrics.get("ic_mean"),
            "icir": ic_metrics.get("icir"),
            "rank_ic_mean": ic_metrics.get("rank_ic_mean"),
            "pred_std": ic_metrics.get("pred_std"),
            "n_test_days": ic_metrics.get("n_days"),
            **{k: bt_metrics.get(k) for k in (
                "total_return", "annualized_return", "sharpe_ratio", "max_drawdown", "final_equity"
            )},
            "backtest_n_days": bt_metrics.get("backtest_n_days"),
            "backtest_mode": bt_metrics.get("backtest_mode"),
        }
        rows.append(row)
        print(
            f"  IC={row['ic_mean']:.4f} ICIR={row['icir']:.4f} "
            f"回测年化={row['annualized_return']:.2%} 夏普={row['sharpe_ratio']:.2f}",
            flush=True,
        )

    if not rows:
        raise RuntimeError("没有可评估的模型，请先训练 outputs/report/<model>/best_model.pt")

    df = pd.DataFrame(rows)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    csv_path = args.output_dir / "model_comparison.csv"
    json_path = args.output_dir / "model_comparison.json"
    md_path = args.output_dir / "model_comparison.md"

    df.to_csv(csv_path, index=False)
    json_path.write_text(json.dumps(rows, ensure_ascii=False, indent=2), encoding="utf-8")

    try:
        bench_ret = load_index_returns(args.data_dir, int(args.test_start), int(args.test_end))
        bench_line = f"沪深300同期累计收益：**{bench_ret:.2%}**"
    except Exception:
        bench_line = "沪深300同期累计收益：N/A"

    md = [
        "# 模型对比（2025 测试集，样本外）",
        "",
        f"划分：训练 {REPORT_TRAIN_START}~{REPORT_TRAIN_END} | 验证 2024 | 测试 {args.test_start}~{args.test_end}",
        "指标：IC/ICIR + 现实约束回测（手续费/滑点/T+1/100股）。",
        bench_line,
        "",
        df.to_string(index=False),
        "",
        f"完整数值：`{csv_path.name}`、`{json_path.name}`",
    ]
    md_path.write_text("\n".join(md), encoding="utf-8")

    print(f"\n已保存:\n  {csv_path}\n  {json_path}\n  {md_path}", flush=True)


if __name__ == "__main__":
    main()
