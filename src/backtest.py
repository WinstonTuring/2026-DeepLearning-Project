from __future__ import annotations

import argparse
import json
from pathlib import Path

import pandas as pd
import torch

from .backtest_engine import (
    run_backtest_realistic,
    run_backtest_simple,
    summarize_backtest,
)
from .config import (
    CACHE_DIR,
    DATA_DIR,
    DEFAULT_K_TRADE,
    DEFAULT_N_HOLD,
    DEFAULT_WINDOW,
    FULL_LOAD_START,
    INITIAL_CASH,
    OUTPUT_DIR,
    TRAIN_END,
    TRAIN_START,
    VAL_END,
    VAL_START,
)
from .predict import load_checkpoint
from .train import prepare_data


def load_index_returns(data_dir: Path, start: int, end: int) -> float:
    path = data_dir / "market" / "000300.SH.csv"
    idx = pd.read_csv(path, dtype={"trade_date": int})
    idx = idx[(idx["trade_date"] >= start) & (idx["trade_date"] <= end)].sort_values(
        "trade_date"
    )
    return float((idx["close"].iloc[-1] / idx["close"].iloc[0]) - 1)


def load_index_curve(
    data_dir: Path, start: int, end: int, initial_cash: float
) -> pd.DataFrame | None:
    path = data_dir / "market" / "000300.SH.csv"
    if not path.exists():
        return None
    idx = pd.read_csv(path, dtype={"trade_date": int})
    idx = idx[(idx["trade_date"] >= start) & (idx["trade_date"] <= end)].sort_values(
        "trade_date"
    )
    if idx.empty:
        return None
    base = float(idx["close"].iloc[0])
    idx = idx.copy()
    idx["equity"] = initial_cash * idx["close"] / base
    return idx[["trade_date", "equity"]]


def plot_equity_curve(
    curve: pd.DataFrame,
    output_path: Path,
    bench: pd.DataFrame | None = None,
) -> Path:
    import matplotlib.pyplot as plt

    curve = curve.sort_values("trade_date")
    dates = pd.to_datetime(curve["trade_date"].astype(str), format="%Y%m%d")

    fig, ax = plt.subplots(figsize=(10, 5))
    ax.plot(dates, curve["equity"], label="Strategy", linewidth=1.5)
    if bench is not None and not bench.empty:
        bdates = pd.to_datetime(bench["trade_date"].astype(str), format="%Y%m%d")
        ax.plot(bdates, bench["equity"], label="CSI 300 (norm.)", linewidth=1.2, alpha=0.85)
    ax.set_title("Backtest equity curve (2025)")
    ax.set_xlabel("Date")
    ax.set_ylabel("Equity (CNY)")
    ax.legend(loc="upper left")
    ax.grid(True, alpha=0.3)
    fig.autofmt_xdate()
    fig.tight_layout()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=150)
    plt.close(fig)
    return output_path


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="验证集策略回测")
    p.add_argument("--data-dir", type=Path, default=DATA_DIR)
    p.add_argument("--cache-dir", type=Path, default=CACHE_DIR)
    p.add_argument(
        "--checkpoint",
        type=Path,
        default=OUTPUT_DIR / "best_model.pt",
        help="默认 best_model.pt（2025 样本外回测）；deploy 含训练泄露，仅作参考",
    )
    p.add_argument("--start", type=str, default=VAL_START)
    p.add_argument("--end", type=str, default=VAL_END)
    p.add_argument("--n-hold", type=int, default=DEFAULT_N_HOLD)
    p.add_argument("--k-trade", type=int, default=DEFAULT_K_TRADE)
    p.add_argument("--output-dir", type=Path, default=OUTPUT_DIR)
    p.add_argument(
        "--simple",
        action="store_true",
        help="使用旧版简化回测（收盘价、无成本，仅作对比）",
    )
    p.add_argument(
        "--plot",
        action="store_true",
        help="保存净值曲线图 outputs/backtest_equity.png",
    )
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    return p.parse_args()


def main() -> None:
    args = parse_args()
    device = torch.device(args.device)
    ckpt = args.checkpoint
    if not ckpt.exists():
        fallback = OUTPUT_DIR / "best_model.pt"
        if fallback.exists() and ckpt != fallback:
            print(f"未找到 {ckpt}，改用 {fallback}", flush=True)
            ckpt = fallback
        elif (OUTPUT_DIR / "deploy_model.pt").exists() and ckpt == fallback:
            deploy = OUTPUT_DIR / "deploy_model.pt"
            print(f"未找到 best_model.pt，暂用 {deploy}（回测可能偏乐观）", flush=True)
            ckpt = deploy
    if not ckpt.exists():
        raise FileNotFoundError("未找到模型权重，请先运行: python -u -m src.train")

    if ckpt.name == "deploy_model.pt" and int(args.start) >= int(VAL_START):
        print(
            "⚠ 警告: deploy_model 训练含验证期数据，2025 回测结果不可作为报告主结论；"
            "请使用 best_model.pt",
            flush=True,
        )

    model, cfg = load_checkpoint(ckpt, device)
    n_features = int(cfg.get("n_features", 12))

    panel, series_map, _, _, feature_profile, _ = prepare_data(
        args.data_dir,
        FULL_LOAD_START,
        args.end,
        TRAIN_START,
        TRAIN_END,
        args.start,
        args.end,
        DEFAULT_WINDOW,
        args.cache_dir,
        True,
        n_features_hint=n_features,
    )
    val_dates = sorted(
        panel.loc[
            panel["trade_date"].between(int(args.start), int(args.end)), "trade_date"
        ].unique()
    )

    mode = "simple" if args.simple else "realistic"
    print(
        f"回测 {args.start}~{args.end} | 模型={ckpt.name} | "
        f"特征={feature_profile} | 模式={mode} | 持仓={args.n_hold} 换仓={args.k_trade}",
        flush=True,
    )
    if mode == "simple":
        curve, metrics = run_backtest_simple(
            panel,
            series_map,
            model,
            [int(d) for d in val_dates],
            DEFAULT_WINDOW,
            device,
            args.n_hold,
            args.k_trade,
        )
    else:
        curve, metrics = run_backtest_realistic(
            panel,
            series_map,
            model,
            [int(d) for d in val_dates],
            DEFAULT_WINDOW,
            device,
            args.n_hold,
            args.k_trade,
        )

    args.output_dir.mkdir(parents=True, exist_ok=True)
    curve.to_csv(args.output_dir / "backtest_curve.csv", index=False)
    metrics["checkpoint"] = ckpt.name
    metrics["backtest_start"] = args.start
    metrics["backtest_end"] = args.end
    metrics["sample_out"] = ckpt.name == "best_model.pt"
    metrics["feature_profile"] = feature_profile
    with open(args.output_dir / "backtest_metrics.json", "w", encoding="utf-8") as f:
        json.dump(metrics, f, ensure_ascii=False, indent=2)

    bench_ret = load_index_returns(args.data_dir, int(args.start), int(args.end))
    title = "策略回测（2025 验证集，样本外）" if metrics["sample_out"] else "策略回测（含泄露风险，仅供参考）"
    print(f"\n=== {title} [{metrics.get('backtest_mode', mode)}] ===", flush=True)
    pct_keys = {"total_return", "annualized_return", "max_drawdown"}
    for k, v in metrics.items():
        if isinstance(v, float) and k in pct_keys:
            print(f"  {k}: {v * 100:.2f}%", flush=True)
        elif isinstance(v, float):
            print(f"  {k}: {v:.4f}", flush=True)
        elif not k.startswith("stat_"):
            print(f"  {k}: {v}", flush=True)
    print(f"  沪深300同期累计收益: {bench_ret * 100:.2f}%", flush=True)
    if mode == "realistic":
        print(
            "  约束: T+1、次日开盘成交、佣金/印花税/滑点、涨跌停、停牌、100股整数",
            flush=True,
        )
    print(f"\n曲线已保存: {args.output_dir / 'backtest_curve.csv'}", flush=True)

    if args.plot:
        bench_curve = load_index_curve(
            args.data_dir, int(args.start), int(args.end), INITIAL_CASH
        )
        fig_path = plot_equity_curve(
            curve, args.output_dir / "backtest_equity.png", bench_curve
        )
        print(f"净值图已保存: {fig_path}", flush=True)


if __name__ == "__main__":
    main()
