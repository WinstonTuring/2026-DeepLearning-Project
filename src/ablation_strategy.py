"""策略消融实验：行业分散 × 分数加权 2×2 因子设计。

对照组设计：
  A. 等权 + 无行业约束 (score_weight=False, max_per_industry=0) — 基线
  B. 等权 + 行业约束   (score_weight=False, max_per_industry=2)
  C. 分数加权 + 无行业约束 (score_weight=True,  max_per_industry=0)
  D. 分数加权 + 行业约束   (score_weight=True,  max_per_industry=2) — 当前设置

在 2025 测试集上对每个模型 × 每种策略组合进行回测，量化行业分散和分数加权的各自贡献。
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader

from .backtest_engine import run_backtest_realistic, summarize_backtest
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

# 只评估表现较好的 3 个模型 + GRU 作为对比
MODEL_SPECS: list[tuple[str, str, str]] = [
    ("gru", "GRU", "gru"),
    ("mlp", "WindowMLP", "mlp"),
    ("tmpc", "TempConv", "tmpc"),
    ("csr", "CrossSectionalRanker", "csr"),
]

# 2×2 因子设计
STRATEGY_COMBOS = [
    {"label": "等权+无约束", "score_weight": False, "max_per_industry": 0},
    {"label": "等权+行业约束", "score_weight": False, "max_per_industry": 2},
    {"label": "分数加权+无约束", "score_weight": True, "max_per_industry": 0},
    {"label": "分数加权+行业约束", "score_weight": True, "max_per_industry": 2},
]


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="策略消融：行业分散 × 分数加权 2×2 因子")
    p.add_argument(
        "--models-root",
        type=Path,
        default=OUTPUT_DIR / "report",
        help="模型 checkpoint 根目录",
    )
    p.add_argument("--test-start", type=str, default=REPORT_TEST_START)
    p.add_argument("--test-end", type=str, default=REPORT_TEST_END)
    p.add_argument("--data-dir", type=Path, default=DATA_DIR)
    p.add_argument("--cache-dir", type=Path, default=CACHE_DIR)
    p.add_argument("--output-dir", type=Path, default=OUTPUT_DIR / "ablation_strategy")
    p.add_argument("--skip-missing", action="store_true")
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    return p.parse_args()


def _load_model_and_data(
    ckpt: Path,
    data_dir: Path,
    device: torch.device,
    test_start: str,
    test_end: str,
):
    """加载模型和数据，返回 (model, panel, series_map, test_dates, industry_map)"""
    model, cfg = load_checkpoint(ckpt, device)
    n_features = int(cfg.get("n_features", 12))
    panel, series_map, _, _, _, _ = prepare_data(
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
    basic = pd.read_csv(data_dir / "basic.csv", dtype={"ts_code": str})
    industry_map = dict(zip(basic["ts_code"], basic["industry"]))
    return model, panel, series_map, [int(d) for d in test_dates], industry_map


def main() -> None:
    args = parse_args()
    device = torch.device(args.device)
    args.output_dir.mkdir(parents=True, exist_ok=True)

    all_rows: list[dict] = []

    for model_key, label, subdir in MODEL_SPECS:
        ckpt = args.models_root / subdir / "best_model.pt"
        if not ckpt.exists():
            msg = f"跳过 {label}: 未找到 {ckpt}"
            if args.skip_missing:
                print(f"  ⚠ {msg}", flush=True)
                continue
            raise FileNotFoundError(msg)

        print(f"\n{'='*60}", flush=True)
        print(f">>> 消融实验: {label} ({ckpt})", flush=True)
        print(f"{'='*60}", flush=True)

        # 加载模型和数据（只加载一次）
        model, panel, series_map, test_dates, industry_map = _load_model_and_data(
            ckpt, args.data_dir, device, args.test_start, args.test_end
        )

        for combo in STRATEGY_COMBOS:
            sw = combo["score_weight"]
            mpi = combo["max_per_industry"]
            strategy_label = combo["label"]

            print(f"\n  --- {strategy_label} (score_weight={sw}, max_per_industry={mpi}) ---", flush=True)

            ind_map = industry_map if mpi > 0 else None

            curve, metrics = run_backtest_realistic(
                panel,
                series_map,
                model,
                test_dates,
                DEFAULT_WINDOW,
                device,
                DEFAULT_N_HOLD,
                DEFAULT_K_TRADE,
                score_weight=sw,
                max_per_industry=mpi,
                industry_map=ind_map,
            )

            row = {
                "model": label,
                "strategy": strategy_label,
                "score_weight": sw,
                "max_per_industry": mpi,
                "total_return": metrics.get("total_return"),
                "annualized_return": metrics.get("annualized_return"),
                "sharpe_ratio": metrics.get("sharpe_ratio"),
                "max_drawdown": metrics.get("max_drawdown"),
                "final_equity": metrics.get("final_equity"),
                "backtest_n_days": len(curve),
            }
            all_rows.append(row)

            print(
                f"    收益={row['total_return']:+.2%}  "
                f"夏普={row['sharpe_ratio']:.3f}  "
                f"回撤={row['max_drawdown']:.2%}  "
                f"终值={row['final_equity']:,.0f}",
                flush=True,
            )

            # 保存每日净值曲线
            safe_name = strategy_label.replace("+", "_").replace(" ", "")
            curve_path = args.output_dir / f"{subdir}_{safe_name}_curve.csv"
            curve.to_csv(curve_path, index=False)

    if not all_rows:
        raise RuntimeError("没有可评估的模型")

    # === 汇总表 ===
    df = pd.DataFrame(all_rows)
    csv_path = args.output_dir / "ablation_results.csv"
    json_path = args.output_dir / "ablation_results.json"
    df.to_csv(csv_path, index=False)
    json_path.write_text(json.dumps(all_rows, ensure_ascii=False, indent=2), encoding="utf-8")

    # === 透视表：每行=模型，列=策略组合 ===
    print(f"\n{'='*80}", flush=True)
    print("策略消融结果汇总（Sharpe Ratio）", flush=True)
    print(f"{'='*80}", flush=True)

    pivot = df.pivot_table(
        index="model",
        columns="strategy",
        values="sharpe_ratio",
    )
    # 确保列顺序
    desired_cols = [c["label"] for c in STRATEGY_COMBOS]
    pivot = pivot.reindex(columns=[c for c in desired_cols if c in pivot.columns])
    print(pivot.to_string(), flush=True)

    print(f"\n{'='*80}", flush=True)
    print("策略消融结果汇总（累计收益率）", flush=True)
    print(f"{'='*80}", flush=True)

    pivot_ret = df.pivot_table(
        index="model",
        columns="strategy",
        values="total_return",
    )
    pivot_ret = pivot_ret.reindex(columns=[c for c in desired_cols if c in pivot_ret.columns])
    print(pivot_ret.applymap(lambda x: f"{x:+.2%}" if pd.notna(x) else "N/A").to_string(), flush=True)

    # === 贡献分解 ===
    print(f"\n{'='*80}", flush=True)
    print("贡献分解（以等权+无约束为基线）", flush=True)
    print(f"{'='*80}", flush=True)

    for model_label in df["model"].unique():
        sub = df[df["model"] == model_label].set_index("strategy")
        base = sub.loc["等权+无约束", "sharpe_ratio"]
        ind_only = sub.loc["等权+行业约束", "sharpe_ratio"] - base
        sw_only = sub.loc["分数加权+无约束", "sharpe_ratio"] - base
        both = sub.loc["分数加权+行业约束", "sharpe_ratio"] - base
        print(
            f"  {model_label:20s}  "
            f"行业分散贡献={ind_only:+.3f}  "
            f"分数加权贡献={sw_only:+.3f}  "
            f"联合贡献={both:+.3f}",
            flush=True,
        )

    # === 生成 Markdown 报告 ===
    md_lines = [
        "# 策略消融实验：行业分散 × 分数加权",
        "",
        f"测试集：{args.test_start} ~ {args.test_end}",
        f"回测参数：持仓{DEFAULT_N_HOLD}只，每日调仓{DEFAULT_K_TRADE}只，初始资金{INITIAL_CASH:,.0f}",
        "",
        "## 实验设计",
        "",
        "采用 2×2 因子设计，两个因子分别为：",
        "- **仓位分配**：等权 vs 分数加权",
        "- **行业约束**：无约束 vs 同行业最多2只",
        "",
        "## Sharpe Ratio 对比",
        "",
        pivot.to_markdown(),
        "",
        "## 累计收益率对比",
        "",
        pivot_ret.applymap(lambda x: f"{x:+.2%}" if pd.notna(x) else "N/A").to_markdown(),
        "",
        "## 结论",
        "",
        "（待填写）",
    ]

    from .config import INITIAL_CASH  # noqa: F811

    md_path = args.output_dir / "ablation_report.md"
    md_path.write_text("\n".join(md_lines), encoding="utf-8")

    print(f"\n已保存:", flush=True)
    print(f"  {csv_path}", flush=True)
    print(f"  {json_path}", flush=True)
    print(f"  {md_path}", flush=True)


if __name__ == "__main__":
    main()
