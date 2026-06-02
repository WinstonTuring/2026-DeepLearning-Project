from __future__ import annotations

import argparse
import json
import random
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from tqdm import tqdm

from .config import (
    CACHE_DIR,
    DATA_DIR,
    DEFAULT_FEATURE_PROFILE,
    DEFAULT_HIDDEN,
    DEFAULT_WINDOW,
    feature_columns_for_profile,
    resolve_feature_profile,
    FAST_LOAD_START,
    FAST_TRAIN_END,
    FAST_TRAIN_START,
    FAST_VAL_END,
    FAST_VAL_START,
    FULL_LOAD_START,
    OUTPUT_DIR,
    REPORT_TEST_END,
    REPORT_TRAIN_END,
    REPORT_TRAIN_START,
    REPORT_VAL_END,
    REPORT_VAL_START,
    TRAIN_END,
    TRAIN_START,
    VAL_END,
    VAL_START,
    LABEL_VERSION,
    panel_cache_path,
)
from .data_loader import (
    load_daily_panel,
    load_st_pairs,
    load_universe,
    mark_st_flags,
    merge_auxiliary_data,
)
from .dataset import (
    StockWindowDataset,
    build_sample_index,
    build_stock_series,
    collate_with_meta,
)
from .evaluate import evaluate_loader
from .features import compute_features, cross_sectional_label
from .advanced_model import ICLoss
from .model import build_model


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


class WarmupCosScheduler:
    """Linear warmup + cosine annealing LR scheduler."""

    def __init__(self, optimizer, warmup_steps, total_steps, base_lr, min_lr=1e-6):
        self.optimizer = optimizer
        self.warmup_steps = max(warmup_steps, 1)
        self.total_steps = max(total_steps, 1)
        self.base_lr = base_lr
        self.min_lr = min_lr
        self.current_step = 0

    def step(self):
        self.current_step += 1
        if self.current_step <= self.warmup_steps:
            lr = self.base_lr * self.current_step / self.warmup_steps
        else:
            progress = (self.current_step - self.warmup_steps) / max(
                self.total_steps - self.warmup_steps, 1
            )
            lr = self.min_lr + (self.base_lr - self.min_lr) * 0.5 * (
                1 + np.cos(np.pi * progress)
            )
        for pg in self.optimizer.param_groups:
            pg["lr"] = lr
        return lr


def latest_daily_date(data_dir: Path) -> str:
    daily_dir = data_dir / "daily"
    dates = [p.stem for p in daily_dir.glob("*.csv") if len(p.stem) == 8 and p.stem.isdigit()]
    if not dates:
        raise FileNotFoundError(f"{daily_dir} 无 daily 数据")
    return max(dates)


def prepare_data(
    data_dir: Path,
    load_start: str,
    load_end: str,
    train_start: str,
    train_end: str,
    val_start: str,
    val_end: str,
    window: int,
    cache_dir: Path,
    use_cache: bool,
    feature_profile: str | None = None,
    n_features_hint: int | None = None,
):
    feature_profile = resolve_feature_profile(feature_profile, n_features_hint)
    n_features = len(feature_columns_for_profile(feature_profile))

    cache_dir.mkdir(parents=True, exist_ok=True)
    processed_cache = (
        panel_cache_path(cache_dir, load_start, load_end, feature_profile)
        if use_cache
        else None
    )
    raw_cache = cache_dir / f"daily_{load_start}_{load_end}.parquet" if use_cache else None

    if processed_cache is not None and processed_cache.exists():
        print(
            f"  从特征缓存加载 ({feature_profile}, 标签={LABEL_VERSION}: zscore(close[T+1]/open[T+1]-1)) ...",
            flush=True,
        )
        panel = pd.read_parquet(processed_cache)
        panel["ts_code"] = panel["ts_code"].astype(str)
        panel["trade_date"] = panel["trade_date"].astype(int)
        series_map = build_stock_series(panel, feature_profile)
        train_samples = build_sample_index(
            series_map, window, int(train_start), int(train_end)
        )
        val_samples = build_sample_index(
            series_map, window, int(val_start), int(val_end)
        )
        return panel, series_map, train_samples, val_samples, feature_profile, n_features

    print("  [1/5] 加载股票池 ...", flush=True)
    universe = load_universe(data_dir / "basic.csv")
    print(f"  可交易股票: {len(universe):,} 只", flush=True)

    print("  [2/5] 加载日频量价 ...", flush=True)
    panel = load_daily_panel(
        daily_dir=data_dir / "daily",
        start_date=load_start,
        end_date=load_end,
        universe=universe,
        cache_path=raw_cache,
    )

    if feature_profile == "extended":
        print("  [2b/5] 合并 metric / moneyflow ...", flush=True)
        panel = merge_auxiliary_data(panel, data_dir, load_start, load_end)

    print("  [3/5] 标记 ST ...", flush=True)
    st_pairs = load_st_pairs(data_dir / "stock_st", load_start, load_end)
    panel = mark_st_flags(panel, st_pairs)

    print(f"  [4/5] 计算特征与标签 ({feature_profile})...", flush=True)
    panel = compute_features(panel, feature_profile)
    panel = cross_sectional_label(panel)

    if processed_cache is not None:
        panel.to_parquet(processed_cache, index=False)
        print(f"  特征缓存已保存: {processed_cache}", flush=True)

    print("  [5/5] 构建训练样本索引 ...", flush=True)
    series_map = build_stock_series(panel, feature_profile)
    train_samples = build_sample_index(series_map, window, int(train_start), int(train_end))
    val_samples = build_sample_index(series_map, window, int(val_start), int(val_end))

    return panel, series_map, train_samples, val_samples, feature_profile, n_features



def train_one_epoch(
    model: nn.Module,
    loader: DataLoader,
    optimizer: torch.optim.Optimizer,
    loss_fn: nn.Module,
    device: torch.device,
    epoch: int,
    total_epochs: int,
    use_amp: bool = True,
) -> float:
    model.train()
    total_loss = 0.0
    n = 0
    pbar = tqdm(
        loader,
        desc=f"Epoch {epoch}/{total_epochs} 训练",
        unit="batch",
        dynamic_ncols=True,
        mininterval=0.5,
    )
    for x, y in pbar:
        x = x.to(device)
        y = y.to(device)
        optimizer.zero_grad()
        with torch.cuda.amp.autocast(enabled=use_amp):
            pred = model(x)
            loss = loss_fn(pred, y)
        loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), max_norm=5.0)
        optimizer.step()
        total_loss += float(loss.item()) * x.size(0)
        n += x.size(0)
        pbar.set_postfix(loss=f"{float(loss.item()):.6f}")
    return total_loss / max(n, 1)



def save_checkpoint(path: Path, model: nn.Module, config: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"model_state_dict": model.state_dict(), "config": config}, path)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="训练股票收益预测模型")
    parser.add_argument("--data-dir", type=Path, default=DATA_DIR)
    parser.add_argument("--output-dir", type=Path, default=OUTPUT_DIR)
    parser.add_argument("--cache-dir", type=Path, default=CACHE_DIR)
    parser.add_argument("--model", choices=["gru", "mlp", "tmpc", "csr", "adv", "tfr"], default="gru")
    parser.add_argument("--window", type=int, default=DEFAULT_WINDOW)
    parser.add_argument("--hidden", type=int, default=DEFAULT_HIDDEN)
    parser.add_argument("--epochs", type=int, default=25)
    parser.add_argument("--patience", type=int, default=8, help="验证 IC 无提升则早停")
    parser.add_argument("--batch-size", type=int, default=1024)
    parser.add_argument("--lr", type=float, default=3e-3)
    parser.add_argument("--weight-decay", type=float, default=1e-4)
    parser.add_argument("--num-workers", type=int, default=0)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--seeds", type=int, nargs="+", help="训练多种子模型, 如 --seeds 42 123 2024")
    parser.add_argument("--warmup-steps", type=int, default=50, help="Warmup 步数")
    parser.add_argument("--no-amp", action="store_true", help="关闭混合精度 (默认开启)")
    parser.add_argument("--fast", action="store_true")
    parser.add_argument(
        "--deploy",
        action="store_true",
        help="用 2019~最新数据训练 deploy_model.pt（6 月比赛用）",
    )
    parser.add_argument(
        "--report-split",
        action="store_true",
        help="实验报告划分：训2019-2023，验证2024（测试2025 用 compare_models 评估）",
    )
    parser.add_argument("--no-cache", action="store_true")
    parser.add_argument(
        "--feature-profile",
        choices=["legacy", "extended"],
        default=DEFAULT_FEATURE_PROFILE,
        help="legacy=12维(OHLCV); extended=30维(含基本面/资金流/技术指标/截面排位)",
    )
    parser.add_argument(
        "--device",
        default="cuda" if torch.cuda.is_available() else "cpu",
    )
    return parser.parse_args()


def train_one_run(args, device, panel, series_map, train_samples, val_samples, feature_profile, n_features, seed: int):
    """训练单个种子模型, 返回 best_ic."""
    set_seed(seed)
    if args.seeds:
        seed_suffix = f"_s{seed}"
    else:
        seed_suffix = ""

    train_ds = StockWindowDataset(train_samples, series_map, window=args.window)
    val_ds = StockWindowDataset(val_samples, series_map, window=args.window, return_meta=True)

    train_loader = DataLoader(
        train_ds, batch_size=args.batch_size, shuffle=True, num_workers=args.num_workers
    )
    val_loader = DataLoader(
        val_ds, batch_size=args.batch_size, shuffle=False,
        num_workers=args.num_workers, collate_fn=collate_with_meta,
    )

    model = build_model(
        args.model, n_features=n_features, window=args.window, hidden_dim=args.hidden,
    ).to(device)

    # tfr/adv 模型使用 ICLoss（含截面方差正则，防止分数塌缩）
    if args.model in ("tfr", "adv"):
        loss_fn = ICLoss(delta=1.0, ic_weight=0.5, var_weight=0.01)
        print(f"  使用 ICLoss (ic_weight=0.5, var_weight=0.01)", flush=True)
    else:
        loss_fn = nn.HuberLoss()
    run_lr = args.lr * 0.5 if args.model == "tfr" else args.lr
    if args.model == "tfr" and run_lr != args.lr:
        print(f"  tfr 使用较低学习率: {run_lr:.2e}", flush=True)

    optimizer = torch.optim.AdamW(
        model.parameters(), lr=run_lr, weight_decay=args.weight_decay
    )

    total_steps = args.epochs * max(len(train_loader), 1)
    scheduler = WarmupCosScheduler(
        optimizer, warmup_steps=args.warmup_steps, total_steps=total_steps, base_lr=run_lr,
    )

    # tfr 含多路 Conv+Norm，AMP 下 BatchNorm/GroupNorm 仍可能不稳定
    use_amp = not args.no_amp and device.type == "cuda" and args.model != "tfr"

    if args.report_split:
        split_name = "report"
    elif args.deploy:
        split_name = "deploy"
    else:
        split_name = "default"
    run_config = {
        "model": args.model,
        "window": args.window,
        "n_features": n_features,
        "feature_profile": feature_profile,
        "hidden_dim": args.hidden,
        "seed": seed,
        "split": split_name,
        "train_start": args._train_start,
        "train_end": args._train_end,
        "val_start": args._val_start,
        "val_end": args._val_end,
    }

    if args.deploy:
        ckpt_best = args.output_dir / f"deploy_model{seed_suffix}.pt"
    else:
        ckpt_best = args.output_dir / f"best_model{seed_suffix}.pt"

    best_ic = -float("inf")
    stale = 0
    history: list[dict] = []

    for epoch in range(1, args.epochs + 1):
        train_loss = train_one_epoch(
            model, train_loader, optimizer, loss_fn, device, epoch, args.epochs, use_amp
        )
        scheduler_lr = scheduler.step()
        val_metrics = evaluate_loader(model, val_loader, device, loss_fn=loss_fn)
        ic = val_metrics.get("ic_mean", float("nan"))

        row = {"epoch": epoch, "train_loss": train_loss, "lr": scheduler_lr, **val_metrics}
        history.append(row)

        ic_str = f"{ic:.4f}" if np.isfinite(ic) else "nan"
        icir = val_metrics.get("icir", float("nan"))
        icir_str = f"{icir:.4f}" if np.isfinite(icir) else "nan"
        print(
            f"Epoch {epoch:02d} | lr={scheduler_lr:.2e} | train_loss={train_loss:.6f} "
            f"| val_loss={val_metrics['loss']:.6f} "
            f"| IC={ic_str} | ICIR={icir_str} "
            f"| pred_std={val_metrics.get('pred_std', 0):.2e}",
            flush=True,
        )

        if np.isfinite(ic) and ic > best_ic:
            best_ic = ic
            stale = 0
            save_checkpoint(ckpt_best, model, run_config)
            print(f"  → 保存最佳模型 IC={ic:.4f} -> {ckpt_best}", flush=True)
        else:
            stale += 1
            if stale >= args.patience:
                print(f"早停: 验证 IC 连续 {args.patience} 轮未提升", flush=True)
                break

    args.output_dir.mkdir(parents=True, exist_ok=True)
    with open(args.output_dir / f"train_history{seed_suffix}.json", "w", encoding="utf-8") as f:
        json.dump(history, f, ensure_ascii=False, indent=2)

    return best_ic


def main() -> None:
    args = parse_args()
    device = torch.device(args.device)

    print("=" * 60, flush=True)
    print("训练启动", flush=True)
    print(f"设备: {device} | 模型: {args.model} | hidden={args.hidden}", flush=True)
    print("=" * 60, flush=True)

    if args.fast:
        load_start, load_end = FAST_LOAD_START, FAST_VAL_END
        train_start, train_end = FAST_TRAIN_START, FAST_TRAIN_END
        val_start, val_end = FAST_VAL_START, FAST_VAL_END
    elif args.deploy:
        load_end = latest_daily_date(args.data_dir)
        load_start = FULL_LOAD_START
        train_start, train_end = TRAIN_START, load_end
        val_start, val_end = VAL_START, min(VAL_END, load_end)
        print(f"【部署训练】数据截止 {load_end}，训练区间 {train_start}~{train_end}", flush=True)
    elif args.report_split:
        load_start, load_end = FULL_LOAD_START, REPORT_TEST_END
        train_start, train_end = REPORT_TRAIN_START, REPORT_TRAIN_END
        val_start, val_end = REPORT_VAL_START, REPORT_VAL_END
        print(
            f"【报告划分】训 {train_start}~{train_end} | 验证 {val_start}~{val_end} | "
            f"测试 2025 请运行 compare_models",
            flush=True,
        )
    else:
        load_start, load_end = FULL_LOAD_START, VAL_END
        train_start, train_end = TRAIN_START, TRAIN_END
        val_start, val_end = VAL_START, VAL_END

    # store split info on args for sub-runs
    args._train_start = train_start
    args._train_end = train_end
    args._val_start = val_start
    args._val_end = val_end

    panel, series_map, train_samples, val_samples, feature_profile, n_features = prepare_data(
        data_dir=args.data_dir,
        load_start=load_start,
        load_end=load_end,
        train_start=train_start,
        train_end=train_end,
        val_start=val_start,
        val_end=val_end,
        window=args.window,
        cache_dir=args.cache_dir,
        use_cache=not args.no_cache,
        feature_profile=args.feature_profile,
    )
    print(f"特征配置: {feature_profile} | n_features={n_features}", flush=True)

    if args.deploy and not args.seeds:
        all_samples = train_samples + val_samples
        train_samples = all_samples

    seeds = args.seeds or [args.seed]
    print(f"种子数: {len(seeds)}, 种子: {seeds}", flush=True)

    for seed in seeds:
        print(f"\n{'─' * 40} 种子 {seed} {'─' * 40}", flush=True)
        train_one_run(
            args, device, panel, series_map, train_samples, val_samples,
            feature_profile, n_features, seed,
        )

    print(f"\n训练完成。", flush=True)
    print("下一步:", flush=True)
    print("  python -u -m src.verify", flush=True)
    print("  python -u -m src.backtest", flush=True)
    print("  python -u -m src.predict", flush=True)


if __name__ == "__main__":
    main()