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
    TRAIN_END,
    TRAIN_START,
    VAL_END,
    VAL_START,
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
from .model import build_model


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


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
        cache_dir / f"panel_{load_start}_{load_end}_{feature_profile}.parquet"
        if use_cache
        else None
    )
    raw_cache = cache_dir / f"daily_{load_start}_{load_end}.parquet" if use_cache else None

    if processed_cache is not None and processed_cache.exists():
        print(f"  从特征缓存加载 ({feature_profile}) ...", flush=True)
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
    parser.add_argument("--model", choices=["gru", "mlp", "tmpc"], default="gru")
    parser.add_argument("--window", type=int, default=DEFAULT_WINDOW)
    parser.add_argument("--hidden", type=int, default=DEFAULT_HIDDEN)
    parser.add_argument("--epochs", type=int, default=25)
    parser.add_argument("--patience", type=int, default=8, help="验证 IC 无提升则早停")
    parser.add_argument("--batch-size", type=int, default=1024)
    parser.add_argument("--lr", type=float, default=3e-3)
    parser.add_argument("--weight-decay", type=float, default=1e-4)
    parser.add_argument("--num-workers", type=int, default=0)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--fast", action="store_true")
    parser.add_argument(
        "--deploy",
        action="store_true",
        help="用 2019~最新数据训练 deploy_model.pt（6 月比赛用）",
    )
    parser.add_argument("--no-cache", action="store_true")
    parser.add_argument(
        "--feature-profile",
        choices=["legacy", "extended"],
        default=DEFAULT_FEATURE_PROFILE,
        help="legacy=12维(OHLCV); extended=22维(含基本面/资金流/技术指标/截面排位)",
    )
    parser.add_argument(
        "--device",
        default="cuda" if torch.cuda.is_available() else "cpu",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    set_seed(args.seed)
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
    else:
        load_start, load_end = FULL_LOAD_START, VAL_END
        train_start, train_end = TRAIN_START, TRAIN_END
        val_start, val_end = VAL_START, VAL_END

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

    if args.deploy:
        # 部署：用训练+验证全部样本学习（更多数据）
        all_samples = train_samples + val_samples
        train_ds = StockWindowDataset(all_samples, series_map, window=args.window)
        val_ds = StockWindowDataset(
            val_samples, series_map, window=args.window, return_meta=True
        )
        ckpt_best = args.output_dir / "deploy_model.pt"
    else:
        train_ds = StockWindowDataset(train_samples, series_map, window=args.window)
        val_ds = StockWindowDataset(
            val_samples, series_map, window=args.window, return_meta=True
        )
        ckpt_best = args.output_dir / "best_model.pt"

    print(
        f"数据就绪 | 训练样本: {len(train_ds):,} | 验证样本: {len(val_ds):,}",
        flush=True,
    )

    train_loader = DataLoader(
        train_ds,
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=args.num_workers,
    )
    val_loader = DataLoader(
        val_ds,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.num_workers,
        collate_fn=collate_with_meta,
    )

    model = build_model(
        args.model,
        n_features=n_features,
        window=args.window,
        hidden_dim=args.hidden,
    ).to(device)

    # 若有已训练权重，部署阶段可热启动（特征维数须一致）
    warm = args.output_dir / "best_model.pt"
    if args.deploy and warm.exists():
        ckpt = torch.load(warm, map_location=device, weights_only=False)
        old_cfg = ckpt.get("config", {})
        old_h = old_cfg.get("hidden_dim", 64)
        old_f = old_cfg.get("n_features", 12)
        if old_h == args.hidden and old_f == n_features:
            model.load_state_dict(ckpt["model_state_dict"])
            print(f"从 {warm} 热启动部署训练", flush=True)
        else:
            print(
                f"跳过热启动（checkpoint hidden={old_h} n_features={old_f} "
                f"与当前 hidden={args.hidden} n_features={n_features} 不一致）",
                flush=True,
            )

    loss_fn = nn.HuberLoss()
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=args.lr, weight_decay=args.weight_decay
    )
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode="max", factor=0.5, patience=2, min_lr=1e-5
    )

    run_config = {
        "model": args.model,
        "window": args.window,
        "n_features": n_features,
        "feature_profile": feature_profile,
        "hidden_dim": args.hidden,
        "train_start": train_start,
        "train_end": train_end,
        "val_start": val_start,
        "val_end": val_end,
        "load_start": load_start,
        "load_end": load_end,
        "deploy": args.deploy,
    }

    best_ic = -float("inf")
    stale = 0
    history: list[dict] = []

    for epoch in range(1, args.epochs + 1):
        train_loss = train_one_epoch(
            model, train_loader, optimizer, loss_fn, device, epoch, args.epochs
        )
        val_metrics = evaluate_loader(model, val_loader, device, loss_fn=loss_fn)
        ic = val_metrics.get("ic_mean", float("nan"))
        if np.isfinite(ic):
            scheduler.step(ic)

        row = {"epoch": epoch, "train_loss": train_loss, **val_metrics}
        history.append(row)

        ic_str = f"{ic:.4f}" if np.isfinite(ic) else "nan"
        icir = val_metrics.get("icir", float("nan"))
        icir_str = f"{icir:.4f}" if np.isfinite(icir) else "nan"
        print(
            f"Epoch {epoch:02d} | train_loss={train_loss:.6f} "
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
    with open(args.output_dir / "train_history.json", "w", encoding="utf-8") as f:
        json.dump(history, f, ensure_ascii=False, indent=2)

    print(f"\n训练完成。比赛用模型: {ckpt_best}", flush=True)
    print("下一步:", flush=True)
    print("  python -u -m src.verify", flush=True)
    print("  python -u -m src.backtest", flush=True)
    print("  python -u -m src.predict", flush=True)


if __name__ == "__main__":
    main()
