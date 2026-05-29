from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from .config import (
    CACHE_DIR,
    DATA_DIR,
    DEFAULT_NUM_FEATURES,
    DEFAULT_WINDOW,
    OUTPUT_DIR,
    resolve_feature_profile,
)
from .data_loader import (
    load_daily_panel,
    load_st_pairs,
    load_universe,
    mark_st_flags,
    merge_auxiliary_data,
)
from .dataset import build_stock_series, normalize_window
from .features import compute_features
from .model import build_model


def _load_history_start(trade_date: int, window: int, buffer_days: int = 40) -> str:
    """为构造 rolling 特征，向前多取一段日历天。"""
    from datetime import date, timedelta

    year = trade_date // 10000
    month = (trade_date % 10000) // 100
    day = trade_date % 100
    d = date(year, month, day) - timedelta(days=buffer_days + window * 2)
    return d.strftime("%Y%m%d")


def load_checkpoint(ckpt_path: Path, device: torch.device):
    ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)
    config = ckpt["config"]
    model = build_model(
        config["model"],
        n_features=config.get("n_features", DEFAULT_NUM_FEATURES),
        window=config.get("window", DEFAULT_WINDOW),
        hidden_dim=config.get("hidden_dim", 128),
    ).to(device)
    model.load_state_dict(ckpt["model_state_dict"])
    model.eval()
    return model, config


def _valid_series_at_end(series, end_idx: int) -> bool:
    """用序列内字段判断可否推理，避免对 900 万行 panel 逐股筛选。"""
    if series.is_st[end_idx]:
        return False
    if np.isnan(series.features[end_idx]).any():
        return False
    return True


def predict_on_date(
    model: torch.nn.Module,
    panel: pd.DataFrame,
    series_map: dict,
    predict_date: int,
    window: int,
    device: torch.device,
    top_k: int = 20,
    infer_batch_size: int = 2048,
) -> pd.DataFrame:
    codes: list[str] = []
    windows: list[np.ndarray] = []

    for ts_code, series in series_map.items():
        dates = series.trade_dates
        idx_list = np.where(dates == predict_date)[0]
        if len(idx_list) == 0:
            continue
        end_idx = int(idx_list[0])
        if end_idx < window - 1:
            continue
        if not _valid_series_at_end(series, end_idx):
            continue

        x = series.features[end_idx - window + 1 : end_idx + 1]
        if np.isnan(x).any():
            continue
        codes.append(ts_code)
        windows.append(normalize_window(x.copy()))

    if not windows:
        return pd.DataFrame()

    scores: list[float] = []
    model.eval()
    with torch.no_grad():
        for start in range(0, len(windows), infer_batch_size):
            batch_x = np.stack(windows[start : start + infer_batch_size], axis=0)
            x_tensor = torch.from_numpy(batch_x.astype(np.float32)).to(device)
            batch_scores = model(x_tensor).detach().cpu().numpy()
            scores.extend(batch_scores.tolist())

    rows = [
        {"trade_date": predict_date, "ts_code": code, "score": score}
        for code, score in zip(codes, scores)
    ]
    result = pd.DataFrame(rows)
    if result.empty:
        return result

    result = result.sort_values("score", ascending=False).reset_index(drop=True)
    result["rank"] = result.index + 1
    if top_k > 0:
        print("\nTop 预测分数股票:")
        print(result.head(top_k).to_string(index=False))
    return result


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="加载模型并对最新/指定日期出分")
    parser.add_argument("--data-dir", type=Path, default=DATA_DIR)
    parser.add_argument("--cache-dir", type=Path, default=CACHE_DIR)
    parser.add_argument(
        "--checkpoint",
        type=Path,
        default=OUTPUT_DIR / "deploy_model.pt",
        help="默认 deploy_model.pt，不存在则用 best_model.pt",
    )
    parser.add_argument("--predict-date", type=str, default=None, help="YYYYMMDD，默认取数据最新交易日")
    parser.add_argument("--top-k", type=int, default=20)
    parser.add_argument("--output", type=Path, default=OUTPUT_DIR / "predictions.csv")
    parser.add_argument("--no-cache", action="store_true")
    parser.add_argument(
        "--device",
        default="cuda" if torch.cuda.is_available() else "cpu",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    device = torch.device(args.device)

    ckpt = args.checkpoint
    if not ckpt.exists():
        ckpt = OUTPUT_DIR / "best_model.pt"
    if not ckpt.exists():
        raise FileNotFoundError(
            "未找到模型权重，请先运行: python -u -m src.train 或 python -u -m src.train --deploy"
        )
    print(f"加载模型: {ckpt}", flush=True)

    model, config = load_checkpoint(ckpt, device)
    window = int(config.get("window", DEFAULT_WINDOW))
    n_features = int(config.get("n_features", 12))
    feature_profile = resolve_feature_profile(
        config.get("feature_profile"), n_features
    )

    if args.predict_date:
        predict_date = int(args.predict_date)
    else:
        daily_dir = args.data_dir / "daily"
        latest_file = max(daily_dir.glob("*.csv"), key=lambda p: p.stem)
        predict_date = int(latest_file.stem)

    load_start = _load_history_start(predict_date, window)
    load_end = str(predict_date)

    raw_cache = (
        args.cache_dir / f"daily_{load_start}_{load_end}.parquet"
        if not args.no_cache
        else None
    )
    feat_cache = (
        args.cache_dir / f"panel_{load_start}_{load_end}_{feature_profile}.parquet"
        if not args.no_cache
        else None
    )

    print(
        f"加载 {load_start} ~ {load_end} 数据，预测交易日 {predict_date} "
        f"(特征={feature_profile}) ...",
        flush=True,
    )
    if feat_cache is not None and feat_cache.exists():
        panel = pd.read_parquet(feat_cache)
        panel["ts_code"] = panel["ts_code"].astype(str)
        panel["trade_date"] = panel["trade_date"].astype(int)
    else:
        universe = load_universe(args.data_dir / "basic.csv")
        panel = load_daily_panel(
            daily_dir=args.data_dir / "daily",
            start_date=load_start,
            end_date=load_end,
            universe=universe,
            cache_path=raw_cache,
        )
        if feature_profile == "extended":
            panel = merge_auxiliary_data(panel, args.data_dir, load_start, load_end)
        st_pairs = load_st_pairs(args.data_dir / "stock_st", load_start, load_end)
        panel = mark_st_flags(panel, st_pairs)
        panel = compute_features(panel, feature_profile)
        if feat_cache is not None:
            panel.to_parquet(feat_cache, index=False)

    series_map = build_stock_series(panel, feature_profile)

    result = predict_on_date(
        model=model,
        panel=panel,
        series_map=series_map,
        predict_date=predict_date,
        window=window,
        device=device,
        top_k=args.top_k,
    )

    if result.empty:
        raise RuntimeError(f"在 {predict_date} 未生成任何预测，请检查数据或模型。")

    args.output.parent.mkdir(parents=True, exist_ok=True)
    result.to_csv(args.output, index=False)
    print(f"\n共 {len(result)} 只股票出分，已保存: {args.output}", flush=True)
    print(
        "\n生成调仓建议: python -u -m src.trade_plan "
        f"--predictions {args.output}",
        flush=True,
    )


if __name__ == "__main__":
    main()
