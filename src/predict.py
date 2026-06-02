from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from .config import (
    BUY_DIR,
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
    ckpt = torch.load(ckpt_path, map_location=device)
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
    # 只拒绝全 NaN 的行（如停牌），允许部分缺失（如 volume_ratio 延迟更新）
    if np.isnan(series.features[end_idx]).all():
        return False
    return True


def _normalize_models(
    models: torch.nn.Module | list[torch.nn.Module],
) -> list[torch.nn.Module]:
    """单模型与多模型集成统一为列表。"""
    if isinstance(models, torch.nn.Module):
        return [models]
    return list(models)


def predict_on_date(
    models: torch.nn.Module | list[torch.nn.Module],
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

        x = series.features[end_idx - window + 1 : end_idx + 1].copy()
        # 对 NaN 特征做 ffill→bfill→0 填充，避免因单个缺失字段丢弃整只股票
        if np.isnan(x).any():
            df_tmp = pd.DataFrame(x)
            df_tmp = df_tmp.ffill().bfill().fillna(0)
            x = df_tmp.values
        codes.append(ts_code)
        windows.append(normalize_window(x))

    if not windows:
        return pd.DataFrame()

    model_list = _normalize_models(models)

    # Ensemble: average scores across all models
    x_stacked = np.stack(windows, axis=0).astype(np.float32)
    all_scores = np.zeros(len(x_stacked), dtype=np.float32)

    for model in model_list:
        model.eval()
        model.to(device)
        with torch.no_grad():
            for start in range(0, len(x_stacked), infer_batch_size):
                batch_x = torch.from_numpy(x_stacked[start : start + infer_batch_size]).to(device)
                batch_scores = model(batch_x).detach().cpu().numpy()
                all_scores[start : start + len(batch_scores)] += batch_scores

    all_scores /= len(model_list)

    rows = [
        {"trade_date": predict_date, "ts_code": code, "score": score}
        for code, score in zip(codes, all_scores)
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
        default=None,
        nargs="+",
        help="模型权重路径。可指定多个做集成。默认: deploy_model.pt, 不存在则用 best_model.pt",
    )
    parser.add_argument("--predict-date", type=str, default=None, help="YYYYMMDD，默认取数据最新交易日")
    parser.add_argument("--top-k", type=int, default=20)
    parser.add_argument("--output", type=Path, default=OUTPUT_DIR / "predictions.csv")
    parser.add_argument(
        "--record-dir",
        type=Path,
        default=BUY_DIR,
        help="每日交易记录目录，保存 predictions 副本；传空路径可关闭",
    )
    parser.add_argument("--no-cache", action="store_true")
    parser.add_argument(
        "--device",
        default="cuda" if torch.cuda.is_available() else "cpu",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    device = torch.device(args.device)

    # Resolve checkpoint paths
    if args.checkpoint:
        ckpt_paths = args.checkpoint
    else:
        # Default: try deploy_model.pt first, then best_model.pt
        deploy_ckpt = OUTPUT_DIR / "deploy_model.pt"
        best_ckpt = OUTPUT_DIR / "best_model.pt"
        if deploy_ckpt.exists():
            ckpt_paths = [deploy_ckpt]
        elif best_ckpt.exists():
            ckpt_paths = [best_ckpt]
        else:
            raise FileNotFoundError(
                "未找到模型权重，请先运行: python -u -m src.train 或 python -u -m src.train --deploy"
            )

    models = []
    window = DEFAULT_WINDOW
    n_features = DEFAULT_NUM_FEATURES
    feature_profile = "extended"

    for ckpt_path in ckpt_paths:
        if not ckpt_path.exists():
            print(f"  警告: 跳过不存在的权重 {ckpt_path}", flush=True)
            continue
        print(f"加载模型: {ckpt_path}", flush=True)
        model, config = load_checkpoint(ckpt_path, device)
        models.append(model)
        window = int(config.get("window", DEFAULT_WINDOW))
        n_features = int(config.get("n_features", 12))
        feature_profile = resolve_feature_profile(
            config.get("feature_profile"), n_features
        )

    if not models:
        raise RuntimeError("没有成功加载任何模型")

    if len(models) > 1:
        print(f"集成模式: {len(models)} 个模型取平均", flush=True)
    else:
        print("单模型模式", flush=True)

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
        f"(特征={feature_profile}, 模型={len(models)}) ...",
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
        models=models,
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

    if args.record_dir:
        args.record_dir.mkdir(parents=True, exist_ok=True)
        record_path = args.record_dir / f"{predict_date}_predictions.csv"
        result.to_csv(record_path, index=False)
        print(f"每日记录: {record_path}", flush=True)

    print(
        "\n生成调仓建议: python -u -m src.trade_plan "
        f"--predictions {args.output}",
        flush=True,
    )


if __name__ == "__main__":
    main()
