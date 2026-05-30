from __future__ import annotations

import re
from pathlib import Path

import numpy as np
import pandas as pd
from tqdm import tqdm

from .config import DATA_DIR

DATE_PATTERN = re.compile(r"^\d{8}$")


def _log(msg: str) -> None:
    print(msg, flush=True)


def _iter_date_files(folder: Path, start_date: str, end_date: str) -> list[Path]:
    if not folder.is_dir():
        raise FileNotFoundError(f"目录不存在: {folder}")

    _log(f"扫描 {folder.name}/ 中的 CSV（按日期筛选 {start_date}~{end_date}）...")
    files: list[Path] = []
    # glob 在数千文件时较慢，用 tqdm 显示扫描进度
    for path in tqdm(
        sorted(folder.glob("*.csv")),
        desc=f"扫描 {folder.name}",
        unit="文件",
        dynamic_ncols=True,
        mininterval=0.3,
    ):
        date_str = path.stem
        if DATE_PATTERN.match(date_str) and start_date <= date_str <= end_date:
            files.append(path)
    _log(f"  命中 {len(files)} 个交易日文件")
    return files


def load_universe(basic_path: Path | None = None) -> set[str]:
    """可交易股票池：剔除北交所（若 market 列缺失则全部纳入）。"""
    basic_path = basic_path or (DATA_DIR / "basic.csv")
    basic = pd.read_csv(basic_path, dtype={"ts_code": str})
    if "market" in basic.columns:
        basic = basic.loc[basic["market"].astype(str) != "北交所"]
    return set(basic["ts_code"].tolist())


def load_st_pairs(st_dir: Path, start_date: str, end_date: str) -> set[tuple[str, int]]:
    """(ts_code, trade_date) 集合，表示当日为 ST。"""
    files = _iter_date_files(st_dir, start_date, end_date)
    pairs: set[tuple[str, int]] = set()
    for path in tqdm(files, desc="读取 ST", unit="日", dynamic_ncols=True, mininterval=0.3):
        df = pd.read_csv(path, usecols=["ts_code", "trade_date"], dtype={"ts_code": str})
        for ts_code, trade_date in zip(df["ts_code"], df["trade_date"]):
            pairs.add((ts_code, int(trade_date)))
    return pairs


def load_daily_panel(
    daily_dir: Path | None = None,
    start_date: str = "20190101",
    end_date: str = "20251231",
    universe: set[str] | None = None,
    cache_path: Path | None = None,
) -> pd.DataFrame:
    """
    读取 daily/*.csv 合并为面板数据。
    可选 parquet 缓存以避免重复读盘。
    """
    daily_dir = daily_dir or (DATA_DIR / "daily")
    if cache_path is not None and cache_path.exists():
        _log(f"从缓存加载: {cache_path}")
        df = pd.read_parquet(cache_path)
        df["ts_code"] = df["ts_code"].astype(str)
        df["trade_date"] = df["trade_date"].astype(int)
        _log(f"缓存加载完成: {len(df):,} 行")
        return df

    files = _iter_date_files(daily_dir, start_date, end_date)
    if not files:
        raise FileNotFoundError(
            f"在 {daily_dir} 未找到 {start_date}~{end_date} 的 daily 文件"
        )

    chunks: list[pd.DataFrame] = []
    for path in tqdm(
        files,
        desc="读取 daily 量价",
        unit="日",
        dynamic_ncols=True,
        mininterval=0.3,
    ):
        day = pd.read_csv(path, dtype={"ts_code": str})
        day["trade_date"] = day["trade_date"].astype(int)
        if universe is not None:
            day = day[day["ts_code"].isin(universe)]
        chunks.append(day)

    with tqdm(total=1, desc="合并排序面板", bar_format="{desc}: {elapsed}") as pbar:
        df = pd.concat(chunks, ignore_index=True)
        df = df.sort_values(["ts_code", "trade_date"]).reset_index(drop=True)
        pbar.update(1)

    if cache_path is not None:
        cache_path.parent.mkdir(parents=True, exist_ok=True)
        with tqdm(total=1, desc="写入 parquet 缓存", bar_format="{desc}: {elapsed}") as pbar:
            df.to_parquet(cache_path, index=False)
            pbar.update(1)
        _log(f"缓存已保存: {cache_path}")

    return df


def mark_st_flags(df: pd.DataFrame, st_pairs: set[tuple[str, int]]) -> pd.DataFrame:
    if not st_pairs:
        out = df.copy()
        out["is_st"] = False
        return out

    st_df = pd.DataFrame(list(st_pairs), columns=["ts_code", "trade_date"])
    st_df["ts_code"] = st_df["ts_code"].astype(str)
    st_df["trade_date"] = st_df["trade_date"].astype(int)
    st_df["is_st"] = True

    with tqdm(total=1, desc="合并 ST 标记", bar_format="{desc}: {elapsed}") as pbar:
        out = df.merge(st_df, on=["ts_code", "trade_date"], how="left")
        out["is_st"] = out["is_st"].fillna(False).infer_objects(copy=False).astype(bool)
        pbar.update(1)
    return out


def _load_daily_aux_folder(
    folder: Path,
    start_date: str,
    end_date: str,
    value_cols: list[str],
    desc: str,
) -> pd.DataFrame | None:
    """读取按日 aux CSV；缺少的 value_cols 补 NaN，避免 usecols 报错。"""
    if not folder.is_dir():
        return None
    files = _iter_date_files(folder, start_date, end_date)
    if not files:
        return None

    sample = pd.read_csv(files[0], nrows=0)
    present = set(sample.columns)
    missing = [c for c in value_cols if c not in present]
    if missing:
        _log(f"  {desc}: 部分列缺失 {missing}，将填 NaN")

    key_cols = ["ts_code", "trade_date"]
    chunks: list[pd.DataFrame] = []
    for path in tqdm(files, desc=desc, unit="日", dynamic_ncols=True, mininterval=0.3):
        day = pd.read_csv(path, dtype={"ts_code": str})
        day["trade_date"] = day["trade_date"].astype(int)
        for col in value_cols:
            if col not in day.columns:
                day[col] = np.nan
        chunks.append(day[key_cols + value_cols])
    if not chunks:
        return None
    return pd.concat(chunks, ignore_index=True)


def _load_index_weights(
    data_dir: Path,
    start_date: str,
    end_date: str,
) -> pd.DataFrame | None:
    """读取沪深300权重数据，返回 (ts_code, trade_date, weight_000300) DataFrame。"""
    iw_dir = data_dir / "index_weight"
    if not iw_dir.is_dir():
        return None

    # 找出沪深300权重文件
    files = sorted(iw_dir.glob("*000300*.csv"))
    if not files:
        # 尝试按日CSV格式
        files = _iter_date_files(iw_dir, start_date, end_date)
        if not files:
            return None

    chunks: list[pd.DataFrame] = []
    for path in tqdm(files, desc="读取指数权重", unit="文件", dynamic_ncols=True, mininterval=0.3):
        try:
            df = pd.read_csv(path, dtype={"ts_code": str})
            if "trade_date" in df.columns:
                df["trade_date"] = df["trade_date"].astype(int)
            # 列名可能不同，找权重列
            weight_col = None
            for c in df.columns:
                if "weight" in c.lower():
                    weight_col = c
                    break
            if weight_col is None:
                continue
            chunks.append(df[["ts_code", "trade_date", weight_col]].rename(
                columns={weight_col: "weight_000300"}
            ))
        except Exception as e:
            _log(f"  跳过权重文件 {path.name}: {e}")

    if not chunks:
        return None
    return pd.concat(chunks, ignore_index=True)


def merge_auxiliary_data(
    panel: pd.DataFrame,
    data_dir: Path,
    start_date: str,
    end_date: str,
) -> pd.DataFrame:
    """合并 metric / moneyflow / index_weight 进阶数据（按日 CSV，左连接）。"""
    out = panel.copy()

    metric = _load_daily_aux_folder(
        data_dir / "metric",
        start_date,
        end_date,
        ["pe_ttm", "pb", "turnover_rate", "volume_ratio"],
        "读取 metric",
    )
    if metric is not None:
        with tqdm(total=1, desc="合并 metric", bar_format="{desc}: {elapsed}") as pbar:
            out = out.merge(metric, on=["ts_code", "trade_date"], how="left")
            pbar.update(1)

    mf = _load_daily_aux_folder(
        data_dir / "moneyflow",
        start_date,
        end_date,
        ["net_mf_amount"],
        "读取 moneyflow",
    )
    if mf is not None:
        with tqdm(total=1, desc="合并 moneyflow", bar_format="{desc}: {elapsed}") as pbar:
            out = out.merge(mf, on=["ts_code", "trade_date"], how="left")
            pbar.update(1)

    iw = _load_index_weights(data_dir, start_date, end_date)
    if iw is not None:
        with tqdm(total=1, desc="合并指数权重", bar_format="{desc}: {elapsed}") as pbar:
            out = out.merge(iw, on=["ts_code", "trade_date"], how="left")
            out["weight_000300"] = out["weight_000300"].fillna(0.0)
            pbar.update(1)

    return out
