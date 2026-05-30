from __future__ import annotations

import numpy as np
import pandas as pd
from tqdm import tqdm

from .config import feature_columns_for_profile


def _ema(series: pd.Series, span: int) -> pd.Series:
    return series.ewm(span=span, adjust=False).mean()


def compute_features(
    df: pd.DataFrame,
    feature_profile: str = "extended",
) -> pd.DataFrame:
    """
    在面板数据上计算特征与标签。
    标签: 下一交易日收益率 close_{t+1}/close_t - 1
    """
    with tqdm(total=1, desc="计算特征与标签", bar_format="{desc}: {elapsed}") as pbar:
        out = df.sort_values(["ts_code", "trade_date"]).copy()
        g = out.groupby("ts_code", sort=False)

        pre_close = out["pre_close"].replace(0, np.nan)
        out["ret"] = np.log(out["close"] / pre_close)
        out["hl_range"] = (out["high"] - out["low"]) / out["close"].replace(0, np.nan)
        out["oc_gap"] = (out["open"] - pre_close) / pre_close
        out["log_vol"] = np.log1p(out["vol"].clip(lower=0))
        out["log_amt"] = np.log1p(out["amount"].clip(lower=0))

        vwap = out["vwap"].replace(0, np.nan)
        out["vwap_dev"] = (out["close"] - vwap) / vwap

        out["ret_ma5"] = g["ret"].transform(lambda s: s.rolling(5, min_periods=5).sum())
        out["ret_ma10"] = g["ret"].transform(lambda s: s.rolling(10, min_periods=10).sum())
        out["ret_ma20"] = g["ret"].transform(lambda s: s.rolling(20, min_periods=20).sum())

        vol_ma20 = g["vol"].transform(lambda s: s.rolling(20, min_periods=20).mean())
        out["vol_ma_ratio"] = out["vol"] / vol_ma20.replace(0, np.nan)

        close_ma20 = g["close"].transform(lambda s: s.rolling(20, min_periods=20).mean())
        out["close_ma20_dev"] = (out["close"] - close_ma20) / close_ma20.replace(0, np.nan)

        hl = (out["high"] - out["low"]).replace(0, np.nan)
        out["intra_pos"] = (out["close"] - out["low"]) / hl

        if feature_profile == "extended":
            # RSI(14)
            delta = g["close"].diff()
            gain = delta.clip(lower=0)
            loss = (-delta).clip(lower=0)
            avg_gain = gain.groupby(out["ts_code"]).transform(
                lambda s: s.rolling(14, min_periods=14).mean()
            )
            avg_loss = loss.groupby(out["ts_code"]).transform(
                lambda s: s.rolling(14, min_periods=14).mean()
            )
            rs = avg_gain / avg_loss.replace(0, np.nan)
            out["rsi14"] = 100 - (100 / (1 + rs))

            # MACD histogram
            ema12 = g["close"].transform(lambda s: _ema(s, 12))
            ema26 = g["close"].transform(lambda s: _ema(s, 26))
            macd = ema12 - ema26
            signal = macd.groupby(out["ts_code"]).transform(lambda s: _ema(s, 9))
            out["macd_hist"] = macd - signal

            # 布林带 %B
            ma20 = g["close"].transform(lambda s: s.rolling(20, min_periods=20).mean())
            std20 = g["close"].transform(lambda s: s.rolling(20, min_periods=20).std())
            upper = ma20 + 2 * std20
            lower = ma20 - 2 * std20
            out["bb_pct"] = (out["close"] - lower) / (upper - lower).replace(0, np.nan)

            # 基本面（来自 metric 合并列）
            if "pe_ttm" in out.columns:
                out["log_pe_ttm"] = np.log1p(out["pe_ttm"].clip(lower=0))
            else:
                out["log_pe_ttm"] = np.nan
            if "pb" not in out.columns:
                out["pb"] = np.nan
            if "turnover_rate" not in out.columns:
                out["turnover_rate"] = np.nan
            if "volume_ratio" not in out.columns:
                out["volume_ratio"] = np.nan

            # 资金流向
            if "net_mf_amount" in out.columns:
                denom = out["amount"].replace(0, np.nan)
                out["net_mf_ratio"] = out["net_mf_amount"] / denom
            else:
                out["net_mf_ratio"] = np.nan

            # 截面排位（当日全市场分位数，仅用当日信息）
            out["ret_cs_rank"] = out.groupby("trade_date")["ret"].rank(pct=True)
            tr = out["turnover_rate"]
            out["turnover_cs_rank"] = out.groupby("trade_date")[tr.name].rank(pct=True)

            # 波动率
            ret10_std = g["ret"].transform(lambda s: s.rolling(10, min_periods=10).std())
            ret20_std = g["ret"].transform(lambda s: s.rolling(20, min_periods=20).std())
            out["ret_std10"] = ret10_std
            out["volatility_ratio"] = ret10_std / ret20_std.replace(0, np.nan)

            # 5日振幅
            high_5 = g["high"].transform(lambda s: s.rolling(5, min_periods=5).max())
            low_5 = g["low"].transform(lambda s: s.rolling(5, min_periods=5).min())
            out["amplitude_5"] = high_5 / out["close"].replace(0, np.nan) - 1

            # K线影线
            higher = out[["open", "close"]].max(axis=1)
            lower = out[["open", "close"]].min(axis=1)
            out["upper_shadow"] = (out["high"] - higher) / out["close"].replace(0, np.nan)
            out["lower_shadow"] = (lower - out["low"]) / out["close"].replace(0, np.nan)

            # 截面波动率 / 成交额分位数
            out["cs_vol_rank"] = out.groupby("trade_date")["ret_std10"].rank(pct=True)
            out["cs_amount_rank"] = out.groupby("trade_date")["amount"].rank(pct=True)

            # 指数权重（来自 index_weight 合并列，若不存在则填 0）
            if "weight_000300" not in out.columns:
                out["weight_000300"] = 0.0

        out["label"] = g["close"].shift(-1) / out["close"] - 1
        out = out.replace([np.inf, -np.inf], np.nan)
        pbar.update(1)
    return out


def feature_matrix(df: pd.DataFrame, feature_profile: str = "extended") -> np.ndarray:
    cols = feature_columns_for_profile(feature_profile)
    return df[cols].to_numpy(dtype=np.float32)


def cross_sectional_label(panel: pd.DataFrame) -> pd.DataFrame:
    """将 label 转为当日截面 z-score。"""
    out = panel.copy()
    out["label"] = out.groupby("trade_date")["label"].transform(
        lambda x: (x - x.mean()) / (x.std() + 1e-8)
    )
    return out


def is_valid_row(row: pd.Series, feature_profile: str = "extended") -> bool:
    cols = feature_columns_for_profile(feature_profile)
    if row.get("is_st", False):
        return False
    if pd.isna(row["label"]):
        return False
    if pd.isna(row[cols]).any():
        return False
    return True


def is_valid_predict_row(row: pd.Series, feature_profile: str = "extended") -> bool:
    cols = feature_columns_for_profile(feature_profile)
    if row.get("is_st", False):
        return False
    if pd.isna(row[cols]).any():
        return False
    return True
