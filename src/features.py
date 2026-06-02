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
    标签: 下一交易日收益率 close[T+1]/open[T+1] - 1（与 T+1 开盘成交回测对齐）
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

            # --- 新增特征 ---

            # 5日反转：A股短期反转效应强，负的5日动量
            out["ret_5d_reversal"] = -out["ret_ma5"]

            # 涨停板距离：收盘价距涨停价（pre_close*1.1）的百分比距离
            limit_up = pre_close * 1.1
            out["limit_up_proximity"] = (out["close"] - limit_up) / limit_up.replace(0, np.nan)

            # 跌停板距离：收盘价距跌停价（pre_close*0.9）的百分比距离
            limit_down = pre_close * 0.9
            out["limit_down_proximity"] = (out["close"] - limit_down) / limit_down.replace(0, np.nan)

            # 月末效应：当月最后3个交易日标记为1
            date_series = pd.to_datetime(out["trade_date"].astype(str), format="%Y%m%d")
            out["_month"] = date_series.dt.month
            out["_day"] = date_series.dt.day
            # 每只股票每月最后3个交易日
            out["_month_end"] = out.groupby(["ts_code", "trade_date"]).cumcount()
            # 用 groupby transform 计算每月交易日数，然后判断是否为最后3天
            month_group = out.groupby(["ts_code", "_month"])
            out["_days_in_month"] = out.groupby(["ts_code", "_month"])["trade_date"].transform("count")
            out["month_end"] = (out["_days_in_month"] - out["_month_end"] <= 3).astype(np.float32)
            out = out.drop(columns=["_month", "_day", "_month_end", "_days_in_month"], errors="ignore")

            # 节假日效应：春节、国庆等长假前最后2个交易日标记为1
            # 简化实现：检测连续3天以上无数据的gap，标记gap前2天
            out["pre_holiday"] = 0.0
            for code, grp in out.groupby("ts_code"):
                dates = grp["trade_date"].values
                if len(dates) < 3:
                    continue
                # 计算相邻交易日间隔（自然日）
                # 为保留原始索引，使用 Series 计算差值并可使用 .dt 访问
                date_series = pd.Series(pd.to_datetime(dates.astype(str), format="%Y%m%d"), index=grp.index)
                gaps = date_series.diff().dt.days
                # 找到间隔>=4天的位置（说明前面有长假）
                holiday_starts = gaps[gaps >= 4].index
                for idx in holiday_starts:
                    # 标记假期前2个交易日
                    loc = grp.index.get_loc(idx)
                    if loc >= 2:
                        out.loc[grp.index[loc - 1], "pre_holiday"] = 1.0
                        out.loc[grp.index[loc - 2], "pre_holiday"] = 1.0

        # T 行：可交易收益 close[T+1]/open[T+1]-1（与 T+1 开盘成交回测对齐）
        next_open = g["open"].shift(-1)
        next_close = g["close"].shift(-1)
        out["label"] = next_close / next_open - 1
        out = out.replace([np.inf, -np.inf], np.nan)
        pbar.update(1)
    return out


def feature_matrix(df: pd.DataFrame, feature_profile: str = "extended") -> np.ndarray:
    cols = feature_columns_for_profile(feature_profile)
    return df[cols].to_numpy(dtype=np.float32)


def cross_sectional_label(panel: pd.DataFrame) -> pd.DataFrame:
    """将 raw label（close[T+1]/open[T+1]-1）转为当日截面 z-score。"""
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
