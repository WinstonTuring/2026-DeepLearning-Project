from __future__ import annotations

from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = PROJECT_ROOT / "A股数据"
CACHE_DIR = PROJECT_ROOT / "cache"
OUTPUT_DIR = PROJECT_ROOT / "outputs"
BUY_DIR = OUTPUT_DIR / "buy"  # 比赛每日交易记录

DEFAULT_WINDOW = 60
DEFAULT_HIDDEN = 128
DEFAULT_FEATURE_PROFILE = "extended"

# 数据划分（默认：2019-2024 训，2025 验证/早停）
TRAIN_START = "20190101"
TRAIN_END = "20241231"
VAL_START = "20250101"
VAL_END = "20251231"
FULL_LOAD_START = "20170101"

# 实验报告划分：训练≤2023，验证=2024，测试=2025（样本外）
REPORT_TRAIN_START = "20190101"
REPORT_TRAIN_END = "20231231"
REPORT_VAL_START = "20240101"
REPORT_VAL_END = "20241231"
REPORT_TEST_START = "20250101"
REPORT_TEST_END = "20251231"

# 训练标签：T 收盘信号 → T+1 开盘买、T+1 收盘估值（与 backtest_engine 一致）
LABEL_VERSION = "oc_t1_v1"


def panel_cache_path(
    cache_dir: Path, load_start: str, load_end: str, feature_profile: str
) -> Path:
    return cache_dir / f"panel_{load_start}_{load_end}_{feature_profile}_{LABEL_VERSION}.parquet"


# 回测 / 模拟盘默认策略（与实验文档一致）
DEFAULT_N_HOLD = 10
DEFAULT_K_TRADE = 2
INITIAL_CASH = 1_000_000.0

# 回测现实约束（A 股近似）
BACKTEST_COMMISSION = 0.00025  # 双边佣金（万 2.5）
BACKTEST_STAMP_TAX = 0.0005  # 卖出印花税
BACKTEST_SLIPPAGE = 0.001  # 开/平仓滑点
BACKTEST_LOT_SIZE = 100
BACKTEST_LIMIT_UP_PCT = 9.5
BACKTEST_LIMIT_DOWN_PCT = -9.5

LEGACY_FEATURE_COLUMNS = [
    "ret",
    "hl_range",
    "oc_gap",
    "log_vol",
    "log_amt",
    "vwap_dev",
    "ret_ma5",
    "ret_ma10",
    "ret_ma20",
    "vol_ma_ratio",
    "close_ma20_dev",
    "intra_pos",
]

EXTENDED_FEATURE_COLUMNS = LEGACY_FEATURE_COLUMNS + [
    "rsi14",
    "macd_hist",
    "bb_pct",
    "log_pe_ttm",
    "pb",
    "turnover_rate",
    "volume_ratio",
    "net_mf_ratio",
    "ret_cs_rank",
    "turnover_cs_rank",
    # 波动率 + K线 + 截面排位 + 指数权重
    "ret_std10",
    "volatility_ratio",
    "amplitude_5",
    "upper_shadow",
    "lower_shadow",
    "cs_vol_rank",
    "cs_amount_rank",
    "weight_000300",
    # 新增：短期反转 + 涨跌停距离 + 日历效应
    "ret_5d_reversal",
    "limit_up_proximity",
    "limit_down_proximity",
    "month_end",
    "pre_holiday",
]

FEATURE_PROFILES: dict[str, list[str]] = {
    "legacy": LEGACY_FEATURE_COLUMNS,
    "extended": EXTENDED_FEATURE_COLUMNS,
}

# 兼容旧代码引用
FEATURE_COLUMNS = EXTENDED_FEATURE_COLUMNS
DEFAULT_NUM_FEATURES = len(EXTENDED_FEATURE_COLUMNS)


def feature_columns_for_profile(profile: str | None = None) -> list[str]:
    profile = profile or DEFAULT_FEATURE_PROFILE
    if profile not in FEATURE_PROFILES:
        raise ValueError(f"未知特征配置: {profile}")
    return FEATURE_PROFILES[profile]


def resolve_feature_profile(
    profile: str | None = None,
    n_features: int | None = None,
) -> str:
    if profile is not None:
        return profile
    if n_features == len(LEGACY_FEATURE_COLUMNS):
        return "legacy"
    if n_features == len(EXTENDED_FEATURE_COLUMNS):
        return "extended"
    return DEFAULT_FEATURE_PROFILE

# --fast
FAST_TRAIN_START = "20240901"
FAST_TRAIN_END = "20241130"
FAST_VAL_START = "20241201"
FAST_VAL_END = "20241231"
FAST_LOAD_START = "20240601"
