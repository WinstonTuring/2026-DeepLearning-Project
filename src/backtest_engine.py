"""
带交易成本、滑点、涨跌停、停牌与 T+1 约束的日频回测引擎。

时间线（每个 signal_date = T）：
  - T 收盘后：用 <=T 的数据算分，生成目标持仓；
  - T+1 开盘：调仓（买入用开盘价+滑点，卖出用开盘价-滑点）；
  - T+1 当日：持仓从开盘持有至收盘计入收益；
  - 卖出：仅允许 can_sell_date <= 执行日 的仓位（T+1）。
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
import torch
from tqdm import tqdm

from .config import (
    BACKTEST_COMMISSION,
    BACKTEST_LIMIT_DOWN_PCT,
    BACKTEST_LIMIT_UP_PCT,
    BACKTEST_LOT_SIZE,
    BACKTEST_SLIPPAGE,
    BACKTEST_STAMP_TAX,
    DEFAULT_K_TRADE,
    DEFAULT_N_HOLD,
    INITIAL_CASH,
)
from .predict import predict_on_date


def summarize_backtest(curve: pd.DataFrame) -> dict:
    if curve.empty or len(curve) < 2:
        return {}
    curve = curve.sort_values("trade_date")
    equity = curve["equity"].astype(float)
    ret = equity.pct_change().dropna()
    total_ret = equity.iloc[-1] / equity.iloc[0] - 1
    n = len(ret)
    ann_ret = (1 + total_ret) ** (252 / max(n, 1)) - 1
    sharpe = (
        float(ret.mean() / (ret.std() + 1e-12) * np.sqrt(252)) if len(ret) > 1 else 0.0
    )
    dd = float((equity / equity.cummax() - 1).min())
    return {
        "total_return": float(total_ret),
        "annualized_return": float(ann_ret),
        "sharpe_ratio": sharpe,
        "max_drawdown": dd,
        "n_days": int(n),
        "final_equity": float(equity.iloc[-1]),
    }


@dataclass
class Position:
    shares: int
    can_sell_date: int  # 最早可卖交易日（含）


@dataclass
class BacktestCosts:
    commission: float = BACKTEST_COMMISSION
    stamp_tax: float = BACKTEST_STAMP_TAX
    slippage: float = BACKTEST_SLIPPAGE
    lot_size: int = BACKTEST_LOT_SIZE
    limit_up_pct: float = BACKTEST_LIMIT_UP_PCT
    limit_down_pct: float = BACKTEST_LIMIT_DOWN_PCT


def _build_market_tables(panel: pd.DataFrame) -> dict:
    idx = ["trade_date", "ts_code"]
    sub = panel.set_index(idx)
    return {
        "open": sub["open"].unstack("ts_code"),
        "close": sub["close"].unstack("ts_code"),
        "pct_chg": sub["pct_chg"].unstack("ts_code") if "pct_chg" in sub.columns else None,
        "vol": sub["vol"].unstack("ts_code"),
    }


def _get_price(table: pd.DataFrame, date: int, code: str) -> float | None:
    if date not in table.index or code not in table.columns:
        return None
    v = table.loc[date, code]
    if pd.isna(v) or v <= 0:
        return None
    return float(v)


def _is_suspended(vol_table: pd.DataFrame | None, date: int, code: str) -> bool:
    if vol_table is None:
        return False
    v = _get_price(vol_table, date, code)
    return v is not None and v == 0


def _is_limit_up(pct_table: pd.DataFrame | None, date: int, code: str) -> bool:
    if pct_table is None:
        return False
    v = _get_price(pct_table, date, code)
    return v is not None and v >= BACKTEST_LIMIT_UP_PCT - 0.01


def _is_limit_down(pct_table: pd.DataFrame | None, date: int, code: str) -> bool:
    if pct_table is None:
        return False
    v = _get_price(pct_table, date, code)
    return v is not None and v <= BACKTEST_LIMIT_DOWN_PCT + 0.01


def _portfolio_value(
    cash: float,
    positions: dict[str, Position],
    price_table: pd.DataFrame,
    date: int,
) -> float:
    total = cash
    for code, pos in positions.items():
        px = _get_price(price_table, date, code)
        if px is not None:
            total += pos.shares * px
    return total


def _trade_cost(amount: float, *, is_sell: bool, costs: BacktestCosts) -> float:
    fee = amount * costs.commission
    if is_sell:
        fee += amount * costs.stamp_tax
    return fee


def _floor_lot(shares: float, lot: int) -> int:
    if shares < lot:
        return 0
    return int(shares // lot) * lot


def run_backtest_simple(
    panel: pd.DataFrame,
    series_map: dict,
    model: torch.nn.Module,
    trade_dates: list[int],
    window: int,
    device: torch.device,
    n_hold: int = DEFAULT_N_HOLD,
    k_trade: int = DEFAULT_K_TRADE,
    initial_cash: float = INITIAL_CASH,
) -> tuple[pd.DataFrame, dict]:
    """旧版简化回测（收盘价、无成本），保留作对比。"""
    close_pivot = panel.pivot_table(
        index="trade_date", columns="ts_code", values="close", aggfunc="last"
    )
    dates = sorted(d for d in trade_dates if d in close_pivot.index)
    holdings: list[str] = []
    equity = initial_cash
    records: list[dict] = []

    for i, date in enumerate(tqdm(dates, desc="简化回测", unit="日", dynamic_ncols=True)):
        if i > 0 and holdings:
            prev = dates[i - 1]
            rets = []
            for code in holdings:
                p0 = _get_price(close_pivot, prev, code)
                p1 = _get_price(close_pivot, date, code)
                if p0 and p1:
                    rets.append(p1 / p0 - 1)
            if rets:
                equity *= 1 + float(np.mean(rets))

        scores_df = predict_on_date(model, panel, series_map, date, window, device, top_k=0)
        if scores_df.empty:
            records.append({"trade_date": date, "equity": equity, "n_hold": len(holdings)})
            continue

        score_map = dict(zip(scores_df["ts_code"], scores_df["score"]))
        if not holdings:
            holdings = scores_df.head(n_hold)["ts_code"].tolist()
        else:
            ranked = sorted(holdings, key=lambda c: score_map.get(c, -1e9))
            to_sell = set(ranked[:k_trade])
            holdings = [c for c in holdings if c not in to_sell]
            to_buy = (
                scores_df[~scores_df["ts_code"].isin(holdings)]
                .head(k_trade)["ts_code"]
                .tolist()
            )
            holdings.extend(to_buy)
            if len(holdings) > n_hold:
                holdings = sorted(
                    holdings, key=lambda c: score_map.get(c, -1e9), reverse=True
                )[:n_hold]

        records.append({"trade_date": date, "equity": equity, "n_hold": len(holdings)})

    curve = pd.DataFrame(records)
    metrics = summarize_backtest(curve)
    metrics["backtest_mode"] = "simple"
    return curve, metrics


def _sell_shares(
    code: str,
    pos: Position,
    sell_shares: int,
    exec_date: int,
    open_px: pd.DataFrame,
    pct_table: pd.DataFrame | None,
    vol_table: pd.DataFrame | None,
    cash: float,
    costs: BacktestCosts,
    stats: dict,
) -> tuple[float, int]:
    """卖出指定股数，返回 (新 cash, 实际卖出股数)。"""
    if sell_shares <= 0:
        return cash, 0
    if exec_date < pos.can_sell_date:
        stats["skipped_t_plus_one"] += 1
        return cash, 0
    if _is_limit_down(pct_table, exec_date, code):
        stats["skipped_sell_limit_down"] += 1
        return cash, 0
    if _is_suspended(vol_table, exec_date, code):
        stats["skipped_suspended"] += 1
        return cash, 0
    px = _get_price(open_px, exec_date, code)
    if not px:
        return cash, 0
    sell_shares = min(sell_shares, pos.shares)
    sell_shares = _floor_lot(sell_shares, costs.lot_size)
    if sell_shares <= 0:
        return cash, 0
    sell_px = px * (1 - costs.slippage)
    proceeds = sell_shares * sell_px
    fee = _trade_cost(proceeds, is_sell=True, costs=costs)
    return cash + proceeds - fee, sell_shares


def _select_diversified_backtest(
    ranked_codes: list[str],
    score_map: dict[str, float],
    industry_map: dict[str, str] | None,
    n_select: int,
    max_per_industry: int,
    existing_codes: list[str] | None = None,
) -> list[str]:
    """回测用的行业分散选股（和 trade_plan 逻辑一致）。"""
    if max_per_industry <= 0 or not industry_map:
        return ranked_codes[:n_select]
    industry_count: dict[str, int] = {}
    if existing_codes:
        for c in existing_codes:
            ind = industry_map.get(c, "未知")
            industry_count[ind] = industry_count.get(ind, 0) + 1
    selected: list[str] = []
    for c in ranked_codes:
        if len(selected) >= n_select:
            break
        ind = industry_map.get(c, "未知")
        if industry_count.get(ind, 0) >= max_per_industry:
            continue
        selected.append(c)
        industry_count[ind] = industry_count.get(ind, 0) + 1
    return selected


def run_backtest_realistic(
    panel: pd.DataFrame,
    series_map: dict,
    model: torch.nn.Module,
    trade_dates: list[int],
    window: int,
    device: torch.device,
    n_hold: int = DEFAULT_N_HOLD,
    k_trade: int = DEFAULT_K_TRADE,
    initial_cash: float = INITIAL_CASH,
    costs: BacktestCosts | None = None,
    score_weight: bool = False,
    max_per_industry: int = 0,
    industry_map: dict[str, str] | None = None,
) -> tuple[pd.DataFrame, dict]:
    costs = costs or BacktestCosts()
    tables = _build_market_tables(panel)
    open_px, close_px = tables["open"], tables["close"]
    dates = sorted(d for d in trade_dates if d in open_px.index and d in close_px.index)
    if len(dates) < 2:
        raise ValueError("回测交易日不足")

    cash = initial_cash
    positions: dict[str, Position] = {}
    records: list[dict] = []
    stats = {
        "skipped_buy_limit_up": 0,
        "skipped_sell_limit_down": 0,
        "skipped_suspended": 0,
        "skipped_t_plus_one": 0,
    }

    date_to_next = {dates[j]: dates[j + 1] for j in range(len(dates) - 1)}

    for i in tqdm(range(len(dates) - 1), desc="现实约束回测", unit="日", dynamic_ncols=True):
        signal_date = dates[i]
        exec_date = dates[i + 1]
        next_after_exec = date_to_next.get(exec_date, exec_date)

        # 注意：不在此处手动调整 cash 的日内收益。
        # 之前的 bug：用 close-open 计算日内收益会丢失隔夜跳空（前收→今开），
        # 且卖出股票的收益也被错误地加到了剩余持仓上。
        # 正确做法：每天收盘时快照组合市值（cash + 持仓×收盘价），
        # 期末权益自然反映 close-to-close 收益。

        scores_df = predict_on_date(
            model, panel, series_map, signal_date, window, device, top_k=0
        )
        if scores_df.empty:
            eq = _portfolio_value(cash, positions, close_px, exec_date)
            records.append(
                {"trade_date": exec_date, "equity": eq, "n_hold": len(positions)}
            )
            continue

        score_map = dict(zip(scores_df["ts_code"], scores_df["score"]))
        tradable = scores_df[~scores_df["ts_code"].apply(
            lambda c: _is_suspended(tables["vol"], exec_date, c)
        )]

        if not positions:
            # 初始建仓：行业分散
            target = _select_diversified_backtest(
                tradable["ts_code"].tolist(), score_map, industry_map,
                n_hold, max_per_industry,
            )
        else:
            held = list(positions.keys())
            ranked_held = sorted(held, key=lambda c: score_map.get(c, -1e9))
            to_sell = ranked_held[:k_trade]
            remaining = [c for c in held if c not in to_sell]
            candidates = tradable[~tradable["ts_code"].isin(held)]["ts_code"].tolist()
            n_buy = max(k_trade, n_hold - len(remaining))
            to_buy = _select_diversified_backtest(
                candidates, score_map, industry_map,
                n_buy, max_per_industry, existing_codes=remaining,
            )
            target = remaining + to_buy
            if len(target) > n_hold:
                target = sorted(target, key=lambda c: score_map.get(c, -1e9), reverse=True)[:n_hold]

        # 计算每只目标股票的目标金额
        port_val = _portfolio_value(cash, positions, open_px, exec_date)
        if port_val <= 0:
            continue

        if score_weight and target:
            # 按分数加权分配
            raw_scores = {c: score_map.get(c, 0) for c in target}
            min_s = min(raw_scores.values())
            shifted = {c: s - min_s + 0.01 for c, s in raw_scores.items()}
            total_s = sum(shifted.values())
            target_values = {c: port_val * v / total_s for c, v in shifted.items()}
        else:
            # 等权分配
            per_val = port_val / max(len(target), 1)
            target_values = {c: per_val for c in target}

        # 先卖：移出 target 的持仓
        for code in list(positions.keys()):
            if code in target:
                continue
            pos = positions[code]
            px = _get_price(open_px, exec_date, code)
            if not px:
                continue
            cash, sold = _sell_shares(
                code,
                pos,
                pos.shares,
                exec_date,
                open_px,
                tables["pct_chg"],
                tables["vol"],
                cash,
                costs,
                stats,
            )
            if sold > 0:
                pos.shares -= sold
                if pos.shares <= 0:
                    del positions[code]

        # 调减 target 内超配（按目标权重再平衡）
        for code in target:
            if code not in positions:
                continue
            px = _get_price(open_px, exec_date, code)
            if not px:
                continue
            buy_px = px * (1 + costs.slippage)
            cur_val = positions[code].shares * buy_px
            tgt_val = target_values.get(code, 0)
            excess_val = cur_val - tgt_val
            if excess_val <= buy_px * costs.lot_size:
                continue
            sell_shares = _floor_lot(excess_val / buy_px, costs.lot_size)
            if sell_shares <= 0:
                continue
            cash, sold = _sell_shares(
                code,
                positions[code],
                sell_shares,
                exec_date,
                open_px,
                tables["pct_chg"],
                tables["vol"],
                cash,
                costs,
                stats,
            )
            if sold > 0:
                positions[code].shares -= sold
                if positions[code].shares <= 0:
                    del positions[code]

        # 后买 / 调仓到目标权重
        bought_codes: list[str] = []
        for code in target:
            if _is_limit_up(tables["pct_chg"], exec_date, code):
                stats["skipped_buy_limit_up"] += 1
                continue
            if _is_suspended(tables["vol"], exec_date, code):
                stats["skipped_suspended"] += 1
                continue
            px = _get_price(open_px, exec_date, code)
            if not px:
                continue
            buy_px = px * (1 + costs.slippage)
            cur_shares = positions[code].shares if code in positions else 0
            cur_val = cur_shares * buy_px
            tgt_val = target_values.get(code, 0)
            delta_val = tgt_val - cur_val
            if delta_val <= buy_px * costs.lot_size:
                continue
            buy_shares = _floor_lot(delta_val / buy_px, costs.lot_size)
            if buy_shares <= 0:
                continue
            cost_amt = buy_shares * buy_px
            fee = _trade_cost(cost_amt, is_sell=False, costs=costs)
            total_need = cost_amt + fee
            if total_need > cash:
                buy_shares = _floor_lot(cash / (buy_px * (1 + costs.commission)), costs.lot_size)
                if buy_shares <= 0:
                    continue
                cost_amt = buy_shares * buy_px
                fee = _trade_cost(cost_amt, is_sell=False, costs=costs)
                total_need = cost_amt + fee
            cash -= total_need
            if code in positions:
                positions[code].shares += buy_shares
            else:
                positions[code] = Position(
                    shares=buy_shares, can_sell_date=next_after_exec
                )
            bought_codes.append(code)

        # 满仓再平衡：将不可买入的市值重新分配给可买入的股票
        if bought_codes and cash > open_px.shape[1] * costs.lot_size * 100:
            for code in bought_codes:
                px = _get_price(open_px, exec_date, code)
                if not px:
                    continue
                buy_px = px * (1 + costs.slippage)
                cur_val = positions[code].shares * buy_px
                port_val = _portfolio_value(cash, positions, open_px, exec_date)
                effective_n = max(len(bought_codes), 1)
                effective_target = port_val / effective_n
                extra_val = effective_target - cur_val
                if extra_val <= buy_px * costs.lot_size:
                    continue
                extra_shares = _floor_lot(extra_val / buy_px, costs.lot_size)
                if extra_shares <= 0:
                    continue
                cost_amt = extra_shares * buy_px
                fee = _trade_cost(cost_amt, is_sell=False, costs=costs)
                total_need = cost_amt + fee
                if total_need > cash:
                    extra_shares = _floor_lot(cash / (buy_px * (1 + costs.commission)), costs.lot_size)
                    if extra_shares <= 0:
                        break
                    cost_amt = extra_shares * buy_px
                    fee = _trade_cost(cost_amt, is_sell=False, costs=costs)
                    total_need = cost_amt + fee
                cash -= total_need
                positions[code].shares += extra_shares

        eq = _portfolio_value(cash, positions, close_px, exec_date)
        records.append(
            {
                "trade_date": exec_date,
                "equity": eq,
                "n_hold": len(positions),
                "cash": cash,
            }
        )

    curve = pd.DataFrame(records)
    metrics = summarize_backtest(curve)
    metrics["backtest_mode"] = "realistic"
    metrics.update({f"stat_{k}": v for k, v in stats.items()})
    return curve, metrics
