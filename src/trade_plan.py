from __future__ import annotations

import argparse
import json
from pathlib import Path

import pandas as pd

from .config import BUY_DIR, DATA_DIR, DEFAULT_K_TRADE, DEFAULT_N_HOLD, INITIAL_CASH, OUTPUT_DIR


def _save_daily_record(plan: dict, trade_date: int, record_dir: Path) -> None:
    """将调仓计划写入 buy/ 目录，便于比赛每日留档。"""
    record_dir.mkdir(parents=True, exist_ok=True)
    plan_path = record_dir / f"{trade_date}_trade_plan.json"
    plan_path.write_text(json.dumps(plan, ensure_ascii=False, indent=2), encoding="utf-8")

    rows: list[dict] = []
    for x in plan.get("sell", []):
        rows.append({"side": "sell", **x})
    for x in plan.get("buy", []):
        rows.append({"side": "buy", **x})
    fp = plan.get("full_position", {})
    for d in fp.get("details", []):
        rows.append({
            "side": "target",
            "ts_code": d["ts_code"],
            "name": d.get("name", ""),
            "open_price": d.get("open_price"),
            "buy_price": d.get("buy_price"),
            "target_shares": d.get("target_shares"),
            "target_value": d.get("target_value"),
            "action": d.get("action", ""),
        })
    if rows:
        pd.DataFrame(rows).to_csv(record_dir / f"{trade_date}_orders.csv", index=False)

    print(f"每日记录: {plan_path}")


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="根据预测分数生成调仓建议")
    p.add_argument("--predictions", type=Path, default=OUTPUT_DIR / "predictions.csv")
    p.add_argument("--holdings", type=Path, default=None, help="当前持仓 JSON 列表，如 [\"600519.SH\"]")
    p.add_argument("--n-hold", type=int, default=DEFAULT_N_HOLD)
    p.add_argument("--k-trade", type=int, default=DEFAULT_K_TRADE)
    p.add_argument("--basic", type=Path, default=DATA_DIR / "basic.csv")
    p.add_argument("--output", type=Path, default=OUTPUT_DIR / "trade_plan.json")
    p.add_argument("--full-position", action="store_true", help="输出满仓调仓建议（含目标股数）")
    p.add_argument("--account-value", type=float, default=INITIAL_CASH, help="账户总资产（满仓模式）")
    p.add_argument("--max-per-industry", type=int, default=2, help="同一行业最多持有几只股票（0=不限制）")
    p.add_argument("--score-weight", action="store_true", help="按预测分数加权分配仓位（默认等权）")
    p.add_argument(
        "--record-dir",
        type=Path,
        default=BUY_DIR,
        help="每日交易记录目录；传空路径可关闭",
    )
    return p.parse_args()


def _get_next_open(daily_dir: Path, trade_date: int, codes: list[str]) -> dict[str, float]:
    """读取交易日次日开盘价（取 trade_date+1 对应的 CSV）。"""
    from datetime import date, timedelta

    year = trade_date // 10000
    month = (trade_date % 10000) // 100
    day = trade_date % 100
    # 找下一个交易日文件（扫描 date >= next_day）
    d = date(year, month, day) + timedelta(days=1)
    opens: dict[str, float] = {}
    for offset in range(1, 8):
        check_date = (date(year, month, day) + timedelta(days=offset)).strftime("%Y%m%d")
        f = daily_dir / f"{check_date}.csv"
        if f.exists():
            df = pd.read_csv(f, dtype={"ts_code": str})
            for _, row in df.iterrows():
                if row["ts_code"] in set(codes) and pd.notna(row.get("open")) and row["open"] > 0:
                    opens[row["ts_code"]] = float(row["open"])
            break  # 找到第一个有数据的交易日就停
    return opens


def _get_latest_close(daily_dir: Path, trade_date: int, codes: list[str]) -> dict[str, float]:
    """读取 trade_date 当日收盘价，用于次日无开盘价时的估算。"""
    f = daily_dir / f"{trade_date}.csv"
    closes: dict[str, float] = {}
    if f.exists():
        df = pd.read_csv(f, dtype={"ts_code": str})
        for _, row in df.iterrows():
            if row["ts_code"] in set(codes) and pd.notna(row.get("close")) and row["close"] > 0:
                closes[row["ts_code"]] = float(row["close"])
    return closes


def _select_diversified(
    ranked_codes: list[str],
    industry_map: dict[str, str],
    n_select: int,
    max_per_industry: int,
    existing_codes: list[str] | None = None,
) -> list[str]:
    """从 ranked_codes（按分数降序）中选 n_select 只，同一行业不超过 max_per_industry。"""
    if max_per_industry <= 0:
        return ranked_codes[:n_select]

    # 统计已有持仓的行业分布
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


def main() -> None:
    args = parse_args()
    pred = pd.read_csv(args.predictions, dtype={"ts_code": str})
    pred = pred.sort_values("score", ascending=False).reset_index(drop=True)

    basic = pd.read_csv(args.basic, dtype={"ts_code": str, "name": str})
    name_map = dict(zip(basic["ts_code"], basic["name"]))
    industry_map = dict(zip(basic["ts_code"], basic["industry"]))

    if args.holdings and args.holdings.exists():
        holdings = json.loads(args.holdings.read_text(encoding="utf-8"))
    else:
        holdings = []

    score_map = dict(zip(pred["ts_code"], pred["score"]))
    trade_date = int(pred["trade_date"].iloc[0])

    plan: dict = {
        "trade_date": trade_date,
        "n_hold": args.n_hold,
        "k_trade": args.k_trade,
        "max_per_industry": args.max_per_industry,
    }

    target_codes: list[str] = []

    if not holdings:
        # 初始建仓：从全市场 Top 中选 n_hold 只，行业分散
        ranked = pred["ts_code"].tolist()
        target_codes = _select_diversified(
            ranked, industry_map, args.n_hold, args.max_per_industry
        )
        plan["action"] = "init"
        plan["buy"] = [
            {"ts_code": c, "name": name_map.get(c, ""), "industry": industry_map.get(c, ""),
             "score": float(score_map[c])}
            for c in target_codes
        ]
        plan["sell"] = []
    else:
        # 调仓：卖最差 k_trade，买入足够数量以达到 n_hold（行业分散）
        ranked = sorted(holdings, key=lambda c: score_map.get(c, -1e9))
        to_sell = ranked[: args.k_trade]
        held = set(holdings)
        remaining = [c for c in holdings if c not in to_sell]

        # 计算需要买入的数量：目标 n_hold - 卖出后剩余
        n_buy = max(args.k_trade, args.n_hold - len(remaining))
        candidates = pred[~pred["ts_code"].isin(held)]["ts_code"].tolist()
        to_buy = _select_diversified(
            candidates, industry_map, n_buy, args.max_per_industry,
            existing_codes=remaining,
        )

        plan["action"] = "rebalance"
        plan["sell"] = [
            {"ts_code": c, "name": name_map.get(c, ""), "industry": industry_map.get(c, ""),
             "score": float(score_map.get(c, 0)), "action": "全部卖出"}
            for c in to_sell
        ]
        plan["buy"] = [
            {"ts_code": c, "name": name_map.get(c, ""), "industry": industry_map.get(c, ""),
             "score": float(score_map[c])}
            for c in to_buy
        ]
        target_codes = sorted(
            remaining + to_buy,
            key=lambda c: score_map.get(c, -1e9),
            reverse=True,
        )[: args.n_hold]

    # --- 满仓模式：计算目标股数 ---
    if args.full_position:
        target_codes = target_codes or pred.head(args.n_hold)["ts_code"].tolist()
        daily_dir = DATA_DIR / "daily"
        opens = _get_next_open(daily_dir, trade_date, target_codes)
        # 次日无开盘价时，用当日收盘价估算
        closes = _get_latest_close(daily_dir, trade_date, target_codes)

        # 计算每只股票的目标金额
        if args.score_weight and target_codes:
            # 按分数加权：先将分数映射到正数，再归一化为权重
            raw_scores = {c: score_map.get(c, 0) for c in target_codes}
            min_s = min(raw_scores.values())
            shifted = {c: s - min_s + 0.01 for c, s in raw_scores.items()}  # 平移到正数
            total_s = sum(shifted.values())
            weight_map = {c: v / total_s for c, v in shifted.items()}
        else:
            weight_map = {c: 1.0 / len(target_codes) for c in target_codes} if target_codes else {}

        full_position_details: list[dict] = []

        for code in target_codes:
            open_px = opens.get(code)
            alloc_value = args.account_value * weight_map.get(code, 0)
            if not open_px:
                # 用收盘价估算
                close_px = closes.get(code)
                if close_px:
                    buy_px = close_px * 1.001  # 加滑点估算
                    target_shares = int(alloc_value / buy_px // 100) * 100
                    if code in (holdings or []):
                        action = f"调仓至{target_shares}股（按收盘价估算）"
                    else:
                        action = f"买入{target_shares}股（按收盘价估算）"
                    full_position_details.append({
                        "ts_code": code, "name": name_map.get(code, ""),
                        "open_price": None, "buy_price": round(buy_px, 3),
                        "target_shares": int(target_shares), "target_value": round(alloc_value, 2),
                        "weight": round(weight_map.get(code, 0) * 100, 1),
                        "action": action,
                    })
                else:
                    full_position_details.append({
                        "ts_code": code, "name": name_map.get(code, ""),
                        "open_price": None, "target_shares": 0, "target_value": round(alloc_value, 2),
                        "weight": round(weight_map.get(code, 0) * 100, 1),
                        "action": "无价格数据，请按市价买入",
                    })
                continue
            # 买入价加滑点
            buy_px = open_px * 1.001
            target_shares = int(alloc_value / buy_px // 100) * 100
            if code in (holdings or []):
                action = f"调仓至{target_shares}股"
            else:
                action = f"买入{target_shares}股"

            full_position_details.append({
                "ts_code": code,
                "name": name_map.get(code, ""),
                "open_price": open_px,
                "buy_price": round(buy_px, 3),
                "target_shares": int(target_shares),
                "target_value": round(target_shares * buy_px, 2),
                "weight": round(weight_map.get(code, 0) * 100, 1),
                "action": action,
            })

        plan["full_position"] = {
            "account_value": args.account_value,
            "weight_mode": "score_weight" if args.score_weight else "equal",
            "details": full_position_details,
        }

        # 打印满仓建议
        weight_mode = "分数加权" if args.score_weight else "等权"
        print(f"\n{'='*70}")
        print(f"满仓调仓建议 | 交易日 {trade_date} | {weight_mode}")
        print(f"账户总值: {args.account_value:,.0f}")
        print(f"{'='*70}")
        print(f"{'代码':<14}{'名称':<10}{'权重':>5}{'目标金额':>10}{'开盘价':>8}{'股数':>7}{'操作':<12}")
        print("-" * 70)
        for d in full_position_details:
            px_str = f"{d['open_price']:.2f}" if d.get("open_price") else "N/A"
            weight_str = f"{d.get('weight', 0):.1f}%"
            alloc_str = f"{d.get('target_value', 0):,.0f}"
            print(
                f"{d['ts_code']:<14}{d['name']:<10}{weight_str:>5}{alloc_str:>10}"
                f"{px_str:>8}{d['target_shares']:>7}  {d['action']}"
            )
        total_invested = sum(d.get("target_value", 0) for d in full_position_details)
        remaining_cash = args.account_value - total_invested
        print("-" * 70)
        print(f"预计投入: {total_invested:,.2f} | 剩余现金: {remaining_cash:,.2f}")
        print(f"{'='*70}\n")

    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(plan, ensure_ascii=False, indent=2), encoding="utf-8")

    if args.record_dir:
        _save_daily_record(plan, trade_date, args.record_dir)

    print(f"交易日 {trade_date} 调仓建议 ({plan['action']}):")
    if args.max_per_industry > 0:
        print(f"  行业分散约束: 同行业最多 {args.max_per_industry} 只")
    if plan.get("sell"):
        print("\n【卖出】")
        for x in plan["sell"]:
            print(f"  {x['ts_code']} {x['name']} ({x.get('industry','')}) score={x['score']:.6f} → {x.get('action','全部卖出')}")
    if plan.get("buy"):
        print("\n【买入】")
        for x in plan["buy"]:
            print(f"  {x['ts_code']} {x['name']} ({x.get('industry','')}) score={x['score']:.6f}")
    print(f"\n已保存: {args.output}")


if __name__ == "__main__":
    main()