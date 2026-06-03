"""根据当日调仓结果更新 holdings.json。

用法：
  python -u -m src.update_holdings                  # 从 outputs/trade_plan.json 读取
  python -u -m src.update_holdings --plan outputs/buy/20260602_trade_plan.json
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from .config import BUY_DIR, OUTPUT_DIR


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="根据调仓结果更新持仓")
    p.add_argument("--plan", type=Path, default=OUTPUT_DIR / "trade_plan.json",
                    help="调仓计划 JSON（默认 outputs/trade_plan.json）")
    p.add_argument("--holdings", type=Path, default=OUTPUT_DIR / "holdings.json",
                    help="持仓 JSON（默认 outputs/holdings.json）")
    p.add_argument("--dry-run", action="store_true", help="只打印不写入")
    return p.parse_args()


def main() -> None:
    args = parse_args()

    plan = json.loads(args.plan.read_text(encoding="utf-8"))
    sells = [x["ts_code"] for x in plan.get("sell", [])]
    buys = [x["ts_code"] for x in plan.get("buy", [])]

    if args.holdings.exists():
        holdings = json.loads(args.holdings.read_text(encoding="utf-8"))
    else:
        holdings = []

    old_holdings = list(holdings)

    # 执行卖出
    for code in sells:
        if code in holdings:
            holdings.remove(code)

    # 执行买入
    for code in buys:
        if code not in holdings:
            holdings.append(code)

    print(f"交易日: {plan.get('trade_date', '?')}")
    print(f"卖出 {len(sells)} 只: {', '.join(sells)}")
    print(f"买入 {len(buys)} 只: {', '.join(buys)}")
    print(f"持仓 {len(old_holdings)} → {len(holdings)} 只")
    print()
    print("新持仓:")
    for i, code in enumerate(holdings, 1):
        tag = " (新)" if code in buys else ""
        print(f"  {i:2d}. {code}{tag}")

    if args.dry_run:
        print("\n[dry-run] 未写入文件")
    else:
        args.holdings.parent.mkdir(parents=True, exist_ok=True)
        args.holdings.write_text(
            json.dumps(holdings, ensure_ascii=False, indent=2) + "\n",
            encoding="utf-8",
        )
        print(f"\n已更新: {args.holdings}")


if __name__ == "__main__":
    main()
