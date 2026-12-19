"""
Standalone Double-OOS Backtest Viewer for highflyer_v2 (Ensemble or Single Model).
Usage:
  highflyer_v2\\.venv\\Scripts\\python.exe highflyer_v2/run_backtest.py --portfolio
  highflyer_v2\\.venv\\Scripts\\python.exe highflyer_v2/run_backtest.py --code 002463
"""

import argparse
import os
import sys

if sys.platform == "win32":
    try:
        sys.stdout.reconfigure(encoding="utf-8")
        sys.stderr.reconfigure(encoding="utf-8")
    except Exception:
        pass

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, BASE_DIR)

import pandas as pd
from rich.console import Console
from rich.table import Table

from config import HighFlyerV2Config
from core.data_feed import DATA_DIR
from core.engine import BacktestEngineHFV2
from core.metrics import calculate_performance_metrics
from core.watchlist import load_watchlist


def main():
    parser = argparse.ArgumentParser(description="Standalone Double-OOS backtest runner (highflyer_v2)")
    parser.add_argument("--code", type=str, default=None)
    parser.add_argument("--portfolio", action="store_true")
    parser.add_argument("--entry_prob", type=float, default=0.50)
    parser.add_argument("--exit_prob", type=float, default=0.45)
    args = parser.parse_args()

    cfg = HighFlyerV2Config(entry_score_threshold=args.entry_prob, exit_score_threshold=args.exit_prob)
    oos_dir = os.path.join(DATA_DIR, "oos_predictions")
    console = Console()
    watch = load_watchlist()
    targets = watch if (args.portfolio or not args.code) else [w for w in watch if w["code"] == args.code]

    tbl = Table(title="highflyer_v2 Double-OOS Ensemble Backtest (2021~2026)", header_style="bold cyan")
    for col in ("Code", "Name", "Days", "Ret%", "Bench%", "Alpha%", "Sharpe", "MaxDD%", "Trades", "Win%", "Final(¥)"):
        tbl.add_column(col)

    tot_init, tot_final, tot_bench, tot_trades = 0.0, 0.0, 0.0, 0
    for item in targets:
        p = os.path.join(oos_dir, f"{item['code']}_ensemble_oos.csv")
        if not os.path.exists(p):
            continue
        df = pd.read_csv(p)
        df["date"] = pd.to_datetime(df["date"])
        df = df[df["date"] >= pd.to_datetime(cfg.eval_start_date)].reset_index(drop=True)
        if len(df) < 15:
            continue
        res = BacktestEngineHFV2(cfg).run(df, stock_code=item["code"])
        m = calculate_performance_metrics(res["equity_curve"], res["trades"], cfg.initial_cash)
        if not m:
            continue
        tot_init += cfg.initial_cash
        tot_final += m["final_equity"]
        tot_bench += cfg.initial_cash * (1.0 + m["benchmark_return_pct"] / 100.0)
        tot_trades += m["total_trades"]
        tbl.add_row(
            item["code"], item["name"], str(m["trading_days"]),
            f"{m['total_return_pct']:+.2f}%", f"{m['benchmark_return_pct']:+.2f}%", f"{m['excess_return_pct']:+.2f}%",
            f"{m['sharpe_ratio']:.2f}", f"-{m['max_drawdown_pct']:.2f}%", str(m["total_trades"]),
            f"{m['win_rate_pct']:.1f}%", f"¥{m['final_equity']:,.0f}",
        )
    if len(targets) > 1 and tot_init > 0:
        r = (tot_final - tot_init) / tot_init * 100.0
        b = (tot_bench - tot_init) / tot_init * 100.0
        tbl.add_row("TOTAL", "Equal", "-", f"{r:+.2f}%", f"{b:+.2f}%", f"{r-b:+.2f}%", "-", "-", str(tot_trades), "-", f"¥{tot_final:,.0f}")
    console.print(tbl)


if __name__ == "__main__":
    main()
