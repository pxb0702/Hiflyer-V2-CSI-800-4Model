"""
Data Sync CLI for 幻方量化模型训练V2 纯数据CSI800 (highflyer_v2).
Syncs:
  - Historical PIT CSI 300 / CSI 500 constituent snapshots (2018 ~ latest)
  - Historical delisted A-share stocks daily OHLCV + turn + amount + isST
  - 6 broad market indices (000300, 000905, 000906, 000001, 399001, 399006)
  - CSRC industry mapping (`industry_map.json`)
  - Fuses `midfreq_t0` 30m/60m intraday cache (and optionally backfills BaoStock 60m history)

Usage:
  highflyer_v2\\.venv\\Scripts\\python.exe highflyer_v2/sync_data.py
  highflyer_v2\\.venv\\Scripts\\python.exe highflyer_v2/sync_data.py --freq quarterly --sync_60m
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

from config import HighFlyerV2Config
from core.data_feed import sync_all_data_baostock
from core.watchlist import load_watchlist


def main():
    parser = argparse.ArgumentParser(description="Sync CSI 800 + PIT snapshots + delisted + intraday fusion")
    parser.add_argument("--start_date", type=str, default="2018-01-01")
    parser.add_argument("--freq", type=str, default="semi", choices=["semi", "quarterly"])
    parser.add_argument("--max_delisted", type=int, default=300)
    parser.add_argument("--sync_60m", action="store_true", help="Optionally backfill BaoStock 60m intraday bars")
    parser.add_argument("--max_intraday", type=int, default=200)
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args()

    watch = load_watchlist()
    watch_codes = [w["code"] for w in watch]

    meta = sync_all_data_baostock(
        start_date=args.start_date,
        snapshot_freq=args.freq,
        include_pit_history=True,
        include_delisted=True,
        max_delisted=args.max_delisted,
        sync_missing_intraday_60m=args.sync_60m,
        max_intraday_sync=args.max_intraday,
        force_refresh=args.force,
        watchlist_codes=watch_codes,
        verbose=True,
    )
    print("\n=== Sync Summary ===", flush=True)
    for k in (
        "active_csi800_count", "pit_union_count", "delisted_count",
        "pit_snapshots_count", "total_targets", "downloaded", "cached_hit",
        "failed", "intraday_fusion", "total_elapsed_sec",
    ):
        print(f"  {k}: {meta.get(k)}", flush=True)


if __name__ == "__main__":
    main()
