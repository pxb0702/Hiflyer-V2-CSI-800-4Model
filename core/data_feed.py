"""
Anti-Survivorship-Bias CSI 800 + Delisted + PIT Snapshot + Intraday Data Pipeline (highflyer_v2).

Data sources (zero EastMoney proxy dependency for historical bulk sync):
1. BaoStock (direct TCP socket, stable & free):
   - Historical semi-annual / quarterly CSI 300 & CSI 500 constituent snapshots (2018~latest)
   - Historical delisted A-share list (`query_stock_basic`, type=1, status=0, outDate >= 2018-01-01)
   - Forward-adjusted daily OHLCV + turnover rate (`turn`) + `amount` + `pctChg` + `isST`
   - Broad market index daily bars (`000001`, `000300`, `000905`, `000906`, `399001`, `399006`)
   - CSRC industry classifications (`query_stock_industry`)
   - Historical 30m/60m intraday bars (optional backfill)
2. Local workspace cache fusion:
   - Directly reads `midfreq_t0/data/cache/{code}_60m.csv` and `{code}_30m.csv`!
   - Reads current CSI 800 list from `midfreq_t0/data/universe_csi800.json` or AkShare `index_stock_cons_csindex`.
   - Reuses `highflyer_v1/data/cache/watchlist` for quick watchlist seed fallback.
3. Fast Parquet storage (`data/cache/daily_parquet/`, `data/cache/intraday_agg/`) so 1M+ samples load in seconds.
"""

from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timedelta
import json
import os
import time
from typing import Any, Dict, List, Optional, Set, Tuple
import warnings

import numpy as np
import pandas as pd

from core.features import aggregate_intraday_features
from core.live_feed import attach_limit_flags, fetch_batch_index_quotes, fetch_batch_live_quotes
from core.progress import reset_progress_logs, update_progress

warnings.filterwarnings("ignore")

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
PARENT_DIR = os.path.dirname(BASE_DIR)
DATA_DIR = os.path.join(BASE_DIR, "data")
CACHE_DIR = os.path.join(DATA_DIR, "cache")
DAILY_DIR = os.path.join(CACHE_DIR, "daily_parquet")
INDEX_DIR = os.path.join(CACHE_DIR, "indices")
INTRA_AGG_DIR = os.path.join(CACHE_DIR, "intraday_agg")
WATCHLIST_DIR = os.path.join(CACHE_DIR, "watchlist")
for _d in (DATA_DIR, CACHE_DIR, DAILY_DIR, INDEX_DIR, INTRA_AGG_DIR, WATCHLIST_DIR):
    os.makedirs(_d, exist_ok=True)

PIT_SNAPSHOTS_FILE = os.path.join(DATA_DIR, "pit_csi800_snapshots.json")
DELISTED_META_FILE = os.path.join(DATA_DIR, "delisted_stocks.json")
INDUSTRY_MAP_FILE = os.path.join(DATA_DIR, "industry_map.json")
UNIVERSE_META_FILE = os.path.join(DATA_DIR, "universe_meta.json")
DATASET_STATS_FILE = os.path.join(DATA_DIR, "dataset_stats.json")

MIDFREQ_CACHE_DIR = os.path.join(PARENT_DIR, "midfreq_t0", "data", "cache")
MIDFREQ_UNIVERSE_FILE = os.path.join(PARENT_DIR, "midfreq_t0", "data", "universe_csi800.json")
V1_WATCHLIST_CACHE_DIR = os.path.join(PARENT_DIR, "highflyer_v1", "data", "cache", "watchlist")
V1_UNIVERSE_CACHE_DIR = os.path.join(PARENT_DIR, "highflyer_v1", "data", "cache", "universe")

INDEX_CODES: Dict[str, str] = {
    "000300": "sh.000300",  # 沪深300
    "000905": "sh.000905",  # 中证500
    "000906": "sh.000906",  # 中证800
    "000001": "sh.000001",  # 上证指数
    "399001": "sz.399001",  # 深证成指
    "399006": "sz.399006",  # 创业板指
}


def to_bs_code(code: str) -> str:
    clean = "".join(filter(str.isdigit, str(code))).zfill(6)
    prefix = "sh" if clean.startswith(("6", "5", "9")) else "sz"
    return f"{prefix}.{clean}"


def strip_code(bs_code: str) -> str:
    s = str(bs_code).strip()
    if "." in s:
        s = s.split(".")[-1]
    return "".join(filter(str.isdigit, s)).zfill(6)


def generate_snapshot_dates(start_date: str = "2018-01-01", end_date: Optional[str] = None, freq: str = "semi") -> List[str]:
    """Generate historical rebalancing snapshot dates (semi-annual or quarterly) up to end_date."""
    end_dt = pd.to_datetime(end_date) if end_date else pd.to_datetime(datetime.now().strftime("%Y-%m-%d"))
    start_dt = pd.to_datetime(start_date)
    months = (6, 12) if freq == "semi" else (3, 6, 9, 12)
    dates = []
    for y in range(start_dt.year, end_dt.year + 1):
        for m in months:
            d = pd.Timestamp(year=y, month=m, day=20)
            if start_dt <= d <= end_dt - pd.Timedelta(days=3):
                dates.append(d.strftime("%Y-%m-%d"))
    # Always include latest available date
    if not dates or dates[-1] < (end_dt - pd.Timedelta(days=45)).strftime("%Y-%m-%d"):
        dates.append((end_dt - pd.Timedelta(days=5)).strftime("%Y-%m-%d"))
    return sorted(set(dates))


def _rs_to_rows(rs) -> List[List[str]]:
    rows = []
    if rs is None or getattr(rs, "error_code", "1") != "0":
        return rows
    while rs.next():
        rows.append(rs.get_row_data())
    return rows


def _clean_bs_daily_df(rows: List[List[str]], fields: List[str], code: str, is_index: bool = False) -> Optional[pd.DataFrame]:
    if not rows:
        return None
    df = pd.DataFrame(rows, columns=fields)
    df["date"] = pd.to_datetime(df["date"], errors="coerce")
    num_cols = [c for c in ("open", "high", "low", "close", "volume", "amount", "turn", "pctChg", "isST") if c in df.columns]
    for c in num_cols:
        df[c] = pd.to_numeric(df[c], errors="coerce")
    df = df.dropna(subset=["date", "open", "high", "low", "close"])
    df = df[(df["close"] > 0) & (df["open"] > 0) & (df["high"] > 0) & (df["low"] > 0)]
    if df.empty:
        return None

    rename_map = {"amount": "turnover", "pctChg": "pct_change", "isST": "is_st"}
    df = df.rename(columns=rename_map)
    if "turnover" not in df.columns:
        df["turnover"] = df["volume"].fillna(0.0) * df["close"]
    else:
        df["turnover"] = df["turnover"].fillna(0.0)
    if "volume" in df.columns:
        df["volume"] = df["volume"].fillna(0.0)
    if "turn" not in df.columns:
        df["turn"] = 0.0
    else:
        df["turn"] = df["turn"].fillna(0.0)
    if "pct_change" not in df.columns:
        df["pct_change"] = df["close"].pct_change().fillna(0.0) * 100.0
    else:
        df["pct_change"] = df["pct_change"].fillna(0.0)

    df = df.drop_duplicates(subset=["date"]).sort_values("date").reset_index(drop=True)
    # Remove suspended zero-volume days for individual stocks (keeps delisting auction days if vol>0)
    if not is_index and "volume" in df.columns:
        df = df[df["volume"] > 0].reset_index(drop=True)
    if df.empty:
        return None
    if not is_index:
        df = attach_limit_flags(df, code)
    return df


def _save_parquet(df: pd.DataFrame, path: str) -> None:
    try:
        df.to_parquet(path, index=False)
    except Exception:
        csv_fallback = path.replace(".parquet", ".csv")
        df.to_csv(csv_fallback, index=False)


def _load_parquet(path: str, start_date: Optional[str] = None, end_date: Optional[str] = None) -> Optional[pd.DataFrame]:
    df = None
    if os.path.exists(path):
        try:
            df = pd.read_parquet(path)
        except Exception:
            df = None
    if df is None:
        csv_p = path.replace(".parquet", ".csv")
        if os.path.exists(csv_p):
            try:
                df = pd.read_csv(csv_p)
            except Exception:
                df = None
    if df is None or df.empty or "date" not in df.columns:
        return None
    df["date"] = pd.to_datetime(df["date"])
    if start_date:
        df = df[df["date"] >= pd.to_datetime(start_date)]
    if end_date:
        df = df[df["date"] <= pd.to_datetime(end_date)]
    if df.empty:
        return None
    return df.drop_duplicates(subset=["date"]).sort_values("date").reset_index(drop=True)


def fetch_current_csi800_constituents(force_refresh: bool = False) -> List[Dict[str, str]]:
    """Fetch current CSI 800 list, reusing midfreq_t0 cache first to avoid unnecessary calls."""
    if not force_refresh and os.path.exists(MIDFREQ_UNIVERSE_FILE):
        try:
            with open(MIDFREQ_UNIVERSE_FILE, "r", encoding="utf-8") as f:
                data = json.load(f)
            if isinstance(data, list) and len(data) >= 700:
                return data
        except Exception:
            pass
    try:
        import akshare as ak
        seen: Dict[str, Dict[str, str]] = {}
        for sym in ("000300", "000905"):
            df = ak.index_stock_cons_csindex(symbol=sym)
            if df is not None and not df.empty:
                for _, row in df.iterrows():
                    code = str(row.get("成分券代码", "")).strip().zfill(6)
                    name = str(row.get("成分券名称", code)).strip()
                    if len(code) == 6 and code.isdigit() and code not in seen:
                        seen[code] = {"code": code, "name": name, "index": sym}
        if len(seen) >= 700:
            return list(seen.values())
    except Exception:
        pass
    return []


def _fetch_stock_daily_sina(code6: str, start_date: str, end_date: str) -> Optional[pd.DataFrame]:
    """Fast forward-adjusted daily OHLCV + amount + turnover fetch via AkShare Sina (~0.8s/stock, works for delisted)."""
    try:
        import akshare as ak
        prefix = "sh" if code6.startswith(("6", "5", "9")) else "sz"
        sym = f"{prefix}{code6}"
        df = ak.stock_zh_a_hist_sina(
            symbol=sym,
            start_date=start_date.replace("-", ""),
            end_date=end_date.replace("-", ""),
            adjust="qfq",
        )
        if df is None or df.empty:
            return None
        df = df.copy()
        df["date"] = pd.to_datetime(df["date"], errors="coerce")
        for c in ("open", "high", "low", "close", "volume", "amount", "turnover"):
            if c in df.columns:
                df[c] = pd.to_numeric(df[c], errors="coerce")
        df = df.dropna(subset=["date", "open", "high", "low", "close"])
        df = df[(df["close"] > 0) & (df["open"] > 0) & (df["high"] > 0) & (df["low"] > 0)]
        if df.empty:
            return None
        # Normalize Sina columns to match BaoStock schema: turnover=amount(RMB), turn=turnover_rate(%)
        turn_raw = df["turnover"].fillna(0.0) if "turnover" in df.columns else pd.Series(0.0, index=df.index)
        turn_pct = turn_raw * 100.0 if (len(turn_raw) > 0 and turn_raw.quantile(0.95) < 1.5) else turn_raw
        out = pd.DataFrame({
            "date": df["date"],
            "open": df["open"],
            "high": df["high"],
            "low": df["low"],
            "close": df["close"],
            "volume": df["volume"].fillna(0.0) if "volume" in df.columns else 0.0,
            "turnover": df["amount"].fillna(0.0) if "amount" in df.columns else (df["volume"].fillna(0.0) * df["close"]),
            "turn": turn_pct.fillna(0.0),
        })
        out = out.drop_duplicates(subset=["date"]).sort_values("date").reset_index(drop=True)
        out = out[out["volume"] > 0].reset_index(drop=True)
        if out.empty:
            return None
        out["pct_change"] = out["close"].pct_change().fillna(0.0) * 100.0
        out["is_st"] = 0
        return attach_limit_flags(out, code6)
    except Exception:
        return None


def sync_all_data_baostock(
    start_date: str = "2018-01-01",
    end_date: Optional[str] = None,
    snapshot_freq: str = "semi",
    include_pit_history: bool = True,
    include_delisted: bool = True,
    max_delisted: int = 300,
    sync_missing_intraday_60m: bool = False,
    max_intraday_sync: int = 200,
    force_refresh: bool = False,
    watchlist_codes: Optional[List[str]] = None,
    max_workers: int = 10,
    verbose: bool = True,
) -> Dict[str, Any]:
    """
    Perform a full anti-survivorship-bias CSI 800 data sync using BaoStock:
      1. Historical semi-annual/quarterly CSI 300 & CSI 500 PIT snapshots
      2. Historical delisted A-shares (outDate >= start_date)
      3. Broad market index daily bars (000300, 000905, 000906, 000001, 399001, 399006)
      4. CSRC industry mapping (`industry_map.json`)
      5. Daily OHLCV + real `turn` (turnover rate) + `amount` + `isST` for all union stocks + delisted + watchlist
      6. Fuses `midfreq_t0` 30m/60m intraday bars into `data/cache/intraday_agg/{code}.parquet`
    """
    import baostock as bs

    end_dt_str = end_date or datetime.now().strftime("%Y-%m-%d")
    t0 = time.time()
    reset_progress_logs()
    update_progress(
        active=True, phase="sync", stage="init",
        message="正在准备历史 PIT 快照 / 退市名单 / 行业分类 / 市场指数...",
        current=0, total=100, pct=2.0, elapsed_sec=0.0,
        log_line="开始同步 CSI 800 + 退市股 + PIT 历史快照数据", force=True,
    )

    # Check if metadata (PIT snapshots, delisted list, industry map, 6 indices) already exist
    need_bs_meta = (
        force_refresh
        or (include_pit_history and not os.path.exists(PIT_SNAPSHOTS_FILE))
        or (include_delisted and not os.path.exists(DELISTED_META_FILE))
        or not os.path.exists(INDUSTRY_MAP_FILE)
        or any(not os.path.exists(os.path.join(INDEX_DIR, f"{c}.parquet")) for c in INDEX_CODES)
    )

    lg = None
    if need_bs_meta or sync_missing_intraday_60m:
        lg = bs.login()
        if lg.error_code != "0":
            raise RuntimeError(f"BaoStock login failed: {lg.error_code} {lg.error_msg}")

    try:
        # 1. Historical PIT snapshots
        snapshots: Dict[str, List[str]] = {}
        pit_names: Dict[str, str] = {}
        if not force_refresh and os.path.exists(PIT_SNAPSHOTS_FILE):
            try:
                with open(PIT_SNAPSHOTS_FILE, "r", encoding="utf-8") as f:
                    snapshots = json.load(f)
            except Exception:
                snapshots = {}

        if include_pit_history and (force_refresh or len(snapshots) < 6):
            snap_dates = generate_snapshot_dates(start_date, end_dt_str, freq=snapshot_freq)
            if verbose:
                print(f"[Sync] Fetching {len(snap_dates)} historical PIT CSI 800 snapshots ({snapshot_freq})...", flush=True)
            for sd in snap_dates:
                codes_set: Set[str] = set()
                for qfn in (bs.query_hs300_stocks, bs.query_zz500_stocks):
                    rs = qfn(date=sd)
                    for row in _rs_to_rows(rs):
                        if len(row) >= 3:
                            c6 = strip_code(row[1])
                            if len(c6) == 6:
                                codes_set.add(c6)
                                pit_names[c6] = str(row[2]).strip()
                if len(codes_set) >= 600:
                    snapshots[sd] = sorted(codes_set)
            with open(PIT_SNAPSHOTS_FILE, "w", encoding="utf-8") as f:
                json.dump(snapshots, f, ensure_ascii=False, indent=2)
        elif verbose:
            print(f"[Sync] Reusing {len(snapshots)} cached PIT snapshots.", flush=True)

        # Current CSI 800 list
        cur_csi800 = fetch_current_csi800_constituents()
        cur_codes = {item["code"] for item in cur_csi800}
        for item in cur_csi800:
            pit_names.setdefault(item["code"], item["name"])

        if cur_codes:
            latest_key = max(snapshots.keys()) if snapshots else ""
            if latest_key < (pd.to_datetime(end_dt_str) - pd.Timedelta(days=30)).strftime("%Y-%m-%d"):
                snapshots[end_dt_str] = sorted(cur_codes)
                with open(PIT_SNAPSHOTS_FILE, "w", encoding="utf-8") as f:
                    json.dump(snapshots, f, ensure_ascii=False, indent=2)

        # 2. Delisted A-share stock list (combining BaoStock SH+SZ + AkShare SZ fallback)
        delisted_list: List[Dict[str, str]] = []
        if include_delisted:
            if not force_refresh and os.path.exists(DELISTED_META_FILE):
                try:
                    with open(DELISTED_META_FILE, "r", encoding="utf-8") as f:
                        delisted_list = json.load(f)
                except Exception:
                    delisted_list = []
            if force_refresh or not delisted_list:
                seen_del: Dict[str, Dict[str, str]] = {}
                if verbose:
                    print("[Sync] Fetching historical delisted A-share list (BaoStock + AkShare SZ)...", flush=True)
                try:
                    import akshare as ak
                    sz_del = ak.stock_info_sz_delist(symbol="终止上市公司")
                    if sz_del is not None and not sz_del.empty:
                        for _, row in sz_del.iterrows():
                            c6 = strip_code(str(row.get("证券代码", "")))
                            out_d = str(row.get("终止上市日期", "")).strip()[:10]
                            ipo_d = str(row.get("上市日期", "")).strip()[:10]
                            nm = str(row.get("证券简称", c6)).strip()
                            if c6.startswith(("00", "30")) and out_d >= start_date:
                                seen_del[c6] = {"code": c6, "bs_code": to_bs_code(c6), "name": nm, "ipo_date": ipo_d, "out_date": out_d}
                                pit_names[c6] = nm
                except Exception as e:
                    if verbose:
                        print(f"  [Warn] AkShare SZ delist skipped: {e}", flush=True)

                # BaoStock query_stock_basic (captures SH + SZ delisted stocks)
                try:
                    rs_basic = bs.query_stock_basic()
                    for row in _rs_to_rows(rs_basic):
                        if len(row) >= 6 and row[4] == "1" and row[5] == "0":
                            bs_c, name, ipo_d, out_d = row[0], row[1], row[2], row[3]
                            c6 = strip_code(bs_c)
                            if c6.startswith(("60", "68", "00", "30")) and out_d >= start_date:
                                seen_del[c6] = {
                                    "code": c6, "bs_code": bs_c, "name": str(name).strip(),
                                    "ipo_date": ipo_d, "out_date": out_d,
                                }
                                pit_names[c6] = str(name).strip()
                except Exception as e:
                    if verbose:
                        print(f"  [Warn] BaoStock stock_basic skipped: {e}", flush=True)
                    try:
                        bs.login()
                    except Exception:
                        pass

                # Fallback: diff historical all-stock list (2018-06-29 vs recent) to catch SH delistings if needed
                if sum(1 for k in seen_del if k.startswith("6")) < 5:
                    try:
                        rs_old = bs.query_all_stock(day="2018-06-29")
                        old_map = {strip_code(r[0]): str(r[2]).strip() for r in _rs_to_rows(rs_old) if len(r) >= 3 and r[0].startswith(("sh.60", "sz.00", "sz.30"))}
                        rs_new = bs.query_all_stock(day=(pd.to_datetime(end_dt_str) - pd.Timedelta(days=10)).strftime("%Y-%m-%d"))
                        new_set = {strip_code(r[0]) for r in _rs_to_rows(rs_new) if len(r) >= 1}
                        for c6, nm in old_map.items():
                            if c6 not in new_set and c6 not in seen_del:
                                seen_del[c6] = {"code": c6, "bs_code": to_bs_code(c6), "name": nm, "ipo_date": "", "out_date": "delisted_2018+"}
                                pit_names[c6] = nm
                    except Exception:
                        pass

                delisted_list = list(seen_del.values())
                pit_union = set().union(*snapshots.values()) if snapshots else set()
                pit_d = [d for d in delisted_list if d["code"] in pit_union]
                other_d = sorted([d for d in delisted_list if d["code"] not in pit_union], key=lambda x: x["out_date"], reverse=True)
                delisted_list = pit_d + other_d[: max(0, max_delisted - len(pit_d))]
                with open(DELISTED_META_FILE, "w", encoding="utf-8") as f:
                    json.dump(delisted_list, f, ensure_ascii=False, indent=2)
                if verbose:
                    print(f"  [Delisted] Collected {len(delisted_list)} delisted stocks (PIT CSI800 overlap={len(pit_d)})", flush=True)

        delisted_codes = {d["code"] for d in delisted_list}

        # 3. Industry mapping
        industry_map: Dict[str, str] = {}
        if not force_refresh and os.path.exists(INDUSTRY_MAP_FILE):
            try:
                with open(INDUSTRY_MAP_FILE, "r", encoding="utf-8") as f:
                    industry_map = json.load(f)
            except Exception:
                industry_map = {}

        if force_refresh or len(industry_map) < 500:
            if verbose:
                print("[Sync] Fetching CSRC industry classifications via BaoStock...", flush=True)
            rs_ind = bs.query_stock_industry()
            for row in _rs_to_rows(rs_ind):
                # updateDate, code, code_name, industry, industryClassification
                if len(row) >= 4:
                    c6 = strip_code(row[1])
                    ind = str(row[3]).strip()
                    if len(c6) == 6 and ind:
                        industry_map[c6] = ind
                    if len(c6) == 6 and row[2] and c6 not in pit_names:
                        pit_names[c6] = str(row[2]).strip()
            with open(INDUSTRY_MAP_FILE, "w", encoding="utf-8") as f:
                json.dump(industry_map, f, ensure_ascii=False, indent=2)

        # 4. Broad market indices (only if missing/stale or force_refresh)
        if lg is not None:
            if verbose:
                print("[Sync] Syncing 6 broad market indices (2018~latest)...", flush=True)
            idx_fields = ["date", "open", "high", "low", "close", "volume", "amount", "pctChg"]
            idx_fields_str = ",".join(idx_fields)
            for code6, bs_code in INDEX_CODES.items():
                out_p = os.path.join(INDEX_DIR, f"{code6}.parquet")
                if not force_refresh and os.path.exists(out_p):
                    age_h = (time.time() - os.path.getmtime(out_p)) / 3600.0
                    if age_h < 18.0:
                        continue
                rs = bs.query_history_k_data_plus(
                    bs_code, idx_fields_str, start_date=start_date, end_date=end_dt_str, frequency="d", adjustflag="3"
                )
                df = _clean_bs_daily_df(_rs_to_rows(rs), idx_fields, code6, is_index=True)
                if df is not None:
                    _save_parquet(df, out_p)

        # Logout BaoStock before fast multi-threaded Sina downloads (unless 60m backfill needed later)
        if lg is not None and not sync_missing_intraday_60m:
            try:
                bs.logout()
                lg = None
            except Exception:
                pass

        # 5. Build target universe union: PIT CSI 800 union + current CSI 800 + delisted + watchlist
        pit_union_all: Set[str] = set(cur_codes)
        for codes_list in snapshots.values():
            pit_union_all.update(codes_list)
        watch_set = {strip_code(c) for c in (watchlist_codes or [])}
        all_targets = sorted(pit_union_all | delisted_codes | watch_set)
        n_total = len(all_targets)

        if verbose:
            print(
                f"[Sync] Target universe: {n_total} unique stocks "
                f"(active CSI800={len(cur_codes)}, PIT union={len(pit_union_all)}, delisted={len(delisted_codes)}, watch={len(watch_set)}) "
                f"via {max_workers}-thread Sina fast feed",
                flush=True,
            )
        update_progress(
            active=True, phase="sync", stage="daily_download",
            message=f"正在并发下载日线数据 (0/{n_total}, {max_workers}线程 Sina 高速通道)...",
            current=0, total=n_total, pct=0.0, elapsed_sec=time.time() - t0,
            log_line=f"目标股票池 {n_total} 只 (活跃CSI800={len(cur_codes)}, 历史并集={len(pit_union_all)}, 退市={len(delisted_codes)}, 自选={len(watch_set)})",
            force=True,
        )

        synced = 0
        cached_hit = 0
        failed = 0
        done_cnt = 0
        t_dl = time.time()
        to_download: List[Tuple[str, bool, str]] = []

        for code6 in all_targets:
            is_watch = code6 in watch_set
            out_p = os.path.join(WATCHLIST_DIR if is_watch else DAILY_DIR, f"{code6}.parquet")
            if not force_refresh and os.path.exists(out_p):
                age_h = (time.time() - os.path.getmtime(out_p)) / 3600.0
                if age_h < 20.0 or (code6 in delisted_codes and os.path.getsize(out_p) > 2000):
                    cached_hit += 1
                    done_cnt += 1
                    continue
            to_download.append((code6, is_watch, out_p))

        def _dl_one(item: Tuple[str, bool, str]) -> Tuple[str, bool, str]:
            c6, _is_w, out_p = item
            df = _fetch_stock_daily_sina(c6, start_date=start_date, end_date=end_dt_str)
            if df is not None and len(df) >= 20:
                _save_parquet(df, out_p)
                return c6, True, f"{len(df)} bars"
            return c6, False, "empty"

        failed_codes: List[str] = []
        if to_download:
            # Initialize py_mini_racer V8 pool safely once on the main thread before threading
            _ = _fetch_stock_daily_sina("000001", "2026-12-01", end_dt_str)
        with ThreadPoolExecutor(max_workers=min(max_workers, 8)) as pool:
            futs = [pool.submit(_dl_one, it) for it in to_download]
            for fut in as_completed(futs):
                c6, ok, info_s = fut.result()
                done_cnt += 1
                if ok:
                    synced += 1
                else:
                    failed += 1
                    failed_codes.append(c6)
                el_dl = max(0.01, time.time() - t_dl)
                dl_done = synced + failed
                rate = dl_done / el_dl
                rem = max(0, len(to_download) - dl_done)
                eta = rem / rate if rate > 0.05 else None
                nm = pit_names.get(c6, c6)
                update_progress(
                    active=True, phase="sync", stage="daily_download",
                    message=f"正在下载日线 {done_cnt}/{n_total} ({c6} {nm}) | 新增 {synced} / 缓存 {cached_hit} / 待补 {failed}",
                    current=done_cnt, total=n_total,
                    elapsed_sec=time.time() - t0,
                    rate_text=f"{rate:.1f} 股/秒",
                    eta_sec=eta,
                    detail={
                        "downloaded": synced, "cached": cached_hit, "failed": failed,
                        "current_code": c6, "current_name": nm,
                        "delisted_count": len(delisted_codes), "pit_snapshots": len(snapshots),
                    },
                    log_line=f"{c6} {nm}: {'OK ' + info_s if ok else 'MISS (加入补拉)'}" if (done_cnt % 25 == 0 or not ok) else None,
                    min_interval_sec=0.4,
                    force=(done_cnt == n_total or done_cnt % 50 == 0),
                )
                if verbose and (done_cnt % 100 == 0 or done_cnt == n_total):
                    print(
                        f"  [Daily] {done_cnt}/{n_total} ({done_cnt/n_total*100:.1f}%) | "
                        f"new={synced}, cached={cached_hit}, miss={failed} | {rate:.1f} stk/s | ETA={eta:.0f}s" if eta else
                        f"  [Daily] {done_cnt}/{n_total} ({done_cnt/n_total*100:.1f}%) | new={synced}, cached={cached_hit}, miss={failed}",
                        flush=True,
                    )

        # Quick summary fallback note for any codes Sina missed (often merged/pre-2018 delisted)
        if failed_codes and verbose:
            print(f"  [Info] {len(failed_codes)} codes returned empty from Sina (e.g. {failed_codes[:8]}). Trying BaoStock fallback (up to 40)...", flush=True)
        if failed_codes:
            bs_retry = failed_codes[:40]
            try:
                if lg is None:
                    lg = bs.login()
                stock_fields = ["date", "open", "high", "low", "close", "volume", "amount", "turn", "pctChg", "isST"]
                s_str = ",".join(stock_fields)
                recovered = 0
                for ri, c6 in enumerate(bs_retry, 1):
                    out_p = os.path.join(WATCHLIST_DIR if c6 in watch_set else DAILY_DIR, f"{c6}.parquet")
                    rs = bs.query_history_k_data_plus(to_bs_code(c6), s_str, start_date=start_date, end_date=end_dt_str, frequency="d", adjustflag="2")
                    df = _clean_bs_daily_df(_rs_to_rows(rs), stock_fields, c6, is_index=False)
                    if df is not None and len(df) >= 20:
                        _save_parquet(df, out_p)
                        synced += 1
                        failed = max(0, failed - 1)
                        recovered += 1
                    update_progress(
                        active=True, phase="sync", stage="baostock_fallback",
                        message=f"BaoStock 补拉缺失股 {ri}/{len(bs_retry)} (已恢复 {recovered} 只)...",
                        current=n_total - len(bs_retry) + ri, total=n_total,
                        elapsed_sec=time.time() - t0,
                        min_interval_sec=0.5,
                    )
                if verbose and recovered:
                    print(f"  [BaoStock Fallback] Recovered {recovered}/{len(bs_retry)} stocks!", flush=True)
            except Exception as e:
                if verbose:
                    print(f"  [Warn] BaoStock fallback skipped: {e}", flush=True)

        # Save universe metadata
        meta = {
            "updated_at": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
            "start_date": start_date,
            "end_date": end_dt_str,
            "active_csi800_count": len(cur_codes),
            "pit_union_count": len(pit_union_all),
            "delisted_count": len(delisted_codes),
            "pit_snapshots_count": len(snapshots),
            "pit_snapshot_dates": sorted(snapshots.keys()),
            "total_targets": len(all_targets),
            "downloaded": synced,
            "cached_hit": cached_hit,
            "failed": failed,
            "names": pit_names,
            "active_csi800_codes": sorted(cur_codes),
            "delisted_codes": sorted(delisted_codes),
            "watchlist_codes": sorted(watch_set),
        }
        with open(UNIVERSE_META_FILE, "w", encoding="utf-8") as f:
            json.dump(meta, f, ensure_ascii=False, indent=2)

        # 6. Optional BaoStock 60m backfill for intraday distribution features (off by default for speed)
        if sync_missing_intraday_60m:
            bs_60m_start = max(start_date, "2024-01-01")
            cand_codes = sorted(cur_codes | watch_set)[:max_intraday_sync]
            if verbose:
                print(f"[Sync] Backfilling BaoStock 60m bars ({bs_60m_start}~{end_dt_str}) for {len(cand_codes)} stocks...", flush=True)
            m_fields = ["date", "time", "open", "high", "low", "close", "volume", "amount"]
            m_str = ",".join(m_fields)
            for idx_i, c6 in enumerate(cand_codes, 1):
                agg_p = os.path.join(INTRA_AGG_DIR, f"{c6}.parquet")
                if not force_refresh and os.path.exists(agg_p):
                    continue
                rs = bs.query_history_k_data_plus(
                    to_bs_code(c6), m_str, start_date=bs_60m_start, end_date=end_dt_str, frequency="60", adjustflag="2"
                )
                rows = _rs_to_rows(rs)
                if not rows:
                    continue
                mdf = pd.DataFrame(rows, columns=m_fields)
                mdf["datetime"] = pd.to_datetime(mdf["time"].str[:14], format="%Y%m%d%H%M%S", errors="coerce")
                mdf["trade_date"] = mdf["date"]
                mdf["bar_time"] = mdf["datetime"].dt.strftime("%H:%M")
                mdf = mdf.rename(columns={"amount": "turnover"})
                df30 = _read_midfreq_intraday(c6, "30m")
                agg = aggregate_intraday_features(df_60m=mdf, df_30m=df30)
                if not agg.empty:
                    agg.reset_index().to_parquet(agg_p, index=False)
                if verbose and idx_i % 50 == 0:
                    print(f"  [60m] {idx_i}/{len(cand_codes)}", flush=True)

    finally:
        if lg is not None:
            try:
                bs.logout()
            except Exception:
                pass

    # Always fuse local midfreq_t0 30m/60m cache (fast, local disk only)
    fused_info = fuse_midfreq_t0_intraday_cache(verbose=verbose)
    meta["intraday_fusion"] = fused_info
    meta["total_elapsed_sec"] = round(time.time() - t0, 1)
    with open(UNIVERSE_META_FILE, "w", encoding="utf-8") as f:
        json.dump(meta, f, ensure_ascii=False, indent=2)
    update_progress(
        active=False, phase="done", stage="sync_complete",
        message=f"数据同步完成！新增 {meta['downloaded']} 只 / 缓存 {meta['cached_hit']} 只 / 日内融合 {fused_info['codes_fused']} 只",
        current=meta["total_targets"], total=meta["total_targets"], pct=100.0,
        elapsed_sec=meta["total_elapsed_sec"],
        log_line=f"同步完成，总耗时 {meta['total_elapsed_sec']}s",
        force=True,
    )
    return meta


def _read_midfreq_intraday(code: str, timeframe: str) -> Optional[pd.DataFrame]:
    p = os.path.join(MIDFREQ_CACHE_DIR, f"{code}_{timeframe}.csv")
    if not os.path.exists(p):
        return None
    try:
        df = pd.read_csv(p)
        if df.empty or "datetime" not in df.columns:
            return None
        return df
    except Exception:
        return None


def fuse_midfreq_t0_intraday_cache(verbose: bool = True) -> Dict[str, int]:
    """Scan `midfreq_t0/data/cache` for all `*_60m.csv` and `*_30m.csv` and cache daily aggregated Parquet features."""
    if not os.path.exists(MIDFREQ_CACHE_DIR):
        return {"codes_fused": 0, "files_60m": 0, "files_30m": 0}

    codes_60: Set[str] = set()
    codes_30: Set[str] = set()
    for fname in os.listdir(MIDFREQ_CACHE_DIR):
        if fname.endswith("_60m.csv") and len(fname) >= 14:
            codes_60.add(fname[:6])
        elif fname.endswith("_30m.csv") and len(fname) >= 14:
            codes_30.add(fname[:6])

    all_codes = sorted(codes_60 | codes_30)
    fused = 0
    for c6 in all_codes:
        df60 = _read_midfreq_intraday(c6, "60m") if c6 in codes_60 else None
        df30 = _read_midfreq_intraday(c6, "30m") if c6 in codes_30 else None
        agg = aggregate_intraday_features(df_60m=df60, df_30m=df30)
        if not agg.empty:
            out_p = os.path.join(INTRA_AGG_DIR, f"{c6}.parquet")
            # Merge with any existing BaoStock backfill instead of overwriting older dates
            if os.path.exists(out_p):
                try:
                    prev = pd.read_parquet(out_p).set_index("date_str")
                    for col in agg.columns:
                        if col in prev.columns:
                            prev_nz = prev[col]
                            # Prefer midfreq_t0 values on overlapping dates where present
                            mask_new = agg[col].abs() > 0 if not col.startswith("has_") else agg[col] > 0.5
                            combined = prev.reindex(prev.index.union(agg.index)).fillna(0.0)
                            combined.loc[agg.index[mask_new], col] = agg.loc[mask_new, col]
                            prev = combined
                    agg = prev[agg.columns].sort_index()
                except Exception:
                    pass
            agg.reset_index().to_parquet(out_p, index=False)
            fused += 1

    if verbose:
        print(
            f"[IntradayFusion] Fused midfreq_t0 cache: {fused} stocks "
            f"(60m={len(codes_60)}, 30m={len(codes_30)}) -> {INTRA_AGG_DIR}",
            flush=True,
        )
    return {"codes_fused": fused, "files_60m": len(codes_60), "files_30m": len(codes_30)}


def load_local_training_bundle(
    start_date: str = "2018-01-01",
    end_date: Optional[str] = None,
    exclude_codes: Optional[List[str]] = None,
    min_bars: int = 90,
) -> Dict[str, Any]:
    """Load cached CSI 800 + PIT ex-members + delisted panel, indices, industry map, PIT snapshots & intraday features."""
    excl = {strip_code(c) for c in (exclude_codes or [])}

    # Load PIT snapshots
    pit_snapshots: Dict[str, Set[str]] = {}
    if os.path.exists(PIT_SNAPSHOTS_FILE):
        with open(PIT_SNAPSHOTS_FILE, "r", encoding="utf-8") as f:
            raw_snaps = json.load(f)
        pit_snapshots = {d: set(v) for d, v in raw_snaps.items()}

    # Load delisted codes
    delisted_codes: Set[str] = set()
    if os.path.exists(DELISTED_META_FILE):
        with open(DELISTED_META_FILE, "r", encoding="utf-8") as f:
            del_list = json.load(f)
        delisted_codes = {strip_code(d["code"]) for d in del_list}

    # Load industry map
    industry_map: Dict[str, str] = {}
    if os.path.exists(INDUSTRY_MAP_FILE):
        with open(INDUSTRY_MAP_FILE, "r", encoding="utf-8") as f:
            industry_map = json.load(f)

    # Load index panel
    index_panel: Dict[str, pd.DataFrame] = {}
    for code6 in INDEX_CODES:
        df = _load_parquet(os.path.join(INDEX_DIR, f"{code6}.parquet"), start_date=start_date, end_date=end_date)
        if df is not None:
            index_panel[code6] = df

    # Load stock daily panel (excluding watchlist for strict Double-OOS)
    panel: Dict[str, pd.DataFrame] = {}
    if os.path.exists(DAILY_DIR):
        for fname in sorted(os.listdir(DAILY_DIR)):
            if not (fname.endswith(".parquet") or fname.endswith(".csv")):
                continue
            c6 = fname.split(".")[0]
            if len(c6) != 6 or not c6.isdigit() or c6 in excl:
                continue
            p = os.path.join(DAILY_DIR, fname)
            if fname.endswith(".csv") and os.path.exists(p.replace(".csv", ".parquet")):
                continue
            df = _load_parquet(p, start_date=start_date, end_date=end_date)
            if df is not None and len(df) >= min_bars:
                panel[c6] = df

    # Load intraday aggregated features
    intraday_map: Dict[str, pd.DataFrame] = {}
    if os.path.exists(INTRA_AGG_DIR):
        for fname in os.listdir(INTRA_AGG_DIR):
            if not fname.endswith(".parquet"):
                continue
            c6 = fname.split(".")[0]
            try:
                adf = pd.read_parquet(os.path.join(INTRA_AGG_DIR, fname))
                if "date_str" in adf.columns:
                    intraday_map[c6] = adf.set_index("date_str")
            except Exception:
                continue

    # Load names & meta
    names: Dict[str, str] = {}
    active_csi800: List[str] = []
    if os.path.exists(UNIVERSE_META_FILE):
        with open(UNIVERSE_META_FILE, "r", encoding="utf-8") as f:
            meta = json.load(f)
        names = meta.get("names", {})
        active_csi800 = meta.get("active_csi800_codes", [])

    return {
        "panel": panel,
        "index_panel": index_panel,
        "industry_map": industry_map,
        "intraday_map": intraday_map,
        "pit_snapshots": pit_snapshots,
        "delisted_codes": delisted_codes,
        "names": names,
        "active_csi800_codes": active_csi800,
    }


def load_watchlist_local_dfs(
    watchlist_codes: List[str],
    start_date: str = "2018-01-01",
    end_date: Optional[str] = None,
) -> Dict[str, pd.DataFrame]:
    out: Dict[str, pd.DataFrame] = {}
    for code in watchlist_codes:
        c6 = strip_code(code)
        df = _load_parquet(os.path.join(WATCHLIST_DIR, f"{c6}.parquet"), start_date=start_date, end_date=end_date)
        if df is None:
            v1_p = os.path.join(V1_WATCHLIST_CACHE_DIR, f"{c6}_daily.csv")
            if os.path.exists(v1_p):
                df = _load_parquet(v1_p, start_date=start_date, end_date=end_date)
                if df is not None:
                    if "turn" not in df.columns:
                        df["turn"] = 0.0
                    df = attach_limit_flags(df, c6)
        if df is not None and len(df) >= 40:
            out[c6] = df
    return out


def load_active_scan_panel(
    watchlist_codes: List[str],
    lookback_start: str = "2025-01-01",
) -> Tuple[Dict[str, pd.DataFrame], Dict[str, str], Dict[str, str], Dict[str, pd.DataFrame], Dict[str, pd.DataFrame]]:
    """
    Fast loader for live CSI 800 + 9 watchlist scanning (used by NPU scanner & Port 5005 dashboard).
    Returns (panel, names, industry_map, index_panel, intraday_map).
    """
    names: Dict[str, str] = {}
    active_codes: Set[str] = set()
    if os.path.exists(UNIVERSE_META_FILE):
        with open(UNIVERSE_META_FILE, "r", encoding="utf-8") as f:
            meta = json.load(f)
        names.update(meta.get("names", {}))
        active_codes.update(meta.get("active_csi800_codes", []))
    else:
        for item in fetch_current_csi800_constituents():
            active_codes.add(item["code"])
            names[item["code"]] = item["name"]

    watch_set = {strip_code(c) for c in watchlist_codes}
    scan_codes = sorted(active_codes | watch_set)

    industry_map: Dict[str, str] = {}
    if os.path.exists(INDUSTRY_MAP_FILE):
        with open(INDUSTRY_MAP_FILE, "r", encoding="utf-8") as f:
            industry_map = json.load(f)

    index_panel: Dict[str, pd.DataFrame] = {}
    for code6 in INDEX_CODES:
        df = _load_parquet(os.path.join(INDEX_DIR, f"{code6}.parquet"), start_date=lookback_start)
        if df is not None:
            index_panel[code6] = df

    panel: Dict[str, pd.DataFrame] = {}
    intraday_map: Dict[str, pd.DataFrame] = {}
    for c6 in scan_codes:
        p = os.path.join(WATCHLIST_DIR if c6 in watch_set else DAILY_DIR, f"{c6}.parquet")
        df = _load_parquet(p, start_date=lookback_start)
        if df is None and c6 in watch_set:
            df = _load_parquet(os.path.join(DAILY_DIR, f"{c6}.parquet"), start_date=lookback_start)
        if df is not None and len(df) >= 50:
            panel[c6] = df
        ip = os.path.join(INTRA_AGG_DIR, f"{c6}.parquet")
        if os.path.exists(ip):
            try:
                adf = pd.read_parquet(ip)
                if "date_str" in adf.columns:
                    intraday_map[c6] = adf.set_index("date_str")
            except Exception:
                pass

    return panel, names, industry_map, index_panel, intraday_map


def _upsert_parquet_row(path: str, row_dict: Dict[str, Any], is_index: bool, code: str) -> Tuple[bool, str]:
    """
    Atomically upsert a single daily bar into an existing Parquet file while preserving exact
    BaoStock/Sina schema (`datetime64[us]`, `volume: int64` in SHARES, `is_st: int64`, limit flags).
    Returns (changed, last_date_str).
    """
    df = _load_parquet(path)
    if df is None or df.empty:
        return False, ""

    q_dt = pd.Timestamp(row_dict["date"]).normalize().as_unit("us")
    df["date"] = pd.to_datetime(df["date"]).dt.normalize().astype("datetime64[us]")
    last_dt = df["date"].iloc[-1]
    if q_dt < last_dt:
        return False, last_dt.strftime("%Y-%m-%d")

    for col in ("open", "high", "low", "close", "turnover", "pct_change", "turn"):
        if col in df.columns:
            df[col] = pd.to_numeric(df[col], errors="coerce").astype("float64")
    if "volume" in df.columns:
        df["volume"] = pd.to_numeric(df["volume"], errors="coerce").fillna(0).round().astype("int64")

    new_row = {
        "date": q_dt,
        "open": float(row_dict["open"]),
        "high": float(row_dict["high"]),
        "low": float(row_dict["low"]),
        "close": float(row_dict["close"]),
        "volume": int(round(float(row_dict["volume"]))),
        "turnover": float(row_dict["turnover"]),
        "pct_change": float(row_dict["pct_change"]),
        "turn": float(row_dict.get("turn", 0.0)),
    }
    if not is_index:
        new_row["is_st"] = int(row_dict.get("is_st", 0))

    changed = False
    if q_dt > last_dt:
        add_df = pd.DataFrame([new_row])
        add_df["date"] = add_df["date"].astype("datetime64[us]")
        df = pd.concat([df, add_df], ignore_index=True)
        changed = True
    else:
        idx = df.index[-1]
        # Avoid overwriting an already-settled bar due to Tencent's ¥10k turnover rounding
        prev_close_val = float(df.loc[idx, "close"])
        prev_amt_val = float(df.loc[idx, "turnover"]) if "turnover" in df.columns else 0.0
        rel_amt_diff = abs(prev_amt_val - new_row["turnover"]) / max(prev_amt_val, 1.0)
        if abs(prev_close_val - new_row["close"]) > 0.005 or prev_amt_val <= 0 or rel_amt_diff > 0.01:
            for k, v in new_row.items():
                if k in df.columns:
                    df.loc[idx, k] = v
            changed = True

    if changed:
        df = df.drop_duplicates(subset=["date"]).sort_values("date").reset_index(drop=True)
        if "volume" in df.columns:
            df["volume"] = pd.to_numeric(df["volume"], errors="coerce").fillna(0).round().astype("int64")
        if not is_index:
            if "is_st" not in df.columns:
                df["is_st"] = 0
            df["is_st"] = pd.to_numeric(df["is_st"], errors="coerce").fillna(0).astype("int64")
            df = attach_limit_flags(df, code)
        df["date"] = pd.to_datetime(df["date"]).astype("datetime64[us]")
        tmp_p = path + ".tmp"
        df.to_parquet(tmp_p, index=False)
        os.replace(tmp_p, path)

    return changed, df["date"].iloc[-1].strftime("%Y-%m-%d")


def _refresh_indices_baostock_incremental(lookback_days: int = 120) -> Tuple[int, str, str]:
    """Incrementally update all 6 broad market indices from BaoStock while keeping 2018+ history."""
    updated = 0
    csi800_dt = ""
    err = ""
    end_dt_str = datetime.now().strftime("%Y-%m-%d")
    start_dt_str = (datetime.now() - timedelta(days=lookback_days)).strftime("%Y-%m-%d")
    try:
        import baostock as bs
        lg = bs.login()
        if lg.error_code != "0":
            return 0, "", f"BaoStock login failed: {lg.error_msg}"
        try:
            idx_fields = ["date", "open", "high", "low", "close", "volume", "amount", "pctChg"]
            idx_fields_str = ",".join(idx_fields)
            for code6, bs_code in INDEX_CODES.items():
                out_p = os.path.join(INDEX_DIR, f"{code6}.parquet")
                rs = bs.query_history_k_data_plus(
                    bs_code, idx_fields_str, start_date=start_dt_str, end_date=end_dt_str, frequency="d", adjustflag="3"
                )
                new_df = _clean_bs_daily_df(_rs_to_rows(rs), idx_fields, code6, is_index=True)
                if new_df is None or new_df.empty:
                    continue
                old_df = _load_parquet(out_p)
                if old_df is not None and not old_df.empty:
                    merged = pd.concat([old_df, new_df], ignore_index=True)
                    merged = merged.drop_duplicates(subset=["date"], keep="last").sort_values("date").reset_index(drop=True)
                else:
                    merged = new_df
                if "turn" not in merged.columns:
                    merged["turn"] = 0.0
                merged["turn"] = pd.to_numeric(merged["turn"], errors="coerce").fillna(0.0).astype("float64")
                if "volume" in merged.columns:
                    merged["volume"] = pd.to_numeric(merged["volume"], errors="coerce").fillna(0).round().astype("int64")
                merged["date"] = pd.to_datetime(merged["date"]).astype("datetime64[us]")
                tmp_p = out_p + ".tmp"
                merged.to_parquet(tmp_p, index=False)
                os.replace(tmp_p, out_p)
                updated += 1
                if code6 == "000906":
                    csi800_dt = merged["date"].iloc[-1].strftime("%Y-%m-%d")
        finally:
            try:
                bs.logout()
            except Exception:
                pass
    except Exception as e:
        err = str(e)
    return updated, csi800_dt, err


def refresh_daily_cache_post_close(
    watchlist_codes: Optional[List[str]] = None,
    prefer_baostock_indices: bool = False,
    repair_gaps_and_exdiv: bool = True,
    verbose: bool = True,
) -> Dict[str, Any]:
    """
    Lightweight post-close updater for local daily Parquet cache:
      - 6 broad market indices (including 000906 CSI 800 for MA60 regime switch)
      - Active CSI 800 + watchlist stock daily Parquets (~809 stocks)
    Uses fast Tencent official post-close quotes (~2-3s total, converts volume hands -> shares to match
    BaoStock/Sina schema), optionally runs BaoStock incremental settlement for the 6 indices, and
    only falls back to single-threaded Sina full qfq re-fetch for stocks with multi-day gaps or ex-dividend shifts.
    """
    t0 = time.time()
    today_str = datetime.now().strftime("%Y-%m-%d")
    indices_updated = 0
    indices_source = "none"
    csi800_latest_date = ""
    bs_err = ""

    # 1. Indices (optional BaoStock official settlement first, Tencent fallback for fresh 15:05+ close)
    if prefer_baostock_indices:
        bs_n, bs_dt, bs_err = _refresh_indices_baostock_incremental(lookback_days=120)
        if bs_n > 0:
            indices_updated += bs_n
            indices_source = "baostock"
            csi800_latest_date = bs_dt

    idx_quotes = fetch_batch_index_quotes(list(INDEX_CODES.values()))
    tx_idx_updated = 0
    for code6 in INDEX_CODES:
        out_p = os.path.join(INDEX_DIR, f"{code6}.parquet")
        q = idx_quotes.get(code6)
        if q is None or not os.path.exists(out_p):
            continue
        # When BaoStock already updated this index to today (or newer), keep BaoStock's settled bar
        if prefer_baostock_indices and code6 == "000906" and csi800_latest_date >= q["date"]:
            continue
        cur_df = _load_parquet(out_p)
        cur_last = cur_df["date"].iloc[-1].strftime("%Y-%m-%d") if (cur_df is not None and not cur_df.empty) else ""
        if q["date"] < cur_last:
            continue
        # On 15:08+ Tencent pass, skip overwriting an identical-date BaoStock settled bar unless missing
        if prefer_baostock_indices and q["date"] == cur_last:
            if code6 == "000906":
                csi800_latest_date = cur_last
            continue
        chg, last_dt = _upsert_parquet_row(out_p, q, is_index=True, code=code6)
        if chg:
            tx_idx_updated += 1
        if code6 == "000906":
            csi800_latest_date = last_dt

    if tx_idx_updated > 0:
        indices_updated += tx_idx_updated
        indices_source = "baostock+tencent" if indices_source == "baostock" else "tencent"
    if not csi800_latest_date:
        c8_df = _load_parquet(os.path.join(INDEX_DIR, "000906.parquet"))
        if c8_df is not None and not c8_df.empty:
            csi800_latest_date = c8_df["date"].iloc[-1].strftime("%Y-%m-%d")

    # 2. Active CSI 800 + Watchlist stock daily Parquets
    active_codes: Set[str] = set()
    if os.path.exists(UNIVERSE_META_FILE):
        try:
            with open(UNIVERSE_META_FILE, "r", encoding="utf-8") as f:
                active_codes.update(json.load(f).get("active_csi800_codes", []))
        except Exception:
            pass
    if not active_codes:
        for item in fetch_current_csi800_constituents():
            active_codes.add(strip_code(item["code"]))

    watch_set = {strip_code(c) for c in (watchlist_codes or [])}
    target_codes = sorted(active_codes | watch_set)
    stock_quotes = fetch_batch_live_quotes(target_codes)

    stocks_updated = 0
    stocks_latest_date = ""
    repair_codes: List[str] = []
    for c6 in target_codes:
        out_p = os.path.join(WATCHLIST_DIR if c6 in watch_set else DAILY_DIR, f"{c6}.parquet")
        if not os.path.exists(out_p) and c6 in watch_set:
            out_p = os.path.join(DAILY_DIR, f"{c6}.parquet")
        q = stock_quotes.get(c6)
        if q is None or not os.path.exists(out_p) or q.get("volume", 0.0) <= 0:
            continue
        if q["date"] > stocks_latest_date:
            stocks_latest_date = q["date"]

        cur_df = _load_parquet(out_p)
        if cur_df is None or cur_df.empty:
            continue
        cur_last_dt = cur_df["date"].iloc[-1]
        cur_last_str = cur_last_dt.strftime("%Y-%m-%d")
        q_dt = pd.Timestamp(q["date"])
        cal_gap = (q_dt - cur_last_dt).days

        # Detect ex-dividend shift (>0.8% gap between cached prev close and quote prev_close) or >1-trading-day gap
        if repair_gaps_and_exdiv and q["date"] > cur_last_str:
            prev_c_pq = float(cur_df["close"].iloc[-1])
            prev_c_tx = float(q.get("prev_close", 0.0))
            ex_div = (prev_c_tx > 0 and abs(prev_c_pq / prev_c_tx - 1.0) > 0.008)
            multi_day_gap = (cal_gap > 3) or (cal_gap > 1 and cur_last_dt.weekday() < 4)
            if ex_div or multi_day_gap:
                repair_codes.append(c6)
                continue

        # fetch_batch_live_quotes now returns volume in SHARES (matches BaoStock/Sina parquet schema)
        chg, _ = _upsert_parquet_row(out_p, q, is_index=False, code=c6)
        if chg:
            stocks_updated += 1

    # Single-threaded Sina qfq repair for rare ex-dividend or multi-day-gap stocks (avoids V8 thread crash)
    sina_repaired = 0
    for c6 in repair_codes[:60]:
        out_p = os.path.join(WATCHLIST_DIR if c6 in watch_set else DAILY_DIR, f"{c6}.parquet")
        if not os.path.exists(out_p) and c6 in watch_set:
            out_p = os.path.join(DAILY_DIR, f"{c6}.parquet")
        s_df = _fetch_stock_daily_sina(c6, "2018-01-01", today_str)
        if s_df is not None and not s_df.empty:
            s_df["volume"] = pd.to_numeric(s_df["volume"], errors="coerce").fillna(0).round().astype("int64")
            s_df["is_st"] = pd.to_numeric(s_df["is_st"], errors="coerce").fillna(0).astype("int64")
            s_df["date"] = pd.to_datetime(s_df["date"]).astype("datetime64[us]")
            tmp_p = out_p + ".tmp"
            s_df.to_parquet(tmp_p, index=False)
            os.replace(tmp_p, out_p)
            sina_repaired += 1
            stocks_updated += 1

    elapsed = round(time.time() - t0, 2)
    summary = {
        "run_at": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "expected_date": today_str,
        "csi800_latest_date": csi800_latest_date,
        "stocks_latest_date": stocks_latest_date,
        "indices_source": indices_source,
        "indices_updated": indices_updated,
        "stocks_targeted": len(target_codes),
        "stocks_quotes_ok": len(stock_quotes),
        "stocks_updated": stocks_updated,
        "sina_repaired": sina_repaired,
        "repair_queued": len(repair_codes),
        "is_up_to_date": bool(csi800_latest_date >= today_str),
        "baostock_error": bs_err,
        "elapsed_sec": elapsed,
    }
    if verbose:
        print(
            f"[PostCloseSync] 000906={csi800_latest_date} ({indices_source}, idx+{indices_updated}) | "
            f"stocks+{stocks_updated}/{len(stock_quotes)} (sina_repair={sina_repaired}) | {elapsed}s",
            flush=True,
        )
    return summary
