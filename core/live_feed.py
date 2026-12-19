"""
Fast Batch Live Quote Feed & Intraday-to-Daily Alignment for highflyer_v2 (CSI 800 + Watchlist).
- Fetches real-time quotes for 800+ stocks in ~1-2s via chunked Tencent Finance batch API.
- Self-calibrates STAR-board (`688`) shares vs hands volume units against turnover.
- Proportionally scales partial-day intraday volume/turnover to full 240-min daily equivalents.
- Extracts real-time turnover rate (`turn`, field 38 in Tencent quote) when available!
"""

from datetime import datetime
from typing import Dict, List, Optional, Tuple
import urllib.request

import pandas as pd


def get_market_prefix(code: str) -> str:
    clean = "".join(filter(str.isdigit, str(code))).zfill(6)
    if clean.startswith(("6", "5", "9")):
        return "sh"
    if clean.startswith(("0", "3", "1", "2")):
        return "sz"
    if clean.startswith(("8", "4", "92")):
        return "bj"
    return "sh"


def get_daily_limit_pct(code: str) -> float:
    clean = "".join(filter(str.isdigit, str(code))).zfill(6)
    if clean.startswith(("300", "301", "688", "689")):
        return 19.5
    if clean.startswith(("8", "4", "92")):
        return 29.5
    return 9.8


def attach_limit_flags(df: pd.DataFrame, code: str) -> pd.DataFrame:
    out = df.copy()
    if "pct_change" not in out.columns or out["pct_change"].isna().all():
        out["pct_change"] = out["close"].pct_change().fillna(0.0) * 100.0
    lim = get_daily_limit_pct(code)
    out["is_limit_up"] = out["pct_change"] >= lim
    out["is_limit_down"] = out["pct_change"] <= -lim
    return out


def _elapsed_trading_minutes(now: Optional[datetime] = None) -> int:
    now = now or datetime.now()
    hm = now.hour * 60 + now.minute
    if hm <= 9 * 60 + 30:
        return 1
    if hm < 11 * 60 + 30:
        return max(1, hm - (9 * 60 + 30))
    if hm < 13 * 60:
        return 120
    if hm < 15 * 60:
        return max(121, 120 + (hm - 13 * 60))
    return 240


def fetch_batch_live_quotes(codes: List[str], chunk_size: int = 80, timeout: float = 5.0) -> Dict[str, Dict]:
    """Fetch real-time quotes for hundreds or thousands of A-share stocks via Tencent Finance."""
    quotes: Dict[str, Dict] = {}
    clean_codes = sorted({"".join(filter(str.isdigit, str(c))).zfill(6) for c in codes if str(c).strip()})

    for i in range(0, len(clean_codes), chunk_size):
        chunk = clean_codes[i : i + chunk_size]
        query_syms = [f"{get_market_prefix(c)}{c}" for c in chunk]
        url = "http://qt.gtimg.cn/q=" + ",".join(query_syms)
        try:
            req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
            with urllib.request.urlopen(req, timeout=timeout) as resp:
                raw = resp.read().decode("gbk", errors="ignore")
            for line in raw.strip().split("\n"):
                parts = line.split("~")
                if len(parts) < 39:
                    continue
                code = str(parts[2]).strip().zfill(6)
                name = str(parts[1]).strip()
                try:
                    price = float(parts[3])
                    prev_close = float(parts[4])
                    open_p = float(parts[5])
                    raw_vol = float(parts[6])
                    high_p = float(parts[33])
                    low_p = float(parts[34])
                    raw_amt_wan = float(parts[37])
                    raw_time = str(parts[30]).strip()
                    turn_val = float(parts[38]) if parts[38].strip() else 0.0
                except Exception:
                    continue

                if price <= 0 or open_p <= 0:
                    continue

                turnover_yuan = max(0.0, raw_amt_wan * 10_000.0)
                # Normalize volume to SHARES (match BaoStock/Sina daily_parquet schema; avoids 100x drop vs history!)
                vol_shares = raw_vol * 100.0
                if turnover_yuan > 0 and price > 0 and raw_vol > 0:
                    err_shares = abs(raw_vol * price - turnover_yuan)
                    err_hands = abs(raw_vol * 100.0 * price - turnover_yuan)
                    if err_shares < err_hands:
                        vol_shares = raw_vol

                q_date = (
                    f"{raw_time[0:4]}-{raw_time[4:6]}-{raw_time[6:8]}"
                    if len(raw_time) >= 8 and raw_time[:8].isdigit()
                    else datetime.now().strftime("%Y-%m-%d")
                )
                q_time = (
                    f"{raw_time[8:10]}:{raw_time[10:12]}:{raw_time[12:14]}"
                    if len(raw_time) >= 14 and raw_time[:14].isdigit()
                    else datetime.now().strftime("%H:%M:%S")
                )
                pct_chg = ((price - prev_close) / prev_close * 100.0) if prev_close > 0 else 0.0

                quotes[code] = {
                    "code": code,
                    "name": name,
                    "date": q_date,
                    "time": q_time,
                    "open": open_p,
                    "high": max(high_p, price, open_p),
                    "low": min(low_p, price, open_p) if low_p > 0 else min(price, open_p),
                    "close": price,
                    "prev_close": prev_close,
                    "volume": vol_shares,  # shares (matches BaoStock/Sina parquet)
                    "turnover": turnover_yuan,
                    "turn": turn_val,
                    "pct_change": round(pct_chg, 2),
                }
        except Exception:
            continue
    return quotes


def fetch_batch_index_quotes(index_syms: List[str], timeout: float = 5.0) -> Dict[str, Dict]:
    """
    Fetch official/live quotes for broad market indices via Tencent Finance (e.g. ['sh000906', 'sh000300']).
    Returns volume in SHARES (hands × 100) and turnover in RMB yuan to match BaoStock index parquet schema.
    """
    quotes: Dict[str, Dict] = {}
    syms = [str(s).strip().lower() for s in index_syms if str(s).strip()]
    if not syms:
        return quotes
    url = "http://qt.gtimg.cn/q=" + ",".join(syms)
    try:
        req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            raw = resp.read().decode("gbk", errors="ignore")
        for line in raw.strip().split("\n"):
            parts = line.split("~")
            if len(parts) < 38:
                continue
            code = str(parts[2]).strip().zfill(6)
            name = str(parts[1]).strip()
            try:
                price = float(parts[3])
                prev_close = float(parts[4])
                open_p = float(parts[5])
                vol_hands = float(parts[6])
                raw_time = str(parts[30]).strip()
                pct_chg = float(parts[32]) if parts[32].strip() else (
                    ((price - prev_close) / prev_close * 100.0) if prev_close > 0 else 0.0
                )
                high_p = float(parts[33])
                low_p = float(parts[34])
                amt_wan = float(parts[37])
            except Exception:
                continue
            if price <= 0 or open_p <= 0:
                continue
            q_date = (
                f"{raw_time[0:4]}-{raw_time[4:6]}-{raw_time[6:8]}"
                if len(raw_time) >= 8 and raw_time[:8].isdigit()
                else datetime.now().strftime("%Y-%m-%d")
            )
            q_time = (
                f"{raw_time[8:10]}:{raw_time[10:12]}:{raw_time[12:14]}"
                if len(raw_time) >= 14 and raw_time[:14].isdigit()
                else datetime.now().strftime("%H:%M:%S")
            )
            quotes[code] = {
                "code": code,
                "name": name,
                "date": q_date,
                "time": q_time,
                "open": open_p,
                "high": max(high_p, price, open_p),
                "low": min(low_p, price, open_p) if low_p > 0 else min(price, open_p),
                "close": price,
                "prev_close": prev_close,
                "volume": vol_hands * 100.0,  # shares to match BaoStock index parquet
                "turnover": max(0.0, amt_wan * 10_000.0),
                "turn": 0.0,
                "pct_change": round(pct_chg, 2),
            }
    except Exception:
        pass
    return quotes


def merge_live_quote_into_df(
    df: pd.DataFrame,
    code: str,
    quote: Optional[Dict],
    scale_intraday_volume: bool = True,
) -> pd.DataFrame:
    if quote is None or quote.get("close", 0) <= 0:
        return df

    work = df.copy()
    for col in ("open", "high", "low", "close", "volume", "turnover", "turn", "pct_change"):
        if col in work.columns:
            work[col] = pd.to_numeric(work[col], errors="coerce").astype("float64")

    elapsed_min = _elapsed_trading_minutes(datetime.now())
    vol_scale = (240.0 / elapsed_min) if (scale_intraday_volume and elapsed_min < 240) else 1.0

    q_dt = pd.to_datetime(quote["date"])
    last_dt = pd.to_datetime(work["date"].iloc[-1])
    q_vol = quote["volume"] * vol_scale
    q_amt = quote["turnover"] * vol_scale
    q_turn = quote.get("turn", 0.0) * vol_scale

    if q_dt > last_dt:
        new_row = pd.DataFrame([{
            "date": q_dt,
            "open": quote["open"],
            "high": quote["high"],
            "low": quote["low"],
            "close": quote["close"],
            "volume": q_vol,
            "turnover": q_amt,
            "turn": q_turn,
            "pct_change": quote["pct_change"],
        }])
        work = pd.concat([work, new_row], ignore_index=True)
    elif q_dt == last_dt:
        idx = work.index[-1]
        work.loc[idx, "open"] = quote["open"]
        work.loc[idx, "high"] = max(float(work.loc[idx, "high"]), quote["high"])
        work.loc[idx, "low"] = min(float(work.loc[idx, "low"]), quote["low"])
        work.loc[idx, "close"] = quote["close"]
        if quote["volume"] > 0:
            work.loc[idx, "volume"] = q_vol
        if quote["turnover"] > 0:
            work.loc[idx, "turnover"] = q_amt
        if "turn" in work.columns and quote.get("turn", 0.0) > 0:
            work.loc[idx, "turn"] = q_turn
        work.loc[idx, "pct_change"] = quote["pct_change"]

    return attach_limit_flags(work, code)
