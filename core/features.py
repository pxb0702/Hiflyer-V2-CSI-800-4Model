"""
Multi-Scale Pure-Data Feature Engineering & PIT Cross-Sectional Dataset (highflyer_v2).
42 strictly causal, unit-invariant channels:
  - 20 Pure Daily OHLCV channels (same foundation as V1)
  -  2 Turnover Rate & Liquidity channels (real BaoStock turnover rate `turn` when available)
  -  6 Broad Market Regime channels (CSI300 ret/rv, total SH+SZ market turnover ratio, CSI500-CSI300 size spread)
  -  4 Sector Relative Strength channels (leave-one-out PIT peer group vs market & stock vs sector)
  -  8 Intraday Distribution channels fused from midfreq_t0 30m/60m bars (4x 60m + 4x 30m)
  -  2 Binary Intraday Availability Mask channels (has_intra60, has_intra30)

Zero future leakage:
  - All rolling z-scores use strictly [t - (W-1), t].
  - Sector peer returns on date t use strictly close-up-to-t across stocks active on date t.
  - Intraday distribution features for date t use strictly bars from date t (09:30~15:00).
  - Point-in-time (PIT) CSI 800 membership mask prevents future index inclusion lookahead!
"""

from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple
import numpy as np
import pandas as pd
import torch

PURE_OHLCV_NAMES: List[str] = [
    "ret_1d", "ret_intraday", "gap_open", "hl_range",
    "upper_shadow", "lower_shadow", "clv", "typ_dev",
    "ret_3d", "ret_5d", "ret_10d", "ret_20d",
    "vol_chg_1d", "vol_ratio_5d", "vol_ratio_20d", "amt_ratio_20d",
    "d_vwap_ret", "rv_5d", "rv_20d", "pv_corr_10d",
]

TURNOVER_NAMES: List[str] = [
    "turn_chg_1d",
    "turn_ratio_20d",
]

MARKET_REGIME_NAMES: List[str] = [
    "mkt_ret_1d",
    "mkt_ret_5d",
    "mkt_ret_20d",
    "mkt_rv_20d",
    "mkt_amt_ratio_20d",
    "mkt_size_spread_5d",
]

SECTOR_REL_NAMES: List[str] = [
    "stock_vs_mkt_ret_1d",
    "stock_vs_mkt_ret_5d",
    "sec_rel_ret_5d",
    "sec_rel_ret_20d",
]

INTRADAY_NAMES: List[str] = [
    "intra60_am_pm_diff",
    "intra60_tail_vol_share",
    "intra60_vwap_dev",
    "intra60_rv",
    "intra30_open_vol_share",
    "intra30_close_vol_share",
    "intra30_skew",
    "intra30_pv_corr",
    "has_intra60",
    "has_intra30",
]

FEATURE_NAMES_V2: List[str] = (
    PURE_OHLCV_NAMES
    + TURNOVER_NAMES
    + MARKET_REGIME_NAMES
    + SECTOR_REL_NAMES
    + INTRADAY_NAMES
)
NUM_FEATURES = len(FEATURE_NAMES_V2)  # 42


def _causal_zscore_df(df: pd.DataFrame, window: int = 60, clip_z: float = 5.0) -> pd.DataFrame:
    min_p = min(20, max(10, window // 3))
    roll_mean = df.rolling(window, min_periods=min_p).mean()
    roll_std = df.rolling(window, min_periods=min_p).std().fillna(1.0)
    out = (df - roll_mean) / (roll_std + 1e-6)
    return out.replace([np.inf, -np.inf], 0.0).fillna(0.0).clip(-clip_z, clip_z)


def compute_market_regime_table(
    index_panel: Dict[str, pd.DataFrame],
    z_norm_window: int = 60,
    clip_z: float = 5.0,
) -> pd.DataFrame:
    """
    Build daily causal broad-market regime features indexed by 'YYYY-MM-DD'.
    Uses:
      - 000300 (CSI 300) for market return & realized vol
      - 000905 (CSI 500) - 000300 for large-vs-mid/small size spread
      - 000001 (SH) + 399001 (SZ) turnover for total A-share market turnover ratio
    """
    eps = 1e-8
    csi300 = index_panel.get("000300")
    csi500 = index_panel.get("000905")
    sh = index_panel.get("000001")
    sz = index_panel.get("399001")

    if csi300 is None or csi300.empty:
        return pd.DataFrame(columns=MARKET_REGIME_NAMES + ["_raw_mkt_ret_1d", "_raw_mkt_ret_5d", "_raw_mkt_ret_20d"])

    base = csi300[["date", "close", "turnover"]].copy()
    base["date_str"] = pd.to_datetime(base["date"]).dt.strftime("%Y-%m-%d")
    base = base.drop_duplicates("date_str").sort_values("date_str").set_index("date_str")
    c3 = base["close"].astype(float).clip(lower=eps)

    raw_ret_1d = np.log(c3 / c3.shift(1).clip(lower=eps)).fillna(0.0)
    raw_ret_5d = np.log(c3 / c3.shift(5).clip(lower=eps)).fillna(0.0)
    raw_ret_20d = np.log(c3 / c3.shift(20).clip(lower=eps)).fillna(0.0)
    mkt_rv_20d = raw_ret_1d.rolling(20, min_periods=10).std().fillna(0.0)

    # Size spread: CSI 500 5d return - CSI 300 5d return
    if csi500 is not None and not csi500.empty:
        s5 = csi500[["date", "close"]].copy()
        s5["date_str"] = pd.to_datetime(s5["date"]).dt.strftime("%Y-%m-%d")
        s5 = s5.drop_duplicates("date_str").set_index("date_str")["close"].astype(float).clip(lower=eps)
        s5 = s5.reindex(base.index).ffill()
        r5_500 = np.log(s5 / s5.shift(5).clip(lower=eps)).fillna(0.0)
        size_spread_5d = r5_500 - raw_ret_5d
    else:
        size_spread_5d = pd.Series(0.0, index=base.index)

    # Total A-share market turnover ratio (SH + SZ amount relative to 20d MA)
    total_amt = base["turnover"].astype(float).clip(lower=0.0).copy()
    if sh is not None and sz is not None and not sh.empty and not sz.empty:
        sh_s = sh.copy()
        sh_s["date_str"] = pd.to_datetime(sh_s["date"]).dt.strftime("%Y-%m-%d")
        sh_s = sh_s.drop_duplicates("date_str").set_index("date_str")["turnover"].astype(float).reindex(base.index).fillna(0.0)
        sz_s = sz.copy()
        sz_s["date_str"] = pd.to_datetime(sz_s["date"]).dt.strftime("%Y-%m-%d")
        sz_s = sz_s.drop_duplicates("date_str").set_index("date_str")["turnover"].astype(float).reindex(base.index).fillna(0.0)
        comb = sh_s + sz_s
        total_amt = np.where(comb > 1e6, comb, total_amt)
        total_amt = pd.Series(total_amt, index=base.index)

    amt_safe = total_amt + 1.0
    amt_ma20 = amt_safe.rolling(20, min_periods=10).mean()
    mkt_amt_ratio = np.log(amt_safe / (amt_ma20 + 1.0)).fillna(0.0)

    raw_df = pd.DataFrame({
        "mkt_ret_1d": raw_ret_1d,
        "mkt_ret_5d": raw_ret_5d,
        "mkt_ret_20d": raw_ret_20d,
        "mkt_rv_20d": mkt_rv_20d,
        "mkt_amt_ratio_20d": mkt_amt_ratio,
        "mkt_size_spread_5d": size_spread_5d,
    }, index=base.index)

    norm_df = _causal_zscore_df(raw_df, window=z_norm_window, clip_z=clip_z)
    norm_df["_raw_mkt_ret_1d"] = raw_ret_1d
    norm_df["_raw_mkt_ret_5d"] = raw_ret_5d
    norm_df["_raw_mkt_ret_20d"] = raw_ret_20d
    norm_df["_raw_mkt_amt_yi"] = total_amt / 1e8
    norm_df["_raw_mkt_size_spread_5d"] = size_spread_5d
    return norm_df


def aggregate_intraday_features(
    df_60m: Optional[pd.DataFrame] = None,
    df_30m: Optional[pd.DataFrame] = None,
) -> pd.DataFrame:
    """
    Aggregate intraday 60m and 30m OHLCV bars into daily intraday distribution features
    indexed by 'YYYY-MM-DD'. Strictly uses bars within each trading day (zero lookahead).
    """
    out_60 = None
    out_30 = None

    if df_60m is not None and not df_60m.empty:
        g = df_60m.copy()
        if "trade_date" not in g.columns:
            g["trade_date"] = pd.to_datetime(g["datetime"]).dt.strftime("%Y-%m-%d")
        for col in ("open", "high", "low", "close", "volume", "turnover"):
            g[col] = pd.to_numeric(g[col], errors="coerce").fillna(0.0)
        g = g[g["close"] > 0].sort_values("datetime")
        if "bar_time" not in g.columns:
            g["bar_time"] = pd.to_datetime(g["datetime"]).dt.strftime("%H:%M")

        rows = []
        for dt_str, grp in g.groupby("trade_date", sort=True):
            if len(grp) < 2:
                continue
            o = grp["open"].to_numpy(dtype=np.float64)
            c = grp["close"].to_numpy(dtype=np.float64)
            v = np.maximum(grp["volume"].to_numpy(dtype=np.float64), 0.0)
            amt = np.maximum(grp["turnover"].to_numpy(dtype=np.float64), 0.0)
            bt = grp["bar_time"].to_numpy()
            if amt.sum() <= 0:
                amt = v * c
            v_sum = v.sum() + 1e-8
            vwap = amt.sum() / v_sum if v.sum() > 0 else c[-1]
            vwap_dev = float((c[-1] - vwap) / (vwap + 1e-8))

            # Morning vs afternoon return split
            am_mask = np.array([str(t) <= "11:35" for t in bt])
            pm_mask = ~am_mask
            am_ret = float(np.log(c[am_mask][-1] / max(o[am_mask][0], 1e-8))) if am_mask.any() else 0.0
            pm_ret = float(np.log(c[pm_mask][-1] / max(o[pm_mask][0], 1e-8))) if pm_mask.any() else 0.0
            am_pm_diff = am_ret - pm_ret

            tail_vol_share = float(v[-1] / v_sum)
            bar_rets = np.log(np.maximum(c, 1e-8) / np.maximum(o, 1e-8))
            rv_60 = float(np.sqrt(np.sum(bar_rets ** 2)))
            rows.append((dt_str, am_pm_diff, tail_vol_share, vwap_dev, rv_60, 1.0))

        if rows:
            out_60 = pd.DataFrame(
                rows,
                columns=["date_str", "intra60_am_pm_diff", "intra60_tail_vol_share", "intra60_vwap_dev", "intra60_rv", "has_intra60"],
            ).set_index("date_str")

    if df_30m is not None and not df_30m.empty:
        g = df_30m.copy()
        if "trade_date" not in g.columns:
            g["trade_date"] = pd.to_datetime(g["datetime"]).dt.strftime("%Y-%m-%d")
        for col in ("open", "high", "low", "close", "volume", "turnover"):
            g[col] = pd.to_numeric(g[col], errors="coerce").fillna(0.0)
        g = g[g["close"] > 0].sort_values("datetime")

        rows = []
        for dt_str, grp in g.groupby("trade_date", sort=True):
            if len(grp) < 4:
                continue
            o = grp["open"].to_numpy(dtype=np.float64)
            c = grp["close"].to_numpy(dtype=np.float64)
            v = np.maximum(grp["volume"].to_numpy(dtype=np.float64), 0.0)
            v_sum = v.sum() + 1e-8
            v_share = v / v_sum
            open_share = float(v_share[0])
            close_share = float(v_share[-1])

            bar_rets = np.log(np.maximum(c, 1e-8) / np.maximum(o, 1e-8))
            r_std = float(np.std(bar_rets))
            if r_std > 1e-8:
                skew = float(np.mean(((bar_rets - np.mean(bar_rets)) / r_std) ** 3))
            else:
                skew = 0.0

            if r_std > 1e-8 and np.std(v_share) > 1e-8:
                pv_corr = float(np.corrcoef(bar_rets, v_share)[0, 1])
                if not np.isfinite(pv_corr):
                    pv_corr = 0.0
            else:
                pv_corr = 0.0

            rows.append((dt_str, open_share, close_share, float(np.clip(skew, -5.0, 5.0)), pv_corr, 1.0))

        if rows:
            out_30 = pd.DataFrame(
                rows,
                columns=["date_str", "intra30_open_vol_share", "intra30_close_vol_share", "intra30_skew", "intra30_pv_corr", "has_intra30"],
            ).set_index("date_str")

    if out_60 is None and out_30 is None:
        return pd.DataFrame(columns=INTRADAY_NAMES)
    if out_60 is None:
        res = out_30.copy()
        for col in ("intra60_am_pm_diff", "intra60_tail_vol_share", "intra60_vwap_dev", "intra60_rv", "has_intra60"):
            res[col] = 0.0
    elif out_30 is None:
        res = out_60.copy()
        for col in ("intra30_open_vol_share", "intra30_close_vol_share", "intra30_skew", "intra30_pv_corr", "has_intra30"):
            res[col] = 0.0
    else:
        res = out_60.join(out_30, how="outer").fillna(0.0)
    return res[INTRADAY_NAMES]


def compute_stock_features_v2(
    df: pd.DataFrame,
    market_regime_df: Optional[pd.DataFrame] = None,
    sector_rel_df: Optional[pd.DataFrame] = None,
    intraday_df: Optional[pd.DataFrame] = None,
    z_norm_window: int = 60,
    clip_z: float = 5.0,
    use_intraday: bool = True,
) -> Tuple[np.ndarray, int]:
    """
    Transform raw daily OHLCV (+ optional turn, market regime, sector relative strength,
    intraday 30m/60m distribution) into strictly causal [T, 42] float32 feature array.
    """
    eps = 1e-8
    date_strs = pd.to_datetime(df["date"]).dt.strftime("%Y-%m-%d").to_numpy()
    o = df["open"].astype(float).clip(lower=eps).to_numpy()
    h = df["high"].astype(float).clip(lower=eps).to_numpy()
    l = df["low"].astype(float).clip(lower=eps).to_numpy()
    c = df["close"].astype(float).clip(lower=eps).to_numpy()
    v = df["volume"].astype(float).clip(lower=0.0).to_numpy()
    amt = df["turnover"].astype(float).clip(lower=0.0).to_numpy() if "turnover" in df.columns else (v * c)

    h = np.maximum(h, np.maximum(o, c))
    l = np.minimum(l, np.minimum(o, c))

    idx = pd.Index(date_strs, name="date_str")
    o_s = pd.Series(o, index=idx)
    h_s = pd.Series(h, index=idx)
    l_s = pd.Series(l, index=idx)
    c_s = pd.Series(c, index=idx)
    v_s = pd.Series(v, index=idx)
    amt_s = pd.Series(amt, index=idx)

    # 1. Pure OHLCV (20 channels)
    ret_1d = np.log(c_s / c_s.shift(1).clip(lower=eps))
    ret_intraday = np.log(c_s / o_s)
    gap_open = np.log(o_s / c_s.shift(1).clip(lower=eps))
    hl_range = np.log(h_s / l_s.clip(lower=eps))
    upper_shadow = (h_s - np.maximum(o_s, c_s)) / (c_s + eps)
    lower_shadow = (np.minimum(o_s, c_s) - l_s) / (c_s + eps)
    clv = (2.0 * c_s - h_s - l_s) / (h_s - l_s + 1e-6)
    typ_dev = np.log(c_s / ((h_s + l_s + c_s) / 3.0 + eps))
    ret_3d = np.log(c_s / c_s.shift(3).clip(lower=eps))
    ret_5d = np.log(c_s / c_s.shift(5).clip(lower=eps))
    ret_10d = np.log(c_s / c_s.shift(10).clip(lower=eps))
    ret_20d = np.log(c_s / c_s.shift(20).clip(lower=eps))

    v_safe = v_s + 1.0
    amt_safe = amt_s + 1.0
    vol_chg_1d = np.log(v_safe / v_safe.shift(1).clip(lower=1.0))
    vol_ratio_5d = np.log(v_safe / (v_safe.rolling(5, min_periods=3).mean() + 1.0))
    vol_ratio_20d = np.log(v_safe / (v_safe.rolling(20, min_periods=10).mean() + 1.0))
    amt_ratio_20d = np.log(amt_safe / (amt_safe.rolling(20, min_periods=10).mean() + 1.0))
    vwap_proxy = amt_safe / v_safe
    d_vwap_ret = np.log(vwap_proxy / vwap_proxy.shift(1).clip(lower=eps))
    rv_5d = ret_1d.rolling(5, min_periods=3).std()
    rv_20d = ret_1d.rolling(20, min_periods=10).std()
    pv_corr_10d = ret_1d.rolling(10, min_periods=6).corr(vol_chg_1d).fillna(0.0)

    # 2. Turnover Rate (2 channels) — falls back cleanly to volume ratio if missing
    if "turn" in df.columns:
        turn_arr = pd.to_numeric(df["turn"], errors="coerce").fillna(0.0).clip(lower=0.0).to_numpy()
        if (turn_arr > 0).sum() >= 10:
            t_s = pd.Series(turn_arr + 0.01, index=idx)
            turn_chg_1d = np.log(t_s / t_s.shift(1).clip(lower=0.01))
            turn_ratio_20d = np.log(t_s / (t_s.rolling(20, min_periods=10).mean() + 0.01))
        else:
            turn_chg_1d = vol_chg_1d
            turn_ratio_20d = vol_ratio_20d
    else:
        turn_chg_1d = vol_chg_1d
        turn_ratio_20d = vol_ratio_20d

    stock_raw = pd.DataFrame({
        "ret_1d": ret_1d, "ret_intraday": ret_intraday, "gap_open": gap_open, "hl_range": hl_range,
        "upper_shadow": upper_shadow, "lower_shadow": lower_shadow, "clv": clv, "typ_dev": typ_dev,
        "ret_3d": ret_3d, "ret_5d": ret_5d, "ret_10d": ret_10d, "ret_20d": ret_20d,
        "vol_chg_1d": vol_chg_1d, "vol_ratio_5d": vol_ratio_5d, "vol_ratio_20d": vol_ratio_20d,
        "amt_ratio_20d": amt_ratio_20d, "d_vwap_ret": d_vwap_ret, "rv_5d": rv_5d, "rv_20d": rv_20d,
        "pv_corr_10d": pv_corr_10d, "turn_chg_1d": turn_chg_1d, "turn_ratio_20d": turn_ratio_20d,
    }, index=idx)
    stock_norm = _causal_zscore_df(stock_raw, window=z_norm_window, clip_z=clip_z)

    # 3. Broad Market Regime (6 channels) — already causally z-scored globally across market calendar
    mkt_block = pd.DataFrame(0.0, index=idx, columns=MARKET_REGIME_NAMES)
    raw_mkt_r1 = pd.Series(0.0, index=idx)
    raw_mkt_r5 = pd.Series(0.0, index=idx)
    if market_regime_df is not None and not market_regime_df.empty:
        # Handle duplicate date_strs safely by reindexing unique keys
        m_aligned = market_regime_df.reindex(idx).ffill().fillna(0.0)
        for col in MARKET_REGIME_NAMES:
            if col in m_aligned.columns:
                mkt_block[col] = m_aligned[col].to_numpy(dtype=np.float64)
        if "_raw_mkt_ret_1d" in m_aligned.columns:
            raw_mkt_r1 = pd.Series(m_aligned["_raw_mkt_ret_1d"].to_numpy(dtype=np.float64), index=idx)
        if "_raw_mkt_ret_5d" in m_aligned.columns:
            raw_mkt_r5 = pd.Series(m_aligned["_raw_mkt_ret_5d"].to_numpy(dtype=np.float64), index=idx)

    # 4. Sector Relative Strength (4 channels)
    stock_vs_mkt_1d = ret_1d.fillna(0.0) - raw_mkt_r1
    stock_vs_mkt_5d = ret_5d.fillna(0.0) - raw_mkt_r5
    sec_r5 = pd.Series(0.0, index=idx)
    sec_r20 = pd.Series(0.0, index=idx)
    if sector_rel_df is not None and not sector_rel_df.empty:
        s_aligned = sector_rel_df.reindex(idx).ffill().fillna(0.0)
        if "sec_rel_ret_5d" in s_aligned.columns:
            sec_r5 = pd.Series(s_aligned["sec_rel_ret_5d"].to_numpy(dtype=np.float64), index=idx)
        if "sec_rel_ret_20d" in s_aligned.columns:
            sec_r20 = pd.Series(s_aligned["sec_rel_ret_20d"].to_numpy(dtype=np.float64), index=idx)
    sec_raw = pd.DataFrame({
        "stock_vs_mkt_ret_1d": stock_vs_mkt_1d,
        "stock_vs_mkt_ret_5d": stock_vs_mkt_5d,
        "sec_rel_ret_5d": sec_r5,
        "sec_rel_ret_20d": sec_r20,
    }, index=idx)
    sec_norm = _causal_zscore_df(sec_raw, window=z_norm_window, clip_z=clip_z)

    # 5. Intraday 30m/60m Distribution Features (8 values + 2 availability masks)
    intra_block = pd.DataFrame(0.0, index=idx, columns=INTRADAY_NAMES)
    if use_intraday and intraday_df is not None and not intraday_df.empty:
        in_aligned = intraday_df.reindex(idx).fillna(0.0)
        val_cols = INTRADAY_NAMES[:8]
        # Causal z-score strictly masked to dates where intraday bars actually exist
        mask60 = (in_aligned["has_intra60"].to_numpy(dtype=np.float64) > 0.5)
        mask30 = (in_aligned["has_intra30"].to_numpy(dtype=np.float64) > 0.5)
        intra_block["has_intra60"] = mask60.astype(np.float64)
        intra_block["has_intra30"] = mask30.astype(np.float64)

        for col in val_cols:
            is_30 = col.startswith("intra30_")
            m = mask30 if is_30 else mask60
            if m.sum() >= 10:
                sub = in_aligned.loc[m, col]
                mp = min(15, max(5, z_norm_window // 4))
                rm = sub.rolling(z_norm_window, min_periods=mp).mean()
                rs = sub.rolling(z_norm_window, min_periods=mp).std().fillna(1.0)
                z_sub = ((sub - rm) / (rs + 1e-6)).replace([np.inf, -np.inf], 0.0).fillna(0.0).clip(-clip_z, clip_z)
                arr = np.zeros(len(idx), dtype=np.float64)
                arr[m] = z_sub.to_numpy(dtype=np.float64)
                intra_block[col] = arr
            elif m.sum() > 0:
                intra_block[col] = np.clip(in_aligned[col].to_numpy(dtype=np.float64), -clip_z, clip_z)

    combined = pd.concat([stock_norm, mkt_block, sec_norm, intra_block], axis=1)[FEATURE_NAMES_V2]
    arr = combined.replace([np.inf, -np.inf], 0.0).fillna(0.0).to_numpy(dtype=np.float32)
    min_p = min(20, max(10, z_norm_window // 3))
    first_valid = max(20, min_p)
    return arr, first_valid


def compute_panel_sector_relative_returns(
    panel: Dict[str, pd.DataFrame],
    industry_map: Dict[str, str],
    market_regime_df: Optional[pd.DataFrame],
) -> Dict[str, pd.DataFrame]:
    """
    Compute leave-one-out causal sector relative returns (5d and 20d vs CSI 300)
    for every stock in `panel`. Strictly uses close prices up to date t.
    """
    if not panel or not industry_map:
        return {}

    eps = 1e-8
    records = []
    for code, df in panel.items():
        ind = str(industry_map.get(code) or "").strip()
        if not ind or df is None or len(df) < 25:
            continue
        dt_s = pd.to_datetime(df["date"]).dt.strftime("%Y-%m-%d").to_numpy()
        c = pd.Series(df["close"].astype(float).clip(lower=eps).to_numpy())
        r5 = np.log(c / c.shift(5).clip(lower=eps)).fillna(0.0).to_numpy(dtype=np.float32)
        r20 = np.log(c / c.shift(20).clip(lower=eps)).fillna(0.0).to_numpy(dtype=np.float32)
        records.append(pd.DataFrame({
            "date_str": dt_s,
            "code": code,
            "industry": ind,
            "r5": r5,
            "r20": r20,
        }))

    if not records:
        return {}

    long_df = pd.concat(records, ignore_index=True)
    grp_sum5 = long_df.groupby(["date_str", "industry"])["r5"].transform("sum")
    grp_sum20 = long_df.groupby(["date_str", "industry"])["r20"].transform("sum")
    grp_cnt = long_df.groupby(["date_str", "industry"])["r5"].transform("count")

    # Leave-one-out industry peer average (falls back to self-inclusive mean when only 1 peer)
    denom = np.where(grp_cnt > 1, grp_cnt - 1, grp_cnt)
    peer_r5 = np.where(grp_cnt > 1, (grp_sum5 - long_df["r5"]) / denom, long_df["r5"])
    peer_r20 = np.where(grp_cnt > 1, (grp_sum20 - long_df["r20"]) / denom, long_df["r20"])
    long_df["peer_r5"] = peer_r5
    long_df["peer_r20"] = peer_r20

    if market_regime_df is not None and not market_regime_df.empty:
        m5 = market_regime_df["_raw_mkt_ret_5d"].to_dict() if "_raw_mkt_ret_5d" in market_regime_df.columns else {}
        m20 = market_regime_df["_raw_mkt_ret_20d"].to_dict() if "_raw_mkt_ret_20d" in market_regime_df.columns else {}
        long_df["sec_rel_ret_5d"] = long_df["peer_r5"] - long_df["date_str"].map(m5).fillna(0.0)
        long_df["sec_rel_ret_20d"] = long_df["peer_r20"] - long_df["date_str"].map(m20).fillna(0.0)
    else:
        long_df["sec_rel_ret_5d"] = long_df["peer_r5"]
        long_df["sec_rel_ret_20d"] = long_df["peer_r20"]

    out: Dict[str, pd.DataFrame] = {}
    for code, grp in long_df.groupby("code", sort=False):
        out[str(code)] = grp[["date_str", "sec_rel_ret_5d", "sec_rel_ret_20d"]].drop_duplicates("date_str").set_index("date_str")
    return out


def is_pit_member(
    code: str,
    date_str: str,
    snapshot_dates: List[str],
    snapshots: Dict[str, set],
) -> bool:
    """Return True if `code` was in CSI 800 on the latest snapshot <= `date_str`."""
    if not snapshot_dates or not snapshots:
        return True
    chosen = snapshot_dates[0]
    for sd in snapshot_dates:
        if sd <= date_str:
            chosen = sd
        else:
            break
    return code in snapshots.get(chosen, set())


@dataclass
class UniverseSampleIndexV2:
    all_features: torch.Tensor        # [TotalBars, 42] float32
    dates: np.ndarray                 # [N] str 'YYYY-MM-DD'
    codes: np.ndarray                 # [N] str stock codes
    is_delisted: np.ndarray           # [N] bool
    is_pit_csi800: np.ndarray         # [N] bool
    global_end_pos: torch.Tensor      # [N] int64
    y_alpha: torch.Tensor             # [N] float32 standardized CS excess return
    y_excess_raw: torch.Tensor        # [N] float32 raw CS excess log return
    y_dir: torch.Tensor               # [N] float32 binary direction (1 if excess > 0)
    seq_len: int
    feature_names: List[str]
    stats: Dict[str, object]


def build_universe_dataset_v2(
    panel: Dict[str, pd.DataFrame],
    index_panel: Dict[str, pd.DataFrame],
    industry_map: Dict[str, str],
    intraday_map: Optional[Dict[str, pd.DataFrame]] = None,
    pit_snapshots: Optional[Dict[str, set]] = None,
    delisted_codes: Optional[set] = None,
    pit_membership_filter: bool = True,
    seq_len: int = 30,
    horizon: int = 5,
    z_norm_window: int = 60,
    clip_z: float = 5.0,
    use_intraday: bool = True,
) -> UniverseSampleIndexV2:
    """
    Build million-scale cross-sectionally labeled dataset with:
      - Market regime alignment
      - Leave-one-out PIT sector relative strength
      - midfreq_t0 30m/60m intraday distribution fusion
      - Point-in-time CSI 800 membership filter + delisted A-share crash retention
    """
    market_regime_df = compute_market_regime_table(index_panel, z_norm_window=z_norm_window, clip_z=clip_z)
    sector_rel_map = compute_panel_sector_relative_returns(panel, industry_map, market_regime_df)
    intraday_map = intraday_map or {}
    delisted_set = {str(c).strip().zfill(6) for c in (delisted_codes or set())}

    snap_dates = sorted((pit_snapshots or {}).keys())
    # Fast vector lookup: map code -> sorted list of (start_date, end_date) intervals? Better: precompute per snapshot!
    snap_sets = {d: set(codes) for d, codes in (pit_snapshots or {}).items()} if pit_snapshots else {}

    feat_chunks: List[torch.Tensor] = []
    sample_dates: List[str] = []
    sample_codes: List[str] = []
    sample_pos: List[int] = []
    sample_fwd: List[float] = []
    sample_delist: List[bool] = []
    sample_pit: List[bool] = []

    n_stocks_used = 0
    n_delisted_used = 0
    n_intra60_stocks = 0
    n_intra30_stocks = 0
    intra60_rows = 0
    intra30_rows = 0

    import bisect
    offset = 0
    for code, df in sorted(panel.items()):
        if df is None or len(df) < seq_len + horizon + 20:
            continue

        intra_df = intraday_map.get(code)
        feats, first_valid = compute_stock_features_v2(
            df=df,
            market_regime_df=market_regime_df,
            sector_rel_df=sector_rel_map.get(code),
            intraday_df=intra_df,
            z_norm_window=z_norm_window,
            clip_z=clip_z,
            use_intraday=use_intraday,
        )
        c60 = float(feats[:, FEATURE_NAMES_V2.index("has_intra60")].sum())
        c30 = float(feats[:, FEATURE_NAMES_V2.index("has_intra30")].sum())
        if c60 > 0:
            n_intra60_stocks += 1
            intra60_rows += int(c60)
        if c30 > 0:
            n_intra30_stocks += 1
            intra30_rows += int(c30)

        closes = df["close"].astype(float).to_numpy()
        dates = pd.to_datetime(df["date"]).dt.strftime("%Y-%m-%d").to_numpy()
        is_del = code in delisted_set

        feat_chunks.append(torch.from_numpy(feats))
        n_bars = len(df)
        start_t = max(first_valid + seq_len - 1, seq_len - 1)
        end_t = n_bars - horizon

        kept_any = False
        for t in range(start_t, end_t):
            c_now = closes[t]
            c_fut = closes[t + horizon]
            if not (c_now > 0 and c_fut > 0):
                continue
            fwd_ret = float(np.log(c_fut / c_now))
            # Retain genuine severe delisting losses (-86% ~ +171%) while discarding broken splits
            if not (-2.0 <= fwd_ret <= 1.0):
                continue

            dt_str = dates[t]
            in_pit = True
            if snap_dates:
                pos_idx = bisect.bisect_right(snap_dates, dt_str) - 1
                chosen_snap = snap_dates[max(0, pos_idx)]
                in_pit = code in snap_sets[chosen_snap]

            # Keep if either PIT CSI 800 member OR historical delisted stock (eliminates survivorship bias!)
            if pit_membership_filter and snap_dates and (not in_pit) and (not is_del):
                continue

            sample_dates.append(dt_str)
            sample_codes.append(code)
            sample_pos.append(offset + t)
            sample_fwd.append(fwd_ret)
            sample_delist.append(is_del)
            sample_pit.append(in_pit)
            kept_any = True

        if kept_any:
            n_stocks_used += 1
            if is_del:
                n_delisted_used += 1
        offset += n_bars

    if not sample_pos:
        raise ValueError("No valid training samples built from CSI 800 + PIT + delisted panel.")

    meta_df = pd.DataFrame({
        "date": sample_dates,
        "code": sample_codes,
        "pos": sample_pos,
        "fwd_ret": sample_fwd,
        "is_delisted": sample_delist,
        "is_pit_csi800": sample_pit,
    }).sort_values(["date", "code"]).reset_index(drop=True)

    cs_mean = meta_df.groupby("date")["fwd_ret"].transform("mean")
    cs_std = meta_df.groupby("date")["fwd_ret"].transform("std").fillna(0.025).clip(lower=1e-4)
    meta_df["excess_raw"] = meta_df["fwd_ret"] - cs_mean
    meta_df["y_alpha"] = (meta_df["excess_raw"] / cs_std).clip(-3.0, 3.0)
    meta_df["y_dir"] = (meta_df["excess_raw"] > 0.0).astype(np.float32)

    all_features = torch.cat(feat_chunks, dim=0).contiguous()
    stats = {
        "n_stocks_panel": len(panel),
        "n_stocks_used": n_stocks_used,
        "n_delisted_samples": int(meta_df["is_delisted"].sum()),
        "n_delisted_stocks": n_delisted_used,
        "n_pit_csi800_samples": int(meta_df["is_pit_csi800"].sum()),
        "n_pit_snapshots": len(snap_dates),
        "n_total_samples": int(len(meta_df)),
        "n_trading_days": int(meta_df["date"].nunique()),
        "date_min": str(meta_df["date"].min()),
        "date_max": str(meta_df["date"].max()),
        "num_features": NUM_FEATURES,
        "n_intra60_stocks": n_intra60_stocks,
        "n_intra30_stocks": n_intra30_stocks,
        "intra60_bar_days": intra60_rows,
        "intra30_bar_days": intra30_rows,
        "total_feature_bars": int(all_features.shape[0]),
        "tensor_memory_mb": round(all_features.numel() * 4 / (1024 ** 2), 2),
    }

    return UniverseSampleIndexV2(
        all_features=all_features,
        dates=meta_df["date"].to_numpy(),
        codes=meta_df["code"].to_numpy(),
        is_delisted=meta_df["is_delisted"].to_numpy(dtype=bool),
        is_pit_csi800=meta_df["is_pit_csi800"].to_numpy(dtype=bool),
        global_end_pos=torch.tensor(meta_df["pos"].to_numpy(), dtype=torch.long),
        y_alpha=torch.tensor(meta_df["y_alpha"].to_numpy(), dtype=torch.float32),
        y_excess_raw=torch.tensor(meta_df["excess_raw"].to_numpy(), dtype=torch.float32),
        y_dir=torch.tensor(meta_df["y_dir"].to_numpy(), dtype=torch.float32),
        seq_len=seq_len,
        feature_names=list(FEATURE_NAMES_V2),
        stats=stats,
    )


def build_stock_inference_sequences_v2(
    df: pd.DataFrame,
    market_regime_df: Optional[pd.DataFrame] = None,
    sector_rel_df: Optional[pd.DataFrame] = None,
    intraday_df: Optional[pd.DataFrame] = None,
    seq_len: int = 30,
    z_norm_window: int = 60,
    clip_z: float = 5.0,
    use_intraday: bool = True,
) -> Tuple[torch.Tensor, np.ndarray]:
    feats, first_valid = compute_stock_features_v2(
        df=df,
        market_regime_df=market_regime_df,
        sector_rel_df=sector_rel_df,
        intraday_df=intraday_df,
        z_norm_window=z_norm_window,
        clip_z=clip_z,
        use_intraday=use_intraday,
    )
    n_bars = len(df)
    start_t = max(first_valid + seq_len - 1, seq_len - 1)
    if start_t >= n_bars:
        return torch.empty((0, seq_len, feats.shape[1]), dtype=torch.float32), np.array([], dtype=np.int64)

    seqs = [feats[t - seq_len + 1 : t + 1] for t in range(start_t, n_bars)]
    idxs = np.arange(start_t, n_bars, dtype=np.int64)
    return torch.from_numpy(np.stack(seqs, axis=0)), idxs
