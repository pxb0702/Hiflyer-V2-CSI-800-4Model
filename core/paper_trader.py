"""
Live Shared-Capital Portfolio Paper Trading Engine for High-Flyer Pure-Data V2 (highflyer_v2, Port 5005).
- Full A-share pool: CSI 800 + 9 watchlist stocks (~802+ stocks).
- Shared initial capital: RMB 1,000,000 | Single-stock cap: RMB 400,000.
- Inference acceleration: Uses exported OpenVINO IR on Intel AI Boost NPU (`NPU`) by default,
  gracefully falling back to OpenVINO GPU / CPU or PyTorch XPU / CPU if IR isn't exported yet.
- Supports switching between `ensemble` (RankIC-weighted 4-arch blend) and individual architectures
  (`gru_attn`, `tcn`, `patch_transformer`, `alphanet`).
"""

import bisect
import ctypes
from datetime import datetime, timedelta
import json
import os
import threading
import time
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
import torch

from config import HighFlyerV2Config, MODEL_ARCHS, PROJECT_TITLE, SERVER_PORT
from core.data_feed import (
    DATA_DIR,
    DATASET_STATS_FILE,
    INDEX_DIR,
    UNIVERSE_META_FILE,
    load_active_scan_panel,
    refresh_daily_cache_post_close,
)
from core.device import get_hardware_info, resolve_torch_device
from core.ensemble import blend_predictions_cross_sectional
from core.features import (
    FEATURE_NAMES_V2,
    NUM_FEATURES,
    compute_market_regime_table,
    compute_panel_sector_relative_returns,
    compute_stock_features_v2,
)
from core.live_feed import (
    fetch_batch_index_quotes,
    fetch_batch_live_quotes,
    get_daily_limit_pct,
    merge_live_quote_into_df,
)
from core.models import build_model
from core.notifier import send_wechat_message
from core.openvino_engine import OpenVINOScorer, OV_DIR, list_exported_ir_models
from core.watchlist import load_watchlist

PORTFOLIO_FILE = os.path.join(DATA_DIR, "paper_portfolio.json")
LATEST_REPORT_MD = os.path.join(DATA_DIR, "daily_closing_report_latest.md")
COMPARISON_FILE = os.path.join(DATA_DIR, "model_comparison.json")
HW_BENCH_FILE = os.path.join(DATA_DIR, "hardware_benchmark.json")
TRADE_CALENDAR_FILE = os.path.join(DATA_DIR, "cache", "trade_calendar.json")
CKPT_DIR = os.path.join(DATA_DIR, "checkpoints")

INITIAL_CAPITAL = 1_000_000.0
MAX_PER_STOCK_CASH = 100_000.0


def _is_a_share_trading_window(now: Optional[datetime] = None) -> bool:
    now = now or datetime.now()
    if now.weekday() >= 5:
        return False
    hm = now.hour * 60 + now.minute
    return (9 * 60 + 30 <= hm <= 11 * 60 + 32) or (13 * 60 <= hm <= 15 * 60 + 2)


def _is_rebalance_window(now: Optional[datetime] = None) -> bool:
    now = now or datetime.now()
    if now.weekday() >= 5:
        return False
    hm = now.hour * 60 + now.minute
    return 14 * 60 + 48 <= hm <= 15 * 60 + 2


def _is_after_market_close(now: Optional[datetime] = None) -> bool:
    now = now or datetime.now()
    if now.weekday() >= 5:
        return False
    return (now.hour * 60 + now.minute) >= (15 * 60 + 5)


class PaperTradingManagerHFV2:
    def __init__(self):
        self._lock = threading.RLock()
        self._stop_event = threading.Event()
        self._scheduler_thread: Optional[threading.Thread] = None
        self._ov_cache: Dict[str, OpenVINOScorer] = {}
        self._pt_cache: Dict[str, Tuple[torch.nn.Module, torch.device]] = {}
        self._trading_dates: List[str] = []
        self._trade_cal_range: Tuple[str, str] = ("", "")
        self._trade_cal_set: set = set()
        self._trade_cal_last_fetch_ep: float = 0.0

    def default_strategy_params(self) -> Dict[str, Any]:
        return {
            "model_mode": "ensemble",        # "ensemble", "gru_attn", "tcn", "patch_transformer", "alphanet"
            "ckpt_mode": "prod_latest",      # "prod_latest", "fold3_2025_2026"
            "infer_device": "NPU",           # "NPU", "GPU", "CPU", "auto"
            "regime_ma60_enabled": True,     # Macro CSI800 MA60 bear defense (replaces whipsaw-prone MA20)
            "regime_ma20_enabled": False,    # Disabled by default (MA20 whipsaws in A-shares)
            "bear_force_trim": True,         # Actively trim weakest unlocked positions to bear_max_positions when <MA60
            "hourly_risk_guard": True,       # Check hard SL/TP/trailing every hour during trading hours
            "bear_max_positions": 2,         # <= 2 × ¥100k = 20% exposure when CSI800 < MA60
            "max_positions": 10,             # Equal-slot split: <= ¥100k × 10 = ¥1,000,000
            "max_per_stock_cash": MAX_PER_STOCK_CASH,
            "entry_top_pct": 0.08,           # Top 8% of CSI 800 (~64 stocks)
            "exit_rank_pct": 0.35,           # Wider hysteresis (A1): cuts noisy churn & matches horizon=5
            "min_entry_alpha": 0.05,
            "min_entry_prob": 0.48,
            "min_holding_days": 5,           # Aligned with 5-day forward target horizon (A1)
            "max_holding_days": 15,          # Calmer capital recycling (A1)
            "stop_loss_pct": 0.08,
            "sl_cooldown_days": 5,           # Always-on trading-day cooldown after hard stop-loss
            "bear_no_knife_enabled": True,   # Block falling-knife buys only when in bear defense (CSI800 < MA60)
            "bear_no_knife_pct": -5.0,       # Skip entry when daily pct_change <= -5.0% in bear defense
            "take_profit_pct": 0.18,
            "trailing_activate_pct": 0.08,
            "trailing_drawdown_pct": 0.05,
        }

    def create_initial_portfolio(self) -> Dict[str, Any]:
        now_str = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        return {
            "version": "hf_v2_csi800_npu",
            "created_at": now_str,
            "initial_capital": INITIAL_CAPITAL,
            "cash": INITIAL_CAPITAL,
            "realized_pnl": 0.0,
            "total_fees": 0.0,
            "positions": {},
            "latest_rankings": [],
            "latest_regime": {},
            "latest_scan_meta": {},
            "trades": [],
            "sl_cooldown": {},
            "equity_history": [{"date": datetime.now().strftime("%Y-%m-%d"), "total_equity": INITIAL_CAPITAL, "cash": INITIAL_CAPITAL}],
            "last_scan_time": "",
            "last_hourly_check": "",
            "last_hourly_epoch": 0.0,
            "last_rebalance_date": "",
            "last_report_date": "",
            "strategy_params": self.default_strategy_params(),
        }

    def load_portfolio(self) -> Dict[str, Any]:
        with self._lock:
            if os.path.exists(PORTFOLIO_FILE):
                try:
                    with open(PORTFOLIO_FILE, "r", encoding="utf-8") as f:
                        p = json.load(f)
                    if isinstance(p, dict) and "cash" in p:
                        sp = self.default_strategy_params()
                        sp.update(p.get("strategy_params") or {})
                        p["strategy_params"] = sp
                        p.setdefault("sl_cooldown", {})
                        return p
                except Exception:
                    pass
            p = self.create_initial_portfolio()
            self.save_portfolio(p)
            return p

    def save_portfolio(self, portfolio: Dict[str, Any]) -> None:
        os.makedirs(DATA_DIR, exist_ok=True)
        with open(PORTFOLIO_FILE, "w", encoding="utf-8") as f:
            json.dump(portfolio, f, ensure_ascii=False, indent=2)

    def reset_portfolio(self) -> Dict[str, Any]:
        with self._lock:
            p = self.create_initial_portfolio()
            self.save_portfolio(p)
            return self._build_summary(p)

    def update_strategy_params(self, updates: Dict[str, Any]) -> Dict[str, Any]:
        with self._lock:
            p = self.load_portfolio()
            sp = p["strategy_params"]
            for k in self.default_strategy_params():
                if k in updates:
                    sp[k] = updates[k]
            p["strategy_params"] = sp
            self.save_portfolio(p)
            return self._build_summary(p)

    def _resolve_model_weights(self) -> Dict[str, float]:
        if os.path.exists(COMPARISON_FILE):
            try:
                with open(COMPARISON_FILE, "r", encoding="utf-8") as f:
                    comp = json.load(f)
                w = comp.get("ensemble_weights") or {}
                if w:
                    return {k: float(v) for k, v in w.items() if float(v) > 0}
            except Exception:
                pass
        return {m: 0.25 for m in MODEL_ARCHS}

    def _resolve_checkpoint(self, model_type: str, ckpt_mode: str) -> Optional[str]:
        if not os.path.exists(CKPT_DIR):
            return None
        cands = [
            f"{ckpt_mode}_{model_type}.pt",
            f"prod_latest_{model_type}.pt",
            f"fold3_2025_2026_{model_type}.pt",
            f"fold2_2023_2024_{model_type}.pt",
            f"fold1_2021_2022_{model_type}.pt",
        ]
        for fname in cands:
            p = os.path.join(CKPT_DIR, fname)
            if os.path.exists(p):
                return p
        return None

    def _resolve_ir_xml(self, model_type: str, ckpt_mode: str) -> Optional[str]:
        if not os.path.exists(OV_DIR):
            return None
        meta_list = list_exported_ir_models(OV_DIR)
        for prefix in (ckpt_mode, "prod_latest", "fold3_2025_2026", "fold2_2023_2024", "fold1_2021_2022"):
            for item in meta_list:
                if item.get("model_type") == model_type and str(item.get("ir_name", "")).startswith(prefix):
                    xml_p = item.get("xml_path", "")
                    if xml_p and os.path.exists(xml_p):
                        return xml_p
        for item in meta_list:
            if item.get("model_type") == model_type and os.path.exists(item.get("xml_path", "")):
                return item["xml_path"]
        return None

    def _infer_single_model(
        self,
        model_type: str,
        ckpt_mode: str,
        x_np: np.ndarray,
        preferred_device: str = "NPU",
    ) -> Tuple[np.ndarray, np.ndarray, str, float]:
        """Run one model using OpenVINO IR (preferred NPU) or PyTorch fallback. Returns (alpha, prob, backend, latency_ms)."""
        t0 = time.perf_counter()
        xml_p = self._resolve_ir_xml(model_type, ckpt_mode)
        if xml_p:
            cache_key = f"{xml_p}|{preferred_device}"
            try:
                scorer = self._ov_cache.get(cache_key)
                if scorer is None:
                    scorer = OpenVINOScorer(xml_p, preferred_device=preferred_device)
                    self._ov_cache[cache_key] = scorer
                pa, pp = scorer.predict(x_np)
                return pa, pp, f"OpenVINO {scorer.device}", round((time.perf_counter() - t0) * 1000.0, 2)
            except Exception as e:
                print(f"[PaperHFV2] OpenVINO fallback for {model_type}: {e}", flush=True)

        ckpt_p = self._resolve_checkpoint(model_type, ckpt_mode)
        if not ckpt_p:
            raise FileNotFoundError(f"No checkpoint or OpenVINO IR found for model={model_type}")
        pt_key = ckpt_p
        if pt_key not in self._pt_cache:
            dev = resolve_torch_device("auto")
            ckpt = torch.load(ckpt_p, map_location="cpu", weights_only=False)
            cfg = ckpt.get("config", {})
            n_feat = int(ckpt.get("num_features") or NUM_FEATURES)
            m = build_model(
                model_type=model_type,
                num_features=n_feat,
                hidden_dim=int(cfg.get("hidden_dim", 128)),
                num_layers=int(cfg.get("num_layers", 2)),
                seq_len=int(cfg.get("seq_len", 30)),
                dropout=float(cfg.get("dropout", 0.25)),
                patch_len=int(cfg.get("patch_len", 5)),
                patch_stride=int(cfg.get("patch_stride", 3)),
                nhead=int(cfg.get("nhead", 4)),
            ).to(dev)
            m.load_state_dict(ckpt["model_state"])
            m.eval()
            self._pt_cache[pt_key] = (m, dev)
        model, dev = self._pt_cache[pt_key]
        with torch.no_grad():
            bx = torch.from_numpy(x_np).to(dev)
            pa, pl = model(bx)
            pa_np = pa.cpu().numpy()
            pp_np = torch.sigmoid(pl).cpu().numpy()
        return pa_np, pp_np, f"PyTorch {dev.type.upper()}", round((time.perf_counter() - t0) * 1000.0, 2)

    def _compute_regime(
        self,
        panel: Dict[str, pd.DataFrame],
        index_panel: Dict[str, pd.DataFrame],
        market_regime_df: pd.DataFrame,
        industry_map: Dict[str, str],
        active_date: str,
    ) -> Dict[str, Any]:
        closes_list = []
        for code, df in panel.items():
            sub = df[pd.to_datetime(df["date"]).dt.strftime("%Y-%m-%d") <= active_date].tail(70)
            if len(sub) >= 20:
                s = sub.set_index(pd.to_datetime(sub["date"]).dt.strftime("%Y-%m-%d"))["close"].pct_change().fillna(0.0)
                closes_list.append(s)
        above_ma20 = True
        dist_pct = 0.0
        above_ma60 = True
        dist60_pct = 0.0
        csi800_close = 0.0
        csi800_ma60 = 0.0
        if closes_list:
            ew = pd.concat(closes_list, axis=1).mean(axis=1).fillna(0.0)
            idx_curve = (1.0 + ew).cumprod()
            ma20 = idx_curve.rolling(20, min_periods=10).mean()
            if len(idx_curve) >= 20 and ma20.iloc[-1] > 0:
                above_ma20 = bool(idx_curve.iloc[-1] >= ma20.iloc[-1])
                dist_pct = round(float((idx_curve.iloc[-1] / ma20.iloc[-1] - 1.0) * 100.0), 2)
            # Fallback MA60 from equal-weight universe if 000906 index unavailable
            ma60_ew = idx_curve.rolling(60, min_periods=20).mean()
            if len(idx_curve) >= 30 and ma60_ew.iloc[-1] > 0:
                above_ma60 = bool(idx_curve.iloc[-1] >= ma60_ew.iloc[-1])
                dist60_pct = round(float((idx_curve.iloc[-1] / ma60_ew.iloc[-1] - 1.0) * 100.0), 2)

        # Primary MA60 macro regime from CSI 800 index (000906)
        i8 = index_panel.get("000906")
        if i8 is not None and not i8.empty:
            i8_sub = i8[pd.to_datetime(i8["date"]).dt.strftime("%Y-%m-%d") <= active_date].sort_values("date")
            if len(i8_sub) >= 25:
                c_s = i8_sub["close"].astype(float)
                m60 = c_s.rolling(60, min_periods=20).mean()
                if m60.iloc[-1] > 0:
                    csi800_close = round(float(c_s.iloc[-1]), 2)
                    csi800_ma60 = round(float(m60.iloc[-1]), 2)
                    above_ma60 = bool(c_s.iloc[-1] >= m60.iloc[-1])
                    dist60_pct = round(float((c_s.iloc[-1] / m60.iloc[-1] - 1.0) * 100.0), 2)

        mkt_amt_yi = 0.0
        size_spread_pct = 0.0
        if not market_regime_df.empty:
            last_row = market_regime_df.iloc[-1]
            mkt_amt_yi = round(float(last_row.get("_raw_mkt_amt_yi", 0.0)), 1)
            size_spread_pct = round(float(last_row.get("_raw_mkt_size_spread_5d", 0.0)) * 100.0, 2)

        # Top/bottom sectors by 5d return
        sec_rets: Dict[str, List[float]] = {}
        for code, df in panel.items():
            ind = industry_map.get(code, "")
            if not ind or len(df) < 6:
                continue
            r5 = (float(df["close"].iloc[-1]) / float(df["close"].iloc[-6]) - 1.0) * 100.0
            sec_rets.setdefault(ind, []).append(r5)
        sec_avg = sorted(
            ((k, round(float(np.mean(v)), 2), len(v)) for k, v in sec_rets.items() if len(v) >= 3),
            key=lambda x: x[1],
            reverse=True,
        )

        return {
            "active_date": active_date,
            "is_bull_ma20": above_ma20,
            "ew_vs_ma20_pct": dist_pct,
            "is_bull_ma60": above_ma60,
            "csi800_vs_ma60_pct": dist60_pct,
            "csi800_close": csi800_close,
            "csi800_ma60": csi800_ma60,
            "mkt_turnover_yi": mkt_amt_yi,
            "csi500_minus_csi300_5d_pct": size_spread_pct,
            "top_sectors": [{"name": k, "ret_5d_pct": r, "count": c} for k, r, c in sec_avg[:5]],
            "bottom_sectors": [{"name": k, "ret_5d_pct": r, "count": c} for k, r, c in sec_avg[-3:]],
        }

    def _score_universe(
        self,
        model_mode: str,
        ckpt_mode: str,
        infer_device: str,
        use_live_quotes: bool = True,
    ) -> Tuple[List[Dict[str, Any]], Dict[str, Dict[str, Any]], str, Dict[str, Any], Dict[str, Any]]:
        cfg = HighFlyerV2Config()
        watchlist = load_watchlist()
        watch_codes = [w["code"] for w in watchlist]
        watch_set = set(watch_codes)

        panel, names, industry_map, index_panel, intraday_map = load_active_scan_panel(watch_codes, lookback_start="2025-01-01")
        for w in watchlist:
            names.setdefault(w["code"], w["name"])

        live_quotes: Dict[str, Dict] = {}
        if use_live_quotes and panel:
            live_quotes = fetch_batch_live_quotes(list(panel.keys()))
            for code in list(panel.keys()):
                if code in live_quotes:
                    panel[code] = merge_live_quote_into_df(panel[code], code, live_quotes[code])

        market_regime_df = compute_market_regime_table(index_panel, z_norm_window=cfg.z_norm_window, clip_z=cfg.clip_z)
        sector_rel_map = compute_panel_sector_relative_returns(panel, industry_map, market_regime_df)

        latest_dates = []
        seq_list = []
        meta_rows = []
        idx_has60 = FEATURE_NAMES_V2.index("has_intra60")
        idx_has30 = FEATURE_NAMES_V2.index("has_intra30")

        for code, df in sorted(panel.items()):
            if len(df) < cfg.seq_len + 20:
                continue
            feats, _ = compute_stock_features_v2(
                df=df,
                market_regime_df=market_regime_df,
                sector_rel_df=sector_rel_map.get(code),
                intraday_df=intraday_map.get(code),
                z_norm_window=cfg.z_norm_window,
                clip_z=cfg.clip_z,
                use_intraday=cfg.use_intraday_features,
            )
            seq_list.append(feats[-cfg.seq_len :])
            last = df.iloc[-1]
            dt_str = str(last["date"])[:10]
            latest_dates.append(dt_str)
            meta_rows.append({
                "code": code,
                "name": names.get(code, code),
                "industry": industry_map.get(code, "未分类"),
                "is_watchlist": code in watch_set,
                "date": dt_str,
                "close": round(float(last["close"]), 3),
                "pct_change": round(float(last.get("pct_change", 0.0)), 2),
                "turn": round(float(last.get("turn", 0.0)), 2),
                "is_limit_up": bool(last.get("is_limit_up", False)),
                "is_limit_down": bool(last.get("is_limit_down", False)),
                "has_intra60": bool(feats[-1, idx_has60] > 0.5),
                "has_intra30": bool(feats[-1, idx_has30] > 0.5),
            })

        if not seq_list:
            raise RuntimeError("No CSI 800 stocks available for scanning. Run `sync_data.py` first.")

        x_np = np.stack(seq_list, axis=0).astype(np.float32)
        active_date = pd.Series(latest_dates).mode().iloc[0]

        weights_cfg = self._resolve_model_weights()
        target_models = MODEL_ARCHS if model_mode == "ensemble" else [model_mode]

        preds_alpha: Dict[str, np.ndarray] = {}
        preds_prob: Dict[str, np.ndarray] = {}
        backend_log: Dict[str, Any] = {}
        total_infer_ms = 0.0

        for m in target_models:
            try:
                pa, pp, backend_str, lat_ms = self._infer_single_model(m, ckpt_mode, x_np, preferred_device=infer_device)
                preds_alpha[m] = pa
                preds_prob[m] = pp
                backend_log[m] = {"backend": backend_str, "latency_ms": lat_ms}
                total_infer_ms += lat_ms
            except FileNotFoundError:
                continue

        if not preds_alpha:
            raise RuntimeError("No trained checkpoints or OpenVINO IR models found. Run `train_and_compare.py` first.")

        if len(preds_alpha) > 1 and model_mode == "ensemble":
            dates_arr = np.array([active_date] * len(meta_rows))
            blended_a, blended_p = blend_predictions_cross_sectional(dates_arr, preds_alpha, preds_prob, weights_cfg)
        else:
            only = next(iter(preds_alpha.keys()))
            blended_a, blended_p = preds_alpha[only], preds_prob[only]

        rankings = []
        for i, row in enumerate(meta_rows):
            sub_scores = {m: round(float(preds_alpha[m][i]), 4) for m in preds_alpha}
            rankings.append({
                **row,
                "pred_alpha": round(float(blended_a[i]), 4),
                "pred_prob": round(float(blended_p[i]), 4),
                "model_scores": sub_scores,
            })

        rankings.sort(key=lambda r: r["pred_alpha"], reverse=True)
        n_total = len(rankings)
        for rank_i, r in enumerate(rankings, 1):
            r["rank"] = rank_i
            r["top_pct"] = round(rank_i / n_total * 100.0, 2)

        regime = self._compute_regime(panel, index_panel, market_regime_df, industry_map, active_date)
        i8_df = index_panel.get("000906")
        if i8_df is not None and not i8_df.empty:
            tds = sorted(set(pd.to_datetime(i8_df["date"]).dt.strftime("%Y-%m-%d").tolist()))
            if active_date and (not tds or tds[-1] < active_date):
                tds.append(active_date)
            self._trading_dates = tds
        scan_meta = {
            "active_date": active_date,
            "n_scanned": n_total,
            "model_mode": model_mode,
            "ckpt_mode": ckpt_mode,
            "models_used": list(preds_alpha.keys()),
            "ensemble_weights": weights_cfg if model_mode == "ensemble" else {next(iter(preds_alpha)): 1.0},
            "backends": backend_log,
            "total_infer_ms": round(total_infer_ms, 2),
        }
        return rankings, live_quotes, active_date, regime, scan_meta

    @staticmethod
    def _calc_buy_fees(gross: float, cfg: HighFlyerV2Config) -> float:
        return max(gross * cfg.commission_rate, cfg.min_commission) + gross * cfg.transfer_fee_rate

    @staticmethod
    def _calc_sell_fees(gross: float, cfg: HighFlyerV2Config) -> float:
        return max(gross * cfg.commission_rate, cfg.min_commission) + gross * (cfg.transfer_fee_rate + cfg.stamp_duty_rate)

    @staticmethod
    def _trading_days_since(from_date: str, to_date: str, trading_dates: List[str]) -> int:
        if not from_date or not to_date or to_date <= from_date:
            return 0
        if trading_dates:
            return max(0, bisect.bisect_right(trading_dates, to_date) - bisect.bisect_right(trading_dates, from_date))
        return max(0, int((pd.to_datetime(to_date) - pd.to_datetime(from_date)).days * 5 / 7))

    @staticmethod
    def _effective_sl_cooldown(portfolio: Dict[str, Any]) -> Dict[str, str]:
        """Merge persisted sl_cooldown map with historical hard stop-loss sells in trades."""
        eff: Dict[str, str] = {str(k): str(v) for k, v in (portfolio.get("sl_cooldown") or {}).items() if v}
        for t in (portfolio.get("trades") or []):
            if str(t.get("action", "")).upper() == "SELL" and "硬止损" in str(t.get("reason", "")):
                c = str(t.get("code", ""))
                dt = str(t.get("date", ""))[:10]
                if c and dt and (c not in eff or dt > eff[c]):
                    eff[c] = dt
        return eff

    def run_scan(self, allow_trade: bool = False, allow_new_entries: bool = False, use_live_quotes: bool = True) -> Dict[str, Any]:
        with self._lock:
            p = self.load_portfolio()
            sp = p["strategy_params"]
            cfg = HighFlyerV2Config()

            rankings, _, active_date, regime, scan_meta = self._score_universe(
                model_mode=str(sp.get("model_mode") or "ensemble"),
                ckpt_mode=str(sp.get("ckpt_mode") or "prod_latest"),
                infer_device=str(sp.get("infer_device") or "NPU"),
                use_live_quotes=use_live_quotes,
            )
            rank_map = {r["code"]: r for r in rankings}

            # T+1 settlement & mark-to-market
            for code, pos in p["positions"].items():
                if pos.get("buy_date", "") < active_date:
                    pos["available_shares"] = pos["shares"]
                if code in rank_map:
                    cur_px = rank_map[code]["close"]
                    pos["last_price"] = cur_px
                    pos["highest_price"] = max(float(pos.get("highest_price", cur_px)), cur_px)
                    pos["last_rank"] = rank_map[code]["rank"]
                    pos["last_top_pct"] = rank_map[code]["top_pct"]
                    pos["last_alpha"] = rank_map[code]["pred_alpha"]
                    pos["last_prob"] = rank_map[code]["pred_prob"]

            executed = []
            if allow_trade:
                # 1. Exits
                for code in list(p["positions"].keys()):
                    pos = p["positions"][code]
                    rinfo = rank_map.get(code)
                    if rinfo is None or pos.get("available_shares", 0) <= 0 or rinfo.get("is_limit_down"):
                        continue
                    cur_px = rinfo["close"]
                    entry_px = float(pos["entry_price"])
                    hi_px = float(pos.get("highest_price", cur_px))
                    gain = (cur_px - entry_px) / entry_px if entry_px > 0 else 0.0
                    peak_gain = (hi_px - entry_px) / entry_px if entry_px > 0 else 0.0
                    pullback = (hi_px - cur_px) / hi_px if hi_px > 0 else 0.0
                    scale = 1.25 if code.startswith(("300", "301", "688", "689")) else 1.0
                    sl = min(0.12, float(sp["stop_loss_pct"]) * scale)
                    tp = float(sp["take_profit_pct"]) * scale
                    hold_days = max(1, (pd.to_datetime(active_date) - pd.to_datetime(pos["buy_date"])).days)

                    reason = ""
                    if gain <= -sl:
                        reason = f"硬止损 (-{sl*100:.1f}%)"
                    elif gain >= tp:
                        reason = f"波段止盈 (+{tp*100:.1f}%)"
                    elif peak_gain >= float(sp["trailing_activate_pct"]) * scale and pullback >= float(sp["trailing_drawdown_pct"]):
                        reason = "追踪回撤保盈"
                    elif allow_new_entries and hold_days >= int(sp["min_holding_days"]) and (rinfo["top_pct"] / 100.0) > float(sp["exit_rank_pct"]):
                        reason = f"排名跌出Top{float(sp['exit_rank_pct'])*100:.0f}%"
                    elif allow_new_entries and int(sp["max_holding_days"]) > 0 and hold_days >= int(sp["max_holding_days"]):
                        reason = f"到期轮换 ({hold_days}d)"

                    if reason:
                        exec_px = cur_px * (1.0 - cfg.slippage_pct)
                        sh = int(pos["available_shares"])
                        gross = sh * exec_px
                        fees = self._calc_sell_fees(gross, cfg)
                        net_pnl = (exec_px - entry_px) * sh - float(pos.get("buy_fees", 0.0)) - fees
                        p["cash"] = round(float(p["cash"]) + gross - fees, 2)
                        p["realized_pnl"] = round(float(p["realized_pnl"]) + net_pnl, 2)
                        p["total_fees"] = round(float(p["total_fees"]) + fees, 2)
                        trade = {
                            "action": "SELL", "date": active_date, "code": code, "name": pos.get("name", code),
                            "shares": sh, "price": round(exec_px, 3), "fees": round(fees, 2),
                            "net_pnl": round(net_pnl, 2), "reason": reason,
                        }
                        p["trades"].insert(0, trade)
                        executed.append(trade)
                        if reason.startswith("硬止损"):
                            p.setdefault("sl_cooldown", {})[code] = active_date
                        del p["positions"][code]

                # 2. Compute target regime position cap (MA60 primary, optional MA20) & force-trim in <MA60 bear
                if allow_new_entries:
                    max_pos = int(sp["max_positions"])
                    in_bear_defense = False
                    if sp.get("regime_ma60_enabled", True) and not regime.get("is_bull_ma60", True):
                        max_pos = min(max_pos, int(sp.get("bear_max_positions", 2)))
                        in_bear_defense = True
                    elif sp.get("regime_ma20_enabled", False) and not regime.get("is_bull_ma20", True):
                        max_pos = min(max_pos, int(sp.get("bear_max_positions", 2)))
                        in_bear_defense = True

                    # True bear defense: actively trim weakest-alpha unlocked positions down to max_pos
                    if in_bear_defense and sp.get("bear_force_trim", True) and len(p["positions"]) > max_pos:
                        trim_cands = []
                        for code, pos in p["positions"].items():
                            rinfo = rank_map.get(code)
                            if rinfo is not None and pos.get("available_shares", 0) > 0 and not rinfo.get("is_limit_down"):
                                trim_cands.append((float(rinfo["pred_alpha"]), code))
                        trim_cands.sort()  # weakest predicted alpha first
                        for _, code in trim_cands[: max(0, len(p["positions"]) - max_pos)]:
                            pos = p["positions"][code]
                            rinfo = rank_map[code]
                            cur_px = rinfo["close"]
                            entry_px = float(pos["entry_price"])
                            exec_px = cur_px * (1.0 - cfg.slippage_pct)
                            sh = int(pos["available_shares"])
                            gross = sh * exec_px
                            fees = self._calc_sell_fees(gross, cfg)
                            net_pnl = (exec_px - entry_px) * sh - float(pos.get("buy_fees", 0.0)) - fees
                            p["cash"] = round(float(p["cash"]) + gross - fees, 2)
                            p["realized_pnl"] = round(float(p["realized_pnl"]) + net_pnl, 2)
                            p["total_fees"] = round(float(p["total_fees"]) + fees, 2)
                            trade = {
                                "action": "SELL", "date": active_date, "code": code, "name": pos.get("name", code),
                                "shares": sh, "price": round(exec_px, 3), "fees": round(fees, 2),
                                "net_pnl": round(net_pnl, 2),
                                "reason": f"MA60破位防御减仓至{max_pos}仓 (α={rinfo['pred_alpha']:+.3f})",
                            }
                            p["trades"].insert(0, trade)
                            executed.append(trade)
                            del p["positions"][code]

                    slots = max(0, max_pos - len(p["positions"]))
                    cap_per_stock = float(sp.get("max_per_stock_cash", MAX_PER_STOCK_CASH))
                    sl_cd_days = max(0, int(sp.get("sl_cooldown_days", 5)))
                    sl_cd_map = self._effective_sl_cooldown(p)
                    no_knife_active = bool(in_bear_defense and sp.get("bear_no_knife_enabled", True))
                    no_knife_pct = float(sp.get("bear_no_knife_pct", -5.0))
                    blocked_cd_codes: List[str] = []
                    blocked_nk_codes: List[str] = []

                    for rinfo in rankings:
                        if slots <= 0:
                            break
                        code = rinfo["code"]
                        if code in p["positions"] or rinfo.get("is_limit_up"):
                            continue
                        if (rinfo["top_pct"] / 100.0) > float(sp["entry_top_pct"]):
                            break
                        if rinfo["pred_alpha"] < float(sp["min_entry_alpha"]) or rinfo["pred_prob"] < float(sp["min_entry_prob"]):
                            continue
                        if sl_cd_days > 0 and code in sl_cd_map:
                            td_gap = self._trading_days_since(sl_cd_map[code], active_date, self._trading_dates)
                            if td_gap < sl_cd_days:
                                blocked_cd_codes.append(f"{code}({td_gap}/{sl_cd_days}d)")
                                continue
                        if no_knife_active and float(rinfo.get("pct_change", 0.0)) <= no_knife_pct:
                            blocked_nk_codes.append(f"{code}({float(rinfo.get('pct_change', 0.0)):+.2f}%)")
                            continue
                        exec_px = rinfo["close"] * (1.0 + cfg.slippage_pct)
                        # Equal-slot sizing across remaining empty slots, strictly capped at max_per_stock_cash (¥100k)
                        slot_budget = (float(p["cash"]) / max(1, slots)) * 0.99
                        budget = min(cap_per_stock, slot_budget, float(p["cash"]) * 0.98)
                        buy_sh = (int(budget / exec_px) // cfg.lot_size) * cfg.lot_size
                        if buy_sh < cfg.lot_size:
                            continue
                        gross = buy_sh * exec_px
                        fees = self._calc_buy_fees(gross, cfg)
                        if gross + fees > float(p["cash"]):
                            continue
                        p["cash"] = round(float(p["cash"]) - gross - fees, 2)
                        p["total_fees"] = round(float(p["total_fees"]) + fees, 2)
                        p["positions"][code] = {
                            "code": code, "name": rinfo["name"], "industry": rinfo["industry"],
                            "buy_date": active_date, "entry_price": round(exec_px, 3),
                            "last_price": rinfo["close"], "highest_price": rinfo["close"],
                            "shares": buy_sh, "available_shares": 0, "buy_fees": round(fees, 2),
                            "last_rank": rinfo["rank"], "last_top_pct": rinfo["top_pct"],
                            "last_alpha": rinfo["pred_alpha"], "last_prob": rinfo["pred_prob"],
                        }
                        trade = {
                            "action": "BUY", "date": active_date, "code": code, "name": rinfo["name"],
                            "shares": buy_sh, "price": round(exec_px, 3), "fees": round(fees, 2),
                            "net_pnl": 0.0, "reason": f"Top {rinfo['top_pct']:.1f}% (α={rinfo['pred_alpha']:+.3f})",
                        }
                        p["trades"].insert(0, trade)
                        executed.append(trade)
                        slots -= 1

                    p["last_rebalance_date"] = active_date
                    p["last_guard_skips"] = {
                        "date": active_date,
                        "cooldown_skipped": blocked_cd_codes,
                        "bear_no_knife_skipped": blocked_nk_codes,
                        "bear_no_knife_active": no_knife_active,
                    }

            p["latest_rankings"] = rankings[:150]  # store Top 150 + watchlist
            watch_extra = [r for r in rankings[150:] if r.get("is_watchlist")]
            p["latest_rankings"].extend(watch_extra)
            p["latest_regime"] = regime
            p["latest_scan_meta"] = scan_meta
            p["last_scan_time"] = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
            if allow_trade and not allow_new_entries:
                p["last_hourly_check"] = p["last_scan_time"]
                p["last_hourly_epoch"] = time.time()

            summary = self._build_summary(p)
            eq_now = summary["total_equity"]
            eh = p.get("equity_history") or []
            if not eh or eh[-1]["date"] != active_date:
                eh.append({"date": active_date, "total_equity": eq_now, "cash": round(float(p["cash"]), 2)})
            else:
                eh[-1] = {"date": active_date, "total_equity": eq_now, "cash": round(float(p["cash"]), 2)}
            p["equity_history"] = eh[-300:]
            self.save_portfolio(p)

            if executed:
                lines = [f"- **{t['action']}** `{t['code']}` {t['name']} {t['shares']}股 @ ¥{t['price']:.2f} ({t['reason']})" for t in executed]
                send_wechat_message(f"调仓执行 ({len(executed)}笔)", "\n".join(lines), event_type="TRADE")

            return {"executed": executed, "portfolio": summary}

    def _build_summary(self, p: Dict[str, Any]) -> Dict[str, Any]:
        pos_list = []
        stock_val = 0.0
        for code, pos in p.get("positions", {}).items():
            px = float(pos.get("last_price", pos.get("entry_price", 0.0)))
            sh = int(pos.get("shares", 0))
            mv = px * sh
            cost = float(pos.get("entry_price", 0.0)) * sh
            upnl = mv - cost
            stock_val += mv
            pos_list.append({
                **pos,
                "market_value": round(mv, 2),
                "unrealized_pnl": round(upnl, 2),
                "unrealized_pct": round(upnl / cost * 100.0, 2) if cost > 0 else 0.0,
            })
        cash = float(p.get("cash", INITIAL_CAPITAL))
        total_eq = round(cash + stock_val, 2)
        init = float(p.get("initial_capital", INITIAL_CAPITAL))
        return {
            **p,
            "positions_list": pos_list,
            "stock_value": round(stock_val, 2),
            "total_equity": total_eq,
            "total_return_pct": round((total_eq - init) / init * 100.0, 2) if init > 0 else 0.0,
            "exposure_pct": round(stock_val / total_eq * 100.0, 1) if total_eq > 0 else 0.0,
        }

    def get_status(self) -> Dict[str, Any]:
        return self._build_summary(self.load_portfolio())

    def get_dashboard_bundle(self) -> Dict[str, Any]:
        comp = {}
        if os.path.exists(COMPARISON_FILE):
            try:
                with open(COMPARISON_FILE, "r", encoding="utf-8") as f:
                    comp = json.load(f)
            except Exception:
                pass
        hw_bench = {}
        if os.path.exists(HW_BENCH_FILE):
            try:
                with open(HW_BENCH_FILE, "r", encoding="utf-8") as f:
                    hw_bench = json.load(f)
            except Exception:
                pass
        ds_stats = {}
        for pth in (DATASET_STATS_FILE, UNIVERSE_META_FILE):
            if os.path.exists(pth):
                try:
                    with open(pth, "r", encoding="utf-8") as f:
                        ds_stats[os.path.basename(pth).replace(".json", "")] = json.load(f)
                except Exception:
                    pass
        return {
            "project_title": PROJECT_TITLE,
            "port": SERVER_PORT,
            "portfolio": self.get_status(),
            "hardware": get_hardware_info(),
            "openvino_ir_models": list_exported_ir_models(OV_DIR),
            "hardware_benchmark": hw_bench,
            "model_comparison": comp,
            "dataset_stats": ds_stats,
            "feature_names": FEATURE_NAMES_V2,
        }

    def _compute_benchmark_comparison(
        self,
        start_dt: str,
        report_date: str,
        total_ret_pct: float,
    ) -> List[Dict[str, Any]]:
        """Compare cumulative strategy return against CSI800/CSI300/CSI500 from start_dt close to report_date."""
        if not start_dt:
            return []
        specs = [
            ("000906", "中证800", "sh000906"),
            ("000300", "沪深300", "sh000300"),
            ("000905", "中证500", "sh000905"),
        ]
        cached: Dict[str, pd.DataFrame] = {}
        need_live: List[str] = []
        for code, _, sym in specs:
            pq = os.path.join(INDEX_DIR, f"{code}.parquet")
            if not os.path.exists(pq):
                continue
            try:
                df = pd.read_parquet(pq)
                if df is None or df.empty:
                    continue
                df = df.copy()
                df["ds"] = pd.to_datetime(df["date"]).dt.strftime("%Y-%m-%d")
                df = df.drop_duplicates("ds").sort_values("ds")
                cached[code] = df
                if not (df["ds"] == report_date).any():
                    need_live.append(sym)
            except Exception:
                continue
        live_quotes = fetch_batch_index_quotes(need_live) if need_live else {}
        rows: List[Dict[str, Any]] = []
        for code, label, _ in specs:
            df = cached.get(code)
            if df is None or df.empty:
                continue
            start_sub = df[df["ds"] <= start_dt]
            if start_sub.empty:
                continue
            start_row = start_sub.iloc[-1]
            start_actual_dt = str(start_row["ds"])
            start_close = float(start_row["close"])
            if start_close <= 0:
                continue
            end_sub = df[df["ds"] == report_date]
            src = "baostock"
            if not end_sub.empty:
                end_dt = report_date
                end_close = float(end_sub.iloc[-1]["close"])
            else:
                q = live_quotes.get(code)
                last_pq_dt = str(df.iloc[-1]["ds"])
                if q and float(q.get("close", 0.0)) > 0 and last_pq_dt < str(q.get("date", "")) <= report_date:
                    end_dt = str(q["date"])
                    end_close = float(q["close"])
                    src = "live"
                else:
                    le_sub = df[df["ds"] <= report_date]
                    if le_sub.empty:
                        continue
                    end_dt = str(le_sub.iloc[-1]["ds"])
                    end_close = float(le_sub.iloc[-1]["close"])
                    src = "cache"
            idx_ret_pct = (end_close / start_close - 1.0) * 100.0
            excess_pct = total_ret_pct - idx_ret_pct
            rows.append({
                "code": code,
                "name": label,
                "start_date": start_actual_dt,
                "start_close": start_close,
                "end_date": end_dt,
                "end_close": end_close,
                "index_ret_pct": idx_ret_pct,
                "excess_pct": excess_pct,
                "src": src,
            })
        return rows

    def format_closing_table_markdown(self, s: Dict[str, Any], report_date: str) -> str:
        sp = s.get("strategy_params") or {}
        rg = s.get("latest_regime") or {}
        sm = s.get("latest_scan_meta") or {}
        sync_meta = s.get("last_data_sync_meta") or {}

        init_cap = float(s.get("initial_capital", INITIAL_CAPITAL))
        total_eq = float(s.get("total_equity", init_cap))
        total_mv = float(s.get("stock_value", 0.0))
        cash = float(s.get("cash", init_cap))
        total_pnl = total_eq - init_cap
        total_ret_pct = float(s.get("total_return_pct", 0.0))
        exposure_pct = float(s.get("exposure_pct", 0.0))
        realized_pnl = float(s.get("realized_pnl", 0.0))
        total_fees = float(s.get("total_fees", 0.0))

        model_mode = str(sm.get("model_mode") or sp.get("model_mode") or "ensemble")
        ckpt_mode = str(sm.get("ckpt_mode") or sp.get("ckpt_mode") or "prod_latest")
        models_used = sm.get("models_used") or []
        backends = sm.get("backends") or {}
        backend_names = sorted({str(b.get("backend", "")) for b in backends.values() if b.get("backend")})
        backend_label = " / ".join(backend_names) if backend_names else str(sp.get("infer_device", "NPU"))
        models_label = f" ({' + '.join(models_used)})" if models_used else ""

        max_pos = int(sp.get("max_positions", 10))
        bear_max = int(sp.get("bear_max_positions", 2))
        cap_per_stock = float(sp.get("max_per_stock_cash", MAX_PER_STOCK_CASH))
        ma60_on = bool(sp.get("regime_ma60_enabled", True))
        ma20_on = bool(sp.get("regime_ma20_enabled", False))
        is_bull_ma60 = bool(rg.get("is_bull_ma60", True))
        is_bull_ma20 = bool(rg.get("is_bull_ma20", True))

        eff_max_pos = max_pos
        if ma60_on and not is_bull_ma60:
            eff_max_pos = min(max_pos, bear_max)
        elif ma20_on and not is_bull_ma20:
            eff_max_pos = min(max_pos, bear_max)

        if ma60_on:
            c_close = rg.get("csi800_close")
            c_ma60 = rg.get("csi800_ma60")
            c_bias = float(rg.get("csi800_vs_ma60_pct", 0.0))
            lvl = f"，收盘 {float(c_close):.2f} {'≥' if is_bull_ma60 else '<'} MA60 {float(c_ma60):.2f}" if (c_close is not None and c_ma60 is not None) else ""
            rg_text = (
                f"多头 (CSI800 MA60之上 {c_bias:+.2f}%{lvl} · 允许 {eff_max_pos} 仓)"
                if is_bull_ma60
                else f"防御 (跌破CSI800 MA60 {c_bias:+.2f}%{lvl} · 限仓 {eff_max_pos} 只)"
            )
        elif ma20_on:
            ew_bias = float(rg.get("ew_vs_ma20_pct", 0.0))
            rg_text = (
                f"多头 (MA20之上 {ew_bias:+.2f}% · 允许 {eff_max_pos} 仓)"
                if is_bull_ma20
                else f"防御 (跌破MA20 {ew_bias:+.2f}% · 限仓 {eff_max_pos} 只)"
            )
        else:
            rg_text = f"关闭择时 (全天候允许 {max_pos} 仓)"

        turn_yi = rg.get("mkt_turnover_yi")
        turn_str = f" | 市场成交额 **¥{float(turn_yi):,.1f}亿**" if turn_yi is not None else ""
        idx_date = str(sync_meta.get("csi800_latest_date") or "")
        sync_note = ""
        if idx_date and idx_date < report_date:
            sync_note = f"  \n  *注：`000906` 指数日线截至 `{idx_date}`，待 `17:35+` BaoStock 自动复核补齐*"

        sl_cd_cfg = int(sp.get("sl_cooldown_days", 5))
        nk_on = bool(sp.get("bear_no_knife_enabled", True))
        nk_pct = float(sp.get("bear_no_knife_pct", -5.0))
        trade_dates = sorted({str(t.get("date", ""))[:10] for t in (s.get("trades") or []) if t.get("date")})
        start_dt_str = trade_dates[0] if trade_dates else str(s.get("created_at") or "")[:10]
        run_line = ""
        if start_dt_str:
            eq_dates = sorted({
                str(x.get("date", ""))[:10]
                for x in (s.get("equity_history") or [])
                if start_dt_str <= str(x.get("date", ""))[:10] <= report_date
            })
            if self._trading_dates:
                tds_eff = self._trading_dates if self._trading_dates[-1] >= report_date else (self._trading_dates + [report_date])
                run_td = self._trading_days_since(start_dt_str, report_date, tds_eff) + (1 if report_date >= start_dt_str else 0)
                run_td = max(run_td, len(eq_dates))
            else:
                run_td = len(eq_dates) or (1 if report_date >= start_dt_str else 0)
            try:
                run_cd = max(0, (pd.to_datetime(report_date) - pd.to_datetime(start_dt_str)).days)
                run_cd_str = f" · 自然日 {run_cd} 天"
            except Exception:
                run_cd_str = ""
            reset_dt = str(s.get("created_at") or "")[:10]
            reset_note = f" | 重置于 `{reset_dt}`" if (trade_dates and reset_dt and reset_dt < start_dt_str) else ""
            lbl_start = "交易起始" if trade_dates else "账户重置"
            run_line = f"- **{lbl_start}**: `{start_dt_str}`（第 **{run_td}** 个交易日{run_cd_str}{reset_note}）"
        lines = [
            f"### 🧠 幻方纯数据V2·CSI800 模拟盘闭市汇报（{report_date}）",
            "",
            *([run_line] if run_line else []),
            f"- **模型权重**: `{model_mode} / {ckpt_mode}`{models_label} · `{backend_label}`",
            f"- **全池扫描**: **{int(sm.get('n_scanned', 0))}** 只 | **推理耗时**: `{float(sm.get('total_infer_ms', 0.0)):.2f} ms` | **规则**: 常态 {max_pos} 仓 / 单股上限 ¥{cap_per_stock:,.0f} | 止损冷却 `{sl_cd_cfg}d` · 熊市防飞刀 `{'≤'+str(nk_pct)+'%' if nk_on else '关'}`",
            f"- **大盘均线择时**: {rg_text}{turn_str}{sync_note}",
            f"- **初始总资金**: ¥{init_cap:,.2f} → **当前总资产**: **¥{total_eq:,.2f}**（持仓 ¥{total_mv:,.2f} / {exposure_pct:.1f}% | 现金 ¥{cash:,.2f}）",
            f"- **组合总盈亏**: **{'+' if total_pnl >= 0 else '-'}¥{abs(total_pnl):,.2f} ({total_ret_pct:+.2f}%)** | 已实现 {'+' if realized_pnl >= 0 else '-'}¥{abs(realized_pnl):,.2f} | 累计费用 ¥{total_fees:,.2f}",
            "",
        ]

        bench_rows = self._compute_benchmark_comparison(start_dt_str, report_date, total_ret_pct)
        if bench_rows:
            b_start = bench_rows[0]["start_date"]
            b_end = bench_rows[0]["end_date"]
            src_tags = {r["src"] for r in bench_rows}
            src_note = ""
            if "live" in src_tags:
                src_note = "  \n*注：最新点位来自实时收盘报价（待 `17:35+` BaoStock 复核）*"
            elif b_end < report_date:
                src_note = f"  \n*注：指数日线暂截至 `{b_end}`（待 `17:35+` BaoStock 补齐）*"
            lines += [
                f"#### 📈 大盘基准对比（`{b_start}` → `{b_end}`，策略 **{total_ret_pct:+.2f}%**）",
                "| 指数 | 起始点位 | 最新点位 | 指数涨跌 | 策略超额 |",
                "| :---: | :---: | :---: | :---: | :---: |",
            ]
            for br in bench_rows:
                ex_v = float(br["excess_pct"])
                verdict = "跑赢" if ex_v > 0.005 else ("跑输" if ex_v < -0.005 else "持平")
                lines.append(
                    f"| {br['name']} | {br['start_close']:.2f} | {br['end_close']:.2f} | "
                    f"{br['index_ret_pct']:+.2f}% | {ex_v:+.2f}% ({verdict}) |"
                )
            if src_note:
                lines.append(src_note)
            lines.append("")

        pos_list = sorted(
            s.get("positions_list") or [],
            key=lambda x: (-float(x.get("market_value", 0.0)), str(x.get("code", ""))),
        )
        if pos_list:
            lines += [
                f"#### 📌 当前持仓明细（{len(pos_list)}/{eff_max_pos} 仓）",
                "| 代码 | 名称 | 持股(可卖) | 成本价 | 现价 | 市值(¥) | 浮盈亏 | 全池排名 |",
                "| :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
            ]
            for r in pos_list:
                lines.append(
                    f"| {r['code']} | {r.get('name', r['code'])} | {int(r.get('shares', 0))}({int(r.get('available_shares', 0))}) | "
                    f"¥{float(r.get('entry_price', 0.0)):.2f} | ¥{float(r.get('last_price', 0.0)):.2f} | ¥{float(r.get('market_value', 0.0)):,.0f} | "
                    f"{float(r.get('unrealized_pnl', 0.0)):+,.0f} ({float(r.get('unrealized_pct', 0.0)):+.2f}%) | #{r.get('last_rank', '-')} |"
                )
        else:
            lines.append("- **当前持仓**: 全空仓观望（现金 100%）")

        today_trades = [t for t in (s.get("trades") or []) if str(t.get("date", "")) == report_date]
        if today_trades:
            lines += [
                "",
                f"#### 🧾 今日调仓执行（{len(today_trades)} 笔）",
                "| 方向 | 代码 | 名称 | 股数 | 成交价 | 费用 | 原因 |",
                "| :---: | :---: | :---: | :---: | :---: | :---: | :--- |",
            ]
            for t in today_trades:
                act = str(t.get("action", ""))
                lines.append(
                    f"| {act} | {t.get('code', '')} | {t.get('name', '')} | {int(t.get('shares', 0))} | "
                    f"¥{float(t.get('price', 0.0)):.2f} | ¥{float(t.get('fees', 0.0)):.2f} | {t.get('reason', '')} |"
                )

        top5 = (s.get("latest_rankings") or [])[:5]
        if top5:
            lines += [
                "",
                "#### 🏆 今日全池模型 Top 5 强股",
                "| 排名 | 代码 | 名称 | 收盘价 | 涨跌幅 | 预期Alpha | 跑赢概率 |",
                "| :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
            ]
            for r in top5:
                mark = " ★" if r.get("is_watchlist") else ""
                lines.append(
                    f"| #{r.get('rank', '-')} | {r.get('code', '')} | {r.get('name', '')}{mark} | "
                    f"¥{float(r.get('close', 0.0)):.2f} | {float(r.get('pct_change', 0.0)):+.2f}% | "
                    f"{float(r.get('pred_alpha', 0.0)):+.4f} | {float(r.get('pred_prob', 0.0)):.4f} |"
                )

        top_sec = rg.get("top_sectors") or []
        bot_sec = rg.get("bottom_sectors") or []
        style_diff = rg.get("csi500_minus_csi300_5d_pct")
        if top_sec or bot_sec or style_diff is not None:
            lines += ["", "#### 🧭 市场风格与板块强弱（5日）"]
            if style_diff is not None:
                lines.append(f"- **大小盘风格 (CSI500 − CSI300)**: `{float(style_diff):+.2f}%`")
            if top_sec:
                s_top = "、".join(f"{x['name']} ({float(x['ret_5d_pct']):+.2f}%)" for x in top_sec[:3])
                lines.append(f"- **领涨前 3**: {s_top}")
            if bot_sec:
                bot_sorted = sorted(bot_sec, key=lambda x: float(x.get("ret_5d_pct", 0.0)))[:3]
                s_bot = "、".join(f"{x['name']} ({float(x['ret_5d_pct']):+.2f}%)" for x in bot_sorted)
                lines.append(f"- **领跌后 3**: {s_bot}")

        weights = sm.get("ensemble_weights") or {}
        if backends:
            parts = []
            for m_name, b_info in backends.items():
                w_str = f" (权重 {float(weights[m_name]):.3f})" if m_name in weights else ""
                parts.append(f"`{m_name}` {float(b_info.get('latency_ms', 0.0)):.1f}ms{w_str}")
            lines += [
                "",
                f"- **分模型推理**: {' · '.join(parts)}",
            ]

        return "\n".join(lines)

    def generate_daily_report(self, send_wechat: bool = True) -> Dict[str, Any]:
        s = self.get_status()
        dt = s.get("latest_scan_meta", {}).get("active_date") or datetime.now().strftime("%Y-%m-%d")
        report_md = self.format_closing_table_markdown(s, dt)
        os.makedirs(DATA_DIR, exist_ok=True)
        with open(LATEST_REPORT_MD, "w", encoding="utf-8") as f:
            f.write(report_md + "\n")
        title = f"📊 闭市 {dt}：总资产 ¥{float(s['total_equity']):,.0f} ({float(s['total_return_pct']):+.2f}%)"
        wc = send_wechat_message(title, report_md, event_type="REPORT") if send_wechat else {"sent": False}
        return {"report_md": report_md, "wechat": wc}

    def sync_daily_post_close(self, prefer_baostock_indices: bool = False) -> Dict[str, Any]:
        """Refresh 6 broad market indices (incl. 000906) and active CSI 800 + watchlist daily Parquets."""
        watch_codes = [w["code"] for w in load_watchlist()]
        res = refresh_daily_cache_post_close(
            watchlist_codes=watch_codes,
            prefer_baostock_indices=prefer_baostock_indices,
            repair_gaps_and_exdiv=True,
            verbose=True,
        )
        with self._lock:
            p = self.load_portfolio()
            p["last_data_sync_meta"] = res
            if res.get("is_up_to_date"):
                p["last_data_sync_date"] = res["expected_date"]
            if prefer_baostock_indices and res.get("indices_source", "").startswith("baostock") and res.get("is_up_to_date"):
                p["last_index_settle_date"] = res["expected_date"]
            self.save_portfolio(p)
        return res

    def _load_or_refresh_trade_calendar(self, target_date: str) -> None:
        """Cache official A-share trading calendar from BaoStock under data/cache/trade_calendar.json."""
        if self._trade_cal_range[0] <= target_date <= self._trade_cal_range[1] and self._trade_cal_set:
            return
        if not self._trade_cal_set and os.path.exists(TRADE_CALENDAR_FILE):
            try:
                with open(TRADE_CALENDAR_FILE, "r", encoding="utf-8") as f:
                    obj = json.load(f)
                s_dt = str(obj.get("start_date") or "")
                e_dt = str(obj.get("end_date") or "")
                days = {str(d) for d in (obj.get("trading_days") or [])}
                if s_dt and e_dt and days:
                    self._trade_cal_range = (s_dt, e_dt)
                    self._trade_cal_set = days
                    if s_dt <= target_date <= e_dt:
                        return
            except Exception:
                pass
        if (time.time() - self._trade_cal_last_fetch_ep) < 1800.0:
            return
        try:
            import baostock as bs
            yr = int(target_date[:4])
            s_dt = f"{min(yr, datetime.now().year) - 1}-01-01"
            e_dt = f"{max(yr, datetime.now().year) + 1}-12-31"
            lg = bs.login()
            if lg.error_code != "0":
                self._trade_cal_last_fetch_ep = time.time()
                return
            try:
                rs = bs.query_trade_dates(start_date=s_dt, end_date=e_dt)
                t_days = []
                all_seen = []
                while rs.error_code == "0" and rs.next():
                    row = rs.get_row_data()
                    if len(row) >= 2:
                        all_seen.append(str(row[0]))
                        if row[1] == "1":
                            t_days.append(str(row[0]))
            finally:
                try:
                    bs.logout()
                except Exception:
                    pass
            if t_days and all_seen:
                actual_s = min(all_seen)
                actual_e = max(all_seen)
                self._trade_cal_range = (actual_s, actual_e)
                self._trade_cal_set = set(t_days)
                self._trade_cal_last_fetch_ep = 0.0
                os.makedirs(os.path.dirname(TRADE_CALENDAR_FILE), exist_ok=True)
                with open(TRADE_CALENDAR_FILE, "w", encoding="utf-8") as f:
                    json.dump(
                        {
                            "start_date": actual_s,
                            "end_date": actual_e,
                            "updated_at": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
                            "trading_days": sorted(t_days),
                        },
                        f,
                        ensure_ascii=False,
                    )
            else:
                self._trade_cal_last_fetch_ep = time.time()
        except Exception as e:
            self._trade_cal_last_fetch_ep = time.time()
            print(f"[TradeCalHFV2] refresh failed: {e}", flush=True)

    def is_a_share_trading_day(self, now: Optional[datetime] = None) -> bool:
        now = now or datetime.now()
        if now.weekday() >= 5:
            return False
        ds = now.strftime("%Y-%m-%d")
        self._load_or_refresh_trade_calendar(ds)
        if self._trade_cal_range[0] <= ds <= self._trade_cal_range[1] and self._trade_cal_set:
            return ds in self._trade_cal_set
        return True

    def start_scheduler(self) -> None:
        if self._scheduler_thread and self._scheduler_thread.is_alive():
            return

        def _loop():
            last_sync_attempt_ep = 0.0
            while not self._stop_event.wait(60):
                try:
                    now = datetime.now()
                    if not self.is_a_share_trading_day(now):
                        continue
                    if _is_rebalance_window(now):
                        p = self.load_portfolio()
                        if p.get("last_rebalance_date") != now.strftime("%Y-%m-%d"):
                            self.run_scan(allow_trade=True, allow_new_entries=True, use_live_quotes=True)
                    elif _is_a_share_trading_window(now):
                        p = self.load_portfolio()
                        sp = p.get("strategy_params") or {}
                        if sp.get("hourly_risk_guard", True) and p.get("positions"):
                            last_ep = float(p.get("last_hourly_epoch", 0.0))
                            if (time.time() - last_ep) >= 3600.0:
                                self.run_scan(allow_trade=True, allow_new_entries=False, use_live_quotes=True)
                    elif _is_after_market_close(now):
                        today_str = now.strftime("%Y-%m-%d")
                        hm = now.hour * 60 + now.minute
                        p = self.load_portfolio()

                        # 1. Auto post-close daily cache update (000906 + 5 indices + CSI 800 + watchlist)
                        # Wait until >= 15:08 so closing auction bars settle; retry at most every 30 min on holidays
                        if hm >= (15 * 60 + 8) and p.get("last_data_sync_date") != today_str:
                            if (time.time() - last_sync_attempt_ep) >= 1800.0:
                                last_sync_attempt_ep = time.time()
                                sync_res = self.sync_daily_post_close(prefer_baostock_indices=(hm >= 17 * 60 + 35))
                                if sync_res.get("is_up_to_date"):
                                    self.run_scan(allow_trade=False, allow_new_entries=False, use_live_quotes=False)
                                p = self.load_portfolio()
                        # 2. Optional settled BaoStock index pass after 17:35 (exact official settlement bars)
                        elif hm >= (17 * 60 + 35) and p.get("last_index_settle_date") != today_str:
                            if (time.time() - last_sync_attempt_ep) >= 1800.0:
                                last_sync_attempt_ep = time.time()
                                self.sync_daily_post_close(prefer_baostock_indices=True)
                                self.run_scan(allow_trade=False, allow_new_entries=False, use_live_quotes=False)
                                p = self.load_portfolio()

                        # 3. Daily closing report (runs once per actual trading day; guard against stale active_date)
                        active_dt = str((p.get("latest_scan_meta") or {}).get("active_date") or "")
                        if hm >= (15 * 60 + 10) and p.get("last_report_date") != today_str and active_dt == today_str:
                            self.generate_daily_report(send_wechat=True)
                            p["last_report_date"] = today_str
                            self.save_portfolio(p)
                except Exception as e:
                    print(f"[SchedulerHFV2] {e}", flush=True)

        self._scheduler_thread = threading.Thread(target=_loop, daemon=True, name="hf_v2_scheduler")
        self._scheduler_thread.start()


paper_manager_hfv2 = PaperTradingManagerHFV2()
