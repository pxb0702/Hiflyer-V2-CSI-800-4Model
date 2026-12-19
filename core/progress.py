"""
Real-Time Download & Training Progress Tracker for highflyer_v2 (Port 5005).
Atomically writes `data/live_progress.json` so both CLI tools and the Web Dashboard
(`/api/progress`, polled every 1.5s) display live progress bars, speed, ETA, metrics, and logs.
"""

from datetime import datetime
import json
import os
import threading
import time
from typing import Any, Dict, List, Optional

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_DIR = os.path.join(BASE_DIR, "data")
PROGRESS_FILE = os.path.join(DATA_DIR, "live_progress.json")

_LOCK = threading.Lock()
_LAST_WRITE_TS = 0.0
_LOG_BUFFER: List[str] = []


def _default_state() -> Dict[str, Any]:
    return {
        "active": False,
        "phase": "idle",        # "idle" | "sync" | "train" | "export" | "done" | "error"
        "stage": "",
        "message": "空闲",
        "current": 0,
        "total": 0,
        "pct": 0.0,
        "rate_text": "",
        "elapsed_sec": 0.0,
        "eta_sec": None,
        "eta_text": "-",
        "detail": {},
        "recent_logs": [],
        "updated_at": "",
    }


def _fmt_eta(seconds: Optional[float]) -> str:
    if seconds is None or seconds < 0 or seconds > 86400 * 7:
        return "-"
    s = int(round(seconds))
    if s < 60:
        return f"{s}s"
    if s < 3600:
        return f"{s // 60}m {s % 60:02d}s"
    return f"{s // 3600}h {(s % 3600) // 60:02d}m"


def read_progress() -> Dict[str, Any]:
    if not os.path.exists(PROGRESS_FILE):
        return _default_state()
    try:
        with open(PROGRESS_FILE, "r", encoding="utf-8") as f:
            data = json.load(f)
        if isinstance(data, dict):
            return data
    except Exception:
        pass
    return _default_state()


def update_progress(
    active: bool = True,
    phase: str = "sync",
    stage: str = "",
    message: str = "",
    current: int = 0,
    total: int = 0,
    pct: Optional[float] = None,
    elapsed_sec: float = 0.0,
    rate_text: str = "",
    eta_sec: Optional[float] = None,
    detail: Optional[Dict[str, Any]] = None,
    log_line: Optional[str] = None,
    min_interval_sec: float = 0.0,
    force: bool = False,
) -> None:
    """Thread-safe atomic update to `data/live_progress.json`."""
    global _LAST_WRITE_TS, _LOG_BUFFER
    now_t = time.time()
    with _LOCK:
        if log_line:
            ts = datetime.now().strftime("%H:%M:%S")
            _LOG_BUFFER.append(f"[{ts}] {log_line}")
            if len(_LOG_BUFFER) > 40:
                _LOG_BUFFER = _LOG_BUFFER[-40:]

        if not force and min_interval_sec > 0 and (now_t - _LAST_WRITE_TS) < min_interval_sec:
            return

        if pct is None:
            pct = (float(current) / float(total) * 100.0) if total > 0 else 0.0
        pct = round(max(0.0, min(100.0, pct)), 1)

        if eta_sec is None and elapsed_sec > 1.0 and 0 < current < total:
            rate = current / elapsed_sec
            if rate > 0:
                eta_sec = (total - current) / rate

        payload = {
            "active": active,
            "phase": phase,
            "stage": stage,
            "message": message,
            "current": int(current),
            "total": int(total),
            "pct": pct,
            "rate_text": rate_text,
            "elapsed_sec": round(elapsed_sec, 1),
            "eta_sec": round(eta_sec, 1) if eta_sec is not None else None,
            "eta_text": _fmt_eta(eta_sec),
            "detail": detail or {},
            "recent_logs": list(_LOG_BUFFER[-25:]),
            "updated_at": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        }

        os.makedirs(DATA_DIR, exist_ok=True)
        tmp_path = PROGRESS_FILE + ".tmp"
        try:
            with open(tmp_path, "w", encoding="utf-8") as f:
                json.dump(payload, f, ensure_ascii=False, indent=2)
            os.replace(tmp_path, PROGRESS_FILE)
            _LAST_WRITE_TS = now_t
        except Exception:
            pass


def reset_progress_logs() -> None:
    global _LOG_BUFFER
    with _LOCK:
        _LOG_BUFFER = []
