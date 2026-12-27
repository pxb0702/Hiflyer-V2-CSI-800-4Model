"""
WeChat Notification Module for 幻方量化模型训练V2 纯数据CSI800 (highflyer_v2, Port 5005).
Supports ServerChan, PushPlus, and WeCom Group Bot Webhook.
Auto-seeds initial config from highflyer_v1 / mean_revert / swing_daily / midfreq_t0 if available.
"""

from datetime import datetime
import json
import os
from typing import Any, Dict, List
import urllib.parse
import urllib.request

from core.wechat_desktop import format_markdown_for_wechat_text, send_desktop_wechat_message

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
PARENT_DIR = os.path.dirname(BASE_DIR)
DATA_DIR = os.path.join(BASE_DIR, "data")
CONFIG_FILE = os.path.join(DATA_DIR, "paper_config.json")
LOG_FILE = os.path.join(DATA_DIR, "notification_logs.json")

SEED_CONFIG_FILES = [
    os.path.join(PARENT_DIR, "highflyer_v1", "data", "paper_config.json"),
    os.path.join(PARENT_DIR, "mean_revert", "data", "paper_config.json"),
    os.path.join(PARENT_DIR, "swing_daily", "data", "paper_config.json"),
    os.path.join(PARENT_DIR, "midfreq_t0", "data", "paper_config.json"),
]

DEFAULT_WECHAT_CONFIG = {
    "provider": "serverchan",
    "serverchan_key": "",
    "pushplus_token": "",
    "wecom_webhook": "",
    "enabled": True,
    "desktop_recipients": [],
}


def _resolve_active_model_tag() -> str:
    ckpt_mode = "ensemble"
    portfolio_file = os.path.join(DATA_DIR, "paper_portfolio.json")
    if os.path.exists(portfolio_file):
        try:
            with open(portfolio_file, "r", encoding="utf-8") as f:
                p = json.load(f)
            sp = p.get("strategy_params") or {}
            model_sel = str(sp.get("model_mode") or "ensemble")
            ckpt_sel = str(sp.get("ckpt_mode") or "prod_latest")
            ckpt_mode = f"{model_sel}/{ckpt_sel}"
        except Exception:
            pass
    return ckpt_mode


def _build_message_prefix() -> str:
    return f"[幻方纯数据V2·CSI800+{_resolve_active_model_tag()}]"


def load_wechat_config() -> Dict[str, Any]:
    os.makedirs(DATA_DIR, exist_ok=True)
    cfg = dict(DEFAULT_WECHAT_CONFIG)
    if not os.path.exists(CONFIG_FILE):
        for seed_path in SEED_CONFIG_FILES:
            if os.path.exists(seed_path):
                try:
                    with open(seed_path, "r", encoding="utf-8") as f:
                        seed_cfg = json.load(f)
                    if isinstance(seed_cfg, dict):
                        cfg.update(seed_cfg)
                        with open(CONFIG_FILE, "w", encoding="utf-8") as out:
                            json.dump(cfg, out, ensure_ascii=False, indent=2)
                        return cfg
                except Exception:
                    pass

    if os.path.exists(CONFIG_FILE):
        try:
            with open(CONFIG_FILE, "r", encoding="utf-8") as f:
                saved = json.load(f)
            if isinstance(saved, dict):
                cfg.update(saved)
        except Exception as e:
            print(f"[NotifierHFV2] Error reading {CONFIG_FILE}: {e}")
    return cfg


def save_wechat_config(updates: Dict[str, Any]) -> Dict[str, Any]:
    cfg = load_wechat_config()
    for k in ("provider", "serverchan_key", "pushplus_token", "wecom_webhook", "enabled", "desktop_recipients"):
        if k in updates:
            val = updates[k]
            cfg[k] = val.strip() if isinstance(val, str) else val
    os.makedirs(DATA_DIR, exist_ok=True)
    with open(CONFIG_FILE, "w", encoding="utf-8") as f:
        json.dump(cfg, f, ensure_ascii=False, indent=2)
    return cfg


def load_notification_logs(limit: int = 50) -> List[Dict[str, Any]]:
    if not os.path.exists(LOG_FILE):
        return []
    try:
        with open(LOG_FILE, "r", encoding="utf-8") as f:
            logs = json.load(f)
        if isinstance(logs, list):
            return logs[:limit]
    except Exception:
        pass
    return []


def _append_log(entry: Dict[str, Any]) -> None:
    logs = load_notification_logs(limit=200)
    logs.insert(0, entry)
    os.makedirs(DATA_DIR, exist_ok=True)
    with open(LOG_FILE, "w", encoding="utf-8") as f:
        json.dump(logs[:200], f, ensure_ascii=False, indent=2)


def send_wechat_message(title: str, content_md: str, event_type: str = "INFO") -> Dict[str, Any]:
    cfg = load_wechat_config()
    prefix = _build_message_prefix()
    full_title = title if title.startswith("[幻方纯数据V2") else f"{prefix} {title}"
    now_str = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    provider = str(cfg.get("provider") or "serverchan").lower()

    result = {
        "time": now_str,
        "event_type": event_type,
        "title": full_title,
        "content_preview": content_md[:240],
        "provider": provider,
        "sent": False,
        "detail": "",
    }

    if not cfg.get("enabled", True):
        result["detail"] = "WeChat notifications disabled in config"
        _append_log(result)
        return result

    try:
        if provider == "serverchan":
            key = str(cfg.get("serverchan_key") or "").strip()
            if not key:
                result["detail"] = "ServerChan SendKey 未配置"
                _append_log(result)
                return result
            if key.startswith("sctp"):
                uid = key.split("t")[1] if "t" in key else ""
                url = f"https://{uid}.push.ft07.com/send/{key}.send"
            else:
                url = f"https://sctapi.ftqq.com/{key}.send"
            data = urllib.parse.urlencode({"title": full_title, "desp": content_md}).encode("utf-8")
            req = urllib.request.Request(url, data=data, method="POST")
            with urllib.request.urlopen(req, timeout=10) as resp:
                body = resp.read().decode("utf-8", errors="ignore")
            result["sent"] = True
            result["detail"] = f"OK: {body[:120]}"

        elif provider == "pushplus":
            token = str(cfg.get("pushplus_token") or "").strip()
            if not token:
                result["detail"] = "PushPlus Token 未配置"
                _append_log(result)
                return result
            url = "https://www.pushplus.plus/send"
            payload = json.dumps({
                "token": token,
                "title": full_title,
                "content": content_md,
                "template": "markdown",
            }).encode("utf-8")
            req = urllib.request.Request(
                url, data=payload, headers={"Content-Type": "application/json"}, method="POST"
            )
            with urllib.request.urlopen(req, timeout=10) as resp:
                body = resp.read().decode("utf-8", errors="ignore")
            result["sent"] = True
            result["detail"] = f"OK: {body[:120]}"

        elif provider == "wecom":
            webhook = str(cfg.get("wecom_webhook") or "").strip()
            if not webhook:
                result["detail"] = "WeCom Webhook 未配置"
                _append_log(result)
                return result
            payload = json.dumps({
                "msgtype": "markdown",
                "markdown": {"content": f"### {full_title}\n\n{content_md}"},
            }).encode("utf-8")
            req = urllib.request.Request(
                webhook, data=payload, headers={"Content-Type": "application/json"}, method="POST"
            )
            with urllib.request.urlopen(req, timeout=10) as resp:
                body = resp.read().decode("utf-8", errors="ignore")
            result["sent"] = True
            result["detail"] = f"OK: {body[:120]}"
        else:
            result["detail"] = f"Unsupported provider: {provider}"
    except Exception as e:
        result["detail"] = f"Send failed: {e}"

    _append_log(result)

    # Optional local Windows WeChat desktop forwarding (e.g., trade alerts & closing reports)
    desktop_results = []
    ev_upper = str(event_type or "INFO").upper()
    plain_text = ""
    for rec in (cfg.get("desktop_recipients") or []):
        if not isinstance(rec, dict) or not rec.get("enabled", True):
            continue
        r_name = str(rec.get("name") or "").strip()
        if not r_name:
            continue
        allowed = [str(x).upper() for x in (rec.get("events") or ["TRADE", "REPORT"])]
        if ev_upper not in allowed:
            continue
        if not plain_text:
            plain_text = format_markdown_for_wechat_text(full_title, content_md)
        d_res = send_desktop_wechat_message(r_name, plain_text)
        d_entry = {
            "time": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
            "event_type": event_type,
            "title": f"{full_title} -> {r_name}",
            "content_preview": plain_text[:240],
            "provider": "wechat_desktop",
            "recipient": r_name,
            "sent": bool(d_res.get("sent")),
            "detail": str(d_res.get("detail", "")),
        }
        _append_log(d_entry)
        desktop_results.append(d_entry)
    if desktop_results:
        result["desktop_results"] = desktop_results

    return result
