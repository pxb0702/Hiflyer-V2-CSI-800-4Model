"""
Flask Web Dashboard for 幻方量化模型训练V2 纯数据CSI800 (highflyer_v2).
Runs on port 5005 (isolated from swing_daily :5000, midfreq_t0 :5002, mean_revert :5003, highflyer_v1 :5004).
"""

import json
import os
import sys

if sys.platform == "win32":
    try:
        sys.stdout.reconfigure(encoding="utf-8")
        sys.stderr.reconfigure(encoding="utf-8")
    except Exception:
        pass

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from flask import Flask, jsonify, render_template, request

from config import MODEL_ARCHS, PROJECT_TITLE, SERVER_HOST, SERVER_PORT
from core.notifier import (
    load_notification_logs,
    load_wechat_config,
    save_wechat_config,
    send_wechat_message,
)
from core.openvino_engine import benchmark_model_inference, export_checkpoint_to_openvino
from core.paper_trader import CKPT_DIR, HW_BENCH_FILE, paper_manager_hfv2
from core.progress import read_progress

app = Flask(
    __name__,
    template_folder=os.path.join(os.path.dirname(__file__), "templates"),
)
paper_manager_hfv2.start_scheduler()


@app.route("/")
def index():
    return render_template("index.html", project_title=PROJECT_TITLE, port=SERVER_PORT)


@app.route("/api/progress", methods=["GET"])
def api_progress():
    return jsonify(read_progress())


@app.route("/api/status", methods=["GET"])
def api_status():
    bundle = paper_manager_hfv2.get_dashboard_bundle()
    bundle["wechat"] = load_wechat_config()
    bundle["notifications"] = load_notification_logs(limit=40)
    return jsonify(bundle)


@app.route("/api/scan", methods=["POST"])
def api_scan():
    body = request.get_json(silent=True) or {}
    use_live = bool(body.get("use_live", True))
    try:
        res = paper_manager_hfv2.run_scan(allow_trade=False, allow_new_entries=False, use_live_quotes=use_live)
        return jsonify(res)
    except Exception as e:
        return jsonify({"error": str(e)}), 400


@app.route("/api/rebalance", methods=["POST"])
def api_rebalance():
    body = request.get_json(silent=True) or {}
    use_live = bool(body.get("use_live", True))
    try:
        res = paper_manager_hfv2.run_scan(allow_trade=True, allow_new_entries=True, use_live_quotes=use_live)
        return jsonify(res)
    except Exception as e:
        return jsonify({"error": str(e)}), 400


@app.route("/api/params", methods=["POST"])
def api_params():
    body = request.get_json(silent=True) or {}
    portfolio = paper_manager_hfv2.update_strategy_params(body)
    return jsonify({"portfolio": portfolio})


@app.route("/api/reset", methods=["POST"])
def api_reset():
    portfolio = paper_manager_hfv2.reset_portfolio()
    return jsonify({"portfolio": portfolio})


@app.route("/api/report", methods=["POST"])
def api_report():
    body = request.get_json(silent=True) or {}
    res = paper_manager_hfv2.generate_daily_report(send_wechat=bool(body.get("send_wechat", True)))
    return jsonify({**res, "notifications": load_notification_logs(limit=40)})


@app.route("/api/sync_daily", methods=["POST"])
def api_sync_daily():
    body = request.get_json(silent=True) or {}
    try:
        res = paper_manager_hfv2.sync_daily_post_close(prefer_baostock_indices=bool(body.get("baostock_indices", False)))
        return jsonify({"sync": res})
    except Exception as e:
        return jsonify({"error": str(e)}), 400


@app.route("/api/hardware/benchmark", methods=["POST"])
def api_hw_benchmark():
    """Run live OpenVINO NPU / GPU / CPU & PyTorch XPU / CPU benchmark for exported IR models."""
    try:
        results = {}
        for m in MODEL_ARCHS:
            ckpt = paper_manager_hfv2._resolve_checkpoint(m, "prod_latest")
            if not ckpt:
                continue
            xml = paper_manager_hfv2._resolve_ir_xml(m, "prod_latest")
            if not xml:
                meta = export_checkpoint_to_openvino(ckpt, m, tag=f"prod_latest_{m}", batch_size=64)
                xml = meta["xml_path"]
            results[m] = benchmark_model_inference(ckpt, m, xml)
        payload = {"benchmarks": results}
        with open(HW_BENCH_FILE, "w", encoding="utf-8") as f:
            json.dump(payload, f, ensure_ascii=False, indent=2)
        return jsonify(payload)
    except Exception as e:
        return jsonify({"error": str(e)}), 400


@app.route("/api/wechat/config", methods=["POST"])
def api_wechat_config():
    body = request.get_json(silent=True) or {}
    return jsonify({"wechat": save_wechat_config(body)})


@app.route("/api/wechat/test", methods=["POST"])
def api_wechat_test():
    res = send_wechat_message(
        "🔔 V2 微信推送测试成功",
        f"来自 **{PROJECT_TITLE} (`http://127.0.0.1:{SERVER_PORT}`)** 的测试消息。\n\n"
        "- 全池：中证 800 + 退市/PIT 历史快照训练\n"
        "- 异构加速：Intel Arc 140T (XPU 训练) + Intel AI Boost (OpenVINO NPU 扫描)",
        event_type="TEST",
    )
    return jsonify({"result": res, "notifications": load_notification_logs(limit=40)})
