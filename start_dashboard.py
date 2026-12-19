"""
Dashboard Launcher for 幻方量化模型训练V2 纯数据CSI800 (highflyer_v2, Port 5005).
Usage: highflyer_v2\\.venv\\Scripts\\python.exe highflyer_v2/start_dashboard.py
"""

import os
import sys

if sys.platform == "win32":
    try:
        sys.stdout.reconfigure(encoding="utf-8")
        sys.stderr.reconfigure(encoding="utf-8")
    except Exception:
        pass

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from config import PROJECT_TITLE, SERVER_HOST, SERVER_PORT
from core.device import get_hardware_info
from web.app import app

if __name__ == "__main__":
    hw = get_hardware_info()
    print("\n" + "=" * 74)
    print(f"  {PROJECT_TITLE} (highflyer_v2 | Port {SERVER_PORT})")
    print(f"  Local URL : http://127.0.0.1:{SERVER_PORT}")
    print(f"  Python    : {hw['python_version']} | PyTorch: {hw['torch_version']} | XPU: {hw['xpu_device_name'] or hw['xpu_available']}")
    print(f"  OpenVINO  : {hw['openvino_version']} | Devices: {hw['openvino_devices']} | NPU: {hw['npu_device_name'] or hw['npu_available']}")
    print("  Pool      : CSI 800 + PIT Snapshots + Delisted | 42 Features | 4-Arch Ensemble")
    print("=" * 74 + "\n")
    app.run(host=SERVER_HOST, port=SERVER_PORT, debug=False)
