"""
Heterogeneous Hardware Detection & Device Management for highflyer_v2.
Supports:
- Training: Intel Arc 140T GPU via PyTorch XPU (`xpu`) with automatic bf16 capability check,
  cleanly falling back to `cpu` if unavailable.
- Inference: OpenVINO runtime device enumeration (`NPU` = Intel AI Boost, `GPU`, `CPU`).
"""

import platform
import sys
from typing import Any, Dict, List
import torch


def resolve_torch_device(preferred: str = "auto") -> torch.device:
    pref = str(preferred or "auto").lower().strip()
    if pref == "cpu":
        return torch.device("cpu")
    if pref in ("auto", "xpu"):
        if hasattr(torch, "xpu") and torch.xpu.is_available():
            return torch.device("xpu")
        if pref == "xpu":
            print("[Device] Requested XPU but torch.xpu.is_available() is False; falling back to CPU.", flush=True)
    if pref in ("auto", "cuda") and torch.cuda.is_available():
        return torch.device("cuda")
    return torch.device("cpu")


def supports_bf16_amp(device: torch.device) -> bool:
    if device.type == "xpu":
        try:
            _ = torch.zeros(4, device=device, dtype=torch.bfloat16) + 1
            return True
        except Exception:
            return False
    if device.type == "cuda":
        return bool(torch.cuda.is_bf16_supported())
    return False


def get_openvino_devices() -> List[str]:
    try:
        import openvino as ov
        core = ov.Core()
        return list(core.available_devices)
    except Exception:
        return []


def resolve_openvino_device(preferred: str = "auto") -> str:
    available = get_openvino_devices()
    pref = str(preferred or "auto").upper().strip()
    if pref != "AUTO" and pref in available:
        return pref
    for cand in ("NPU", "GPU", "CPU"):
        if cand in available:
            return cand
    return "CPU"


def get_hardware_info() -> Dict[str, Any]:
    info: Dict[str, Any] = {
        "python_version": sys.version.split()[0],
        "platform": platform.platform(),
        "torch_version": torch.__version__,
        "xpu_available": False,
        "xpu_device_name": "",
        "xpu_memory_gb": 0.0,
        "openvino_version": "",
        "openvino_devices": [],
        "openvino_device_names": {},
        "npu_available": False,
        "npu_device_name": "",
    }
    if hasattr(torch, "xpu") and torch.xpu.is_available():
        info["xpu_available"] = True
        try:
            props = torch.xpu.get_device_properties(0)
            info["xpu_device_name"] = getattr(props, "name", "Intel XPU")
            total_mem = getattr(props, "total_memory", 0)
            info["xpu_memory_gb"] = round(total_mem / (1024 ** 3), 2)
        except Exception as e:
            info["xpu_device_name"] = f"Intel XPU ({e})"

    try:
        import openvino as ov
        info["openvino_version"] = ov.__version__
        core = ov.Core()
        devs = list(core.available_devices)
        info["openvino_devices"] = devs
        dev_names = {}
        for d in devs:
            try:
                dev_names[d] = str(core.get_property(d, "FULL_DEVICE_NAME"))
            except Exception:
                dev_names[d] = d
        info["openvino_device_names"] = dev_names
        if "NPU" in devs:
            info["npu_available"] = True
            info["npu_device_name"] = dev_names.get("NPU", "Intel AI Boost")
    except Exception:
        pass

    return info
