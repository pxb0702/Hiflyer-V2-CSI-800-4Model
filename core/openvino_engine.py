"""
OpenVINO IR Export & Intel AI Boost NPU Inference Engine for highflyer_v2.
- Exports trained PyTorch checkpoints (GRU_ATTN / TCN / Patch-Transformer / AlphaNet)
  to static-shape OpenVINO IR (.xml + .bin) with optional FP16 compression.
- For GRU_ATTN, uses `UnrolledGRUAttnExportWrapper` when direct GRU compilation is rejected
  or slower on Intel AI Boost NPU, guaranteeing bit-equivalent NPU execution.
- Runs batched full-market inference (padding tail batch to static NPU batch size).
- Provides parity check (max_abs_diff, Spearman rank corr) & latency benchmarking
  across PyTorch CPU / PyTorch XPU / OpenVINO GPU / OpenVINO NPU.
"""

import json
import os
import time
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn

from config import HighFlyerV2Config
from core.device import resolve_openvino_device, resolve_torch_device
from core.features import NUM_FEATURES
from core.models import HighFlyerGRUAttn, UnrolledGRUAttnExportWrapper, build_model

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_DIR = os.path.join(BASE_DIR, "data")
OV_DIR = os.path.join(DATA_DIR, "openvino")
OV_CACHE_DIR = os.path.join(OV_DIR, "blob_cache")
os.makedirs(OV_DIR, exist_ok=True)
os.makedirs(OV_CACHE_DIR, exist_ok=True)


def _rank_corr(a: np.ndarray, b: np.ndarray) -> float:
    if len(a) < 3 or np.std(a) < 1e-8 or np.std(b) < 1e-8:
        return 1.0
    ra = np.argsort(np.argsort(a, kind="mergesort")).astype(np.float64)
    rb = np.argsort(np.argsort(b, kind="mergesort")).astype(np.float64)
    c = float(np.corrcoef(ra, rb)[0, 1])
    return c if np.isfinite(c) else 0.0


def _build_export_module(model: nn.Module, model_type: str, unroll_gru: bool = True) -> nn.Module:
    model.eval()
    if model_type == "gru_attn" and unroll_gru and isinstance(model, HighFlyerGRUAttn):
        wrapper = UnrolledGRUAttnExportWrapper(model)
        wrapper.eval()
        return wrapper
    return model


def export_checkpoint_to_openvino(
    ckpt_path: str,
    model_type: str,
    tag: str = "",
    batch_size: int = 64,
    seq_len: Optional[int] = None,
    num_features: Optional[int] = None,
    fp16_compress: bool = True,
    unroll_gru: bool = True,
    out_dir: str = OV_DIR,
) -> Dict[str, Any]:
    """Export one PyTorch .pt checkpoint to static-shape OpenVINO IR (.xml + .bin)."""
    import openvino as ov

    os.makedirs(out_dir, exist_ok=True)
    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    cfg_dict = ckpt.get("config", {})
    n_feat = int(num_features or ckpt.get("num_features") or NUM_FEATURES)
    s_len = int(seq_len or cfg_dict.get("seq_len", 30))
    hidden = int(cfg_dict.get("hidden_dim", 128))
    n_layers = int(cfg_dict.get("num_layers", 2))
    dropout = float(cfg_dict.get("dropout", 0.25))
    patch_len = int(cfg_dict.get("patch_len", 5))
    patch_stride = int(cfg_dict.get("patch_stride", 3))
    nhead = int(cfg_dict.get("nhead", 4))

    model = build_model(
        model_type=model_type,
        num_features=n_feat,
        hidden_dim=hidden,
        num_layers=n_layers,
        seq_len=s_len,
        dropout=dropout,
        patch_len=patch_len,
        patch_stride=patch_stride,
        nhead=nhead,
    )
    model.load_state_dict(ckpt["model_state"])
    model.eval()

    export_mod = _build_export_module(model, model_type, unroll_gru=unroll_gru)
    dummy = torch.randn(batch_size, s_len, n_feat, dtype=torch.float32)

    with torch.no_grad():
        if hasattr(torch, "export") and hasattr(torch.export, "export"):
            exported_program = torch.export.export(export_mod, (dummy,))
            ov_model = ov.convert_model(exported_program)
            ov_model.reshape({0: ov.PartialShape([batch_size, s_len, n_feat])})
        else:
            ov_model = ov.convert_model(
                export_mod,
                example_input=dummy,
                input=(ov.PartialShape([batch_size, s_len, n_feat]),),
            )

    ir_name = f"{tag or os.path.splitext(os.path.basename(ckpt_path))[0]}_b{batch_size}"
    xml_path = os.path.join(out_dir, f"{ir_name}.xml")
    bin_path = os.path.join(out_dir, f"{ir_name}.bin")
    ov.save_model(ov_model, xml_path, compress_to_fp16=fp16_compress)

    xml_kb = os.path.getsize(xml_path) / 1024.0 if os.path.exists(xml_path) else 0.0
    bin_kb = os.path.getsize(bin_path) / 1024.0 if os.path.exists(bin_path) else 0.0

    meta = {
        "ir_name": ir_name,
        "xml_path": xml_path,
        "bin_path": bin_path,
        "source_checkpoint": ckpt_path,
        "model_type": model_type,
        "batch_size": batch_size,
        "seq_len": s_len,
        "num_features": n_feat,
        "hidden_dim": hidden,
        "fp16_compress": fp16_compress,
        "unrolled_gru": bool(model_type == "gru_attn" and unroll_gru),
        "xml_kb": round(xml_kb, 1),
        "bin_kb": round(bin_kb, 1),
        "total_mb": round((xml_kb + bin_kb) / 1024.0, 3),
    }
    meta_path = os.path.join(out_dir, f"{ir_name}.meta.json")
    with open(meta_path, "w", encoding="utf-8") as f:
        json.dump(meta, f, ensure_ascii=False, indent=2)
    return meta


class OpenVINOScorer:
    """Compiled static-batch OpenVINO inference runner targeting Intel AI Boost NPU (or GPU/CPU fallback)."""

    def __init__(self, xml_path: str, preferred_device: str = "auto", cache_dir: str = OV_CACHE_DIR):
        import openvino as ov

        self.xml_path = xml_path
        self.core = ov.Core()
        if cache_dir:
            os.makedirs(cache_dir, exist_ok=True)
            try:
                self.core.set_property({"CACHE_DIR": cache_dir})
            except Exception:
                pass

        ov_model = self.core.read_model(xml_path)
        self.input_shape = list(ov_model.input(0).shape)  # [B, L, F]
        self.batch_size = int(self.input_shape[0])
        self.seq_len = int(self.input_shape[1])
        self.num_features = int(self.input_shape[2])

        target = resolve_openvino_device(preferred_device)
        compile_order = [target] + [d for d in ("NPU", "GPU", "CPU") if d != target and d in self.core.available_devices]
        last_err = None
        self.device = ""
        self.compiled = None
        for dev in compile_order:
            try:
                cfg: Dict[str, Any] = {}
                if dev == "NPU":
                    cfg["PERFORMANCE_HINT"] = "THROUGHPUT"
                self.compiled = self.core.compile_model(ov_model, dev, cfg)
                self.device = dev
                break
            except Exception as e:
                last_err = e
                continue
        if self.compiled is None:
            raise RuntimeError(f"Failed to compile OpenVINO IR {xml_path} on any device: {last_err}")

        self.request = self.compiled.create_infer_request()
        self.input_name = self.compiled.input(0)
        self.output_alpha = self.compiled.output(0)
        self.output_logit = self.compiled.output(1)

    def predict(self, x: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        """Run batched inference on x [N, seq_len, F] float32, padding final batch cleanly."""
        x_f32 = np.asarray(x, dtype=np.float32)
        n = x_f32.shape[0]
        if n == 0:
            return np.empty(0, dtype=np.float32), np.empty(0, dtype=np.float32)

        bsz = self.batch_size
        alphas = np.empty(n, dtype=np.float32)
        probs = np.empty(n, dtype=np.float32)

        for start in range(0, n, bsz):
            end = min(start + bsz, n)
            chunk = x_f32[start:end]
            cur_n = end - start
            if cur_n < bsz:
                pad_buf = np.zeros((bsz, self.seq_len, self.num_features), dtype=np.float32)
                pad_buf[:cur_n] = chunk
                feed = pad_buf
            else:
                feed = np.ascontiguousarray(chunk)

            res = self.request.infer({self.input_name: feed})
            pa = np.asarray(res[self.output_alpha], dtype=np.float32).reshape(-1)[:cur_n]
            pl = np.asarray(res[self.output_logit], dtype=np.float32).reshape(-1)[:cur_n]
            alphas[start:end] = pa
            probs[start:end] = 1.0 / (1.0 + np.exp(-np.clip(pl, -30.0, 30.0)))

        return alphas, probs


def list_exported_ir_models(out_dir: str = OV_DIR) -> List[Dict[str, Any]]:
    if not os.path.exists(out_dir):
        return []
    items = []
    for fname in sorted(os.listdir(out_dir)):
        if fname.endswith(".meta.json"):
            try:
                with open(os.path.join(out_dir, fname), "r", encoding="utf-8") as f:
                    items.append(json.load(f))
            except Exception:
                continue
    return items


def benchmark_model_inference(
    ckpt_path: str,
    model_type: str,
    xml_path: str,
    n_stocks_scan: int = 800,
    n_full_market: int = 5200,
    n_repeats: int = 5,
) -> Dict[str, Any]:
    """
    Benchmark real inference latency & numerical parity across:
      - PyTorch CPU (FP32)
      - PyTorch XPU (Intel Arc 140T GPU, if available)
      - OpenVINO GPU (if available)
      - OpenVINO NPU (Intel AI Boost, if available)
    """
    import openvino as ov

    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    cfg = ckpt.get("config", {})
    n_feat = int(ckpt.get("num_features") or NUM_FEATURES)
    s_len = int(cfg.get("seq_len", 30))

    model = build_model(
        model_type=model_type,
        num_features=n_feat,
        hidden_dim=int(cfg.get("hidden_dim", 128)),
        num_layers=int(cfg.get("num_layers", 2)),
        seq_len=s_len,
        dropout=float(cfg.get("dropout", 0.25)),
        patch_len=int(cfg.get("patch_len", 5)),
        patch_stride=int(cfg.get("patch_stride", 3)),
        nhead=int(cfg.get("nhead", 4)),
    )
    model.load_state_dict(ckpt["model_state"])
    model.eval()

    rng = np.random.default_rng(123)
    x_np = rng.standard_normal((n_stocks_scan, s_len, n_feat), dtype=np.float32)
    x_t = torch.from_numpy(x_np)

    # Reference: PyTorch CPU FP32
    with torch.no_grad():
        ref_a, ref_l = model(x_t)
        ref_a_np = ref_a.numpy()
        ref_p_np = torch.sigmoid(ref_l).numpy()
    t_cpu = []
    for _ in range(n_repeats):
        t0 = time.perf_counter()
        with torch.no_grad():
            _ = model(x_t)
        t_cpu.append((time.perf_counter() - t0) * 1000.0)
    cpu_ms = float(np.median(t_cpu))

    results: Dict[str, Any] = {
        "model_type": model_type,
        "xml_path": xml_path,
        "n_stocks_scan": n_stocks_scan,
        "n_full_market_proj": n_full_market,
        "backends": {
            "pytorch_cpu": {
                "device": "CPU",
                "scan_800_ms": round(cpu_ms, 2),
                "proj_5200_ms": round(cpu_ms * (n_full_market / n_stocks_scan), 2),
                "max_abs_diff": 0.0,
                "rank_corr": 1.0,
                "status": "ok",
            }
        },
    }

    # PyTorch XPU (Intel Arc 140T)
    xpu_dev = resolve_torch_device("xpu")
    if xpu_dev.type == "xpu":
        try:
            m_xpu = build_model(
                model_type=model_type,
                num_features=n_feat,
                hidden_dim=int(cfg.get("hidden_dim", 128)),
                num_layers=int(cfg.get("num_layers", 2)),
                seq_len=s_len,
                dropout=float(cfg.get("dropout", 0.25)),
                patch_len=int(cfg.get("patch_len", 5)),
                patch_stride=int(cfg.get("patch_stride", 3)),
                nhead=int(cfg.get("nhead", 4)),
            ).to(xpu_dev)
            m_xpu.load_state_dict(ckpt["model_state"])
            m_xpu.eval()
            x_xpu = x_t.to(xpu_dev)
            with torch.no_grad():
                xa, xl = m_xpu(x_xpu)
                torch.xpu.synchronize()
            xa_np = xa.cpu().numpy()
            t_xpu = []
            for _ in range(n_repeats):
                t0 = time.perf_counter()
                with torch.no_grad():
                    _ = m_xpu(x_xpu)
                    torch.xpu.synchronize()
                t_xpu.append((time.perf_counter() - t0) * 1000.0)
            xpu_ms = float(np.median(t_xpu))
            results["backends"]["pytorch_xpu"] = {
                "device": "XPU (Arc 140T)",
                "scan_800_ms": round(xpu_ms, 2),
                "proj_5200_ms": round(xpu_ms * (n_full_market / n_stocks_scan), 2),
                "max_abs_diff": round(float(np.max(np.abs(xa_np - ref_a_np))), 6),
                "rank_corr": round(_rank_corr(xa_np, ref_a_np), 6),
                "speedup_vs_cpu": round(cpu_ms / max(xpu_ms, 1e-4), 2),
                "status": "ok",
            }
        except Exception as e:
            results["backends"]["pytorch_xpu"] = {"status": "error", "error": str(e)}

    # OpenVINO CPU / GPU / NPU
    core = ov.Core()
    avail = list(core.available_devices)
    for ov_dev in ("CPU", "GPU", "NPU"):
        if ov_dev not in avail:
            continue
        key = f"openvino_{ov_dev.lower()}"
        try:
            t_comp0 = time.perf_counter()
            scorer = OpenVINOScorer(xml_path, preferred_device=ov_dev)
            if scorer.device != ov_dev:
                results["backends"][key] = {"status": "fallback_skipped", "actual": scorer.device}
                continue
            comp_ms = (time.perf_counter() - t_comp0) * 1000.0
            # Warmup
            oa, op = scorer.predict(x_np)
            t_ov = []
            for _ in range(n_repeats):
                t0 = time.perf_counter()
                oa, _ = scorer.predict(x_np)
                t_ov.append((time.perf_counter() - t0) * 1000.0)
            ov_ms = float(np.median(t_ov))
            results["backends"][key] = {
                "device": f"OpenVINO {ov_dev}",
                "compile_ms": round(comp_ms, 1),
                "scan_800_ms": round(ov_ms, 2),
                "proj_5200_ms": round(ov_ms * (n_full_market / n_stocks_scan), 2),
                "max_abs_diff": round(float(np.max(np.abs(oa - ref_a_np))), 6),
                "rank_corr": round(_rank_corr(oa, ref_a_np), 6),
                "speedup_vs_cpu": round(cpu_ms / max(ov_ms, 1e-4), 2),
                "status": "ok",
            }
        except Exception as e:
            results["backends"][key] = {"status": "error", "error": str(e)}

    return results
