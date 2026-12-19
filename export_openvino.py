"""
OpenVINO IR Export & Heterogeneous Hardware Benchmark CLI (highflyer_v2).
Exports trained PyTorch checkpoints (GRU_ATTN / TCN / Patch-Transformer / AlphaNet)
to static-shape OpenVINO IR (.xml + .bin, FP16 compressed) and benchmarks:
  - PyTorch CPU (FP32)
  - PyTorch XPU (Intel Arc 140T GPU 16GB)
  - OpenVINO CPU
  - OpenVINO GPU
  - OpenVINO NPU (Intel AI Boost)

Usage:
  highflyer_v2\\.venv\\Scripts\\python.exe highflyer_v2/export_openvino.py --ckpt prod_latest
  highflyer_v2\\.venv\\Scripts\\python.exe highflyer_v2/export_openvino.py --ckpt fold3_2025_2026 --batch 64
"""

import argparse
import json
import os
import sys

if sys.platform == "win32":
    try:
        sys.stdout.reconfigure(encoding="utf-8")
        sys.stderr.reconfigure(encoding="utf-8")
    except Exception:
        pass

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, BASE_DIR)

from rich.console import Console
from rich.table import Table

from config import MODEL_ARCHS
from core.device import get_hardware_info
from core.openvino_engine import (
    OV_DIR,
    benchmark_model_inference,
    export_checkpoint_to_openvino,
)
from core.paper_trader import CKPT_DIR, HW_BENCH_FILE


def _find_ckpt(model_type: str, pref: str) -> str:
    for prefix in (pref, "prod_latest", "fold3_2025_2026", "fold2_2023_2024", "fold1_2021_2022"):
        p = os.path.join(CKPT_DIR, f"{prefix}_{model_type}.pt")
        if os.path.exists(p):
            return p
    return ""


def main():
    parser = argparse.ArgumentParser(description="Export checkpoints to OpenVINO IR & benchmark NPU/GPU/CPU")
    parser.add_argument("--models", type=str, default="all")
    parser.add_argument("--ckpt", type=str, default="prod_latest")
    parser.add_argument("--batch", type=int, default=64)
    parser.add_argument("--fp32", action="store_true", help="Disable FP16 weight compression")
    parser.add_argument("--no_bench", action="store_true")
    parser.add_argument("--n_stocks", type=int, default=800)
    args = parser.parse_args()

    console = Console()
    hw = get_hardware_info()
    console.print(f"[cyan]Hardware[/cyan]: Python {hw['python_version']} | Torch {hw['torch_version']} | OpenVINO {hw['openvino_version']} | Devices={hw['openvino_devices']}")

    models = MODEL_ARCHS if args.models.lower() == "all" else [m.strip().lower() for m in args.models.split(",")]
    exported = {}
    benchmarks = {}

    for m in models:
        ckpt_p = _find_ckpt(m, args.ckpt)
        if not ckpt_p:
            console.print(f"[yellow]Skipping {m}: no checkpoint found in {CKPT_DIR}[/yellow]")
            continue
        tag = os.path.splitext(os.path.basename(ckpt_p))[0]
        console.print(f"\n[bold yellow]Exporting {tag} -> OpenVINO IR (batch={args.batch}, fp16={not args.fp32})...[/bold yellow]")
        meta = export_checkpoint_to_openvino(
            ckpt_path=ckpt_p,
            model_type=m,
            tag=tag,
            batch_size=args.batch,
            fp16_compress=not args.fp32,
            unroll_gru=True,
            out_dir=OV_DIR,
        )
        exported[m] = meta
        console.print(f"  Saved [green]{meta['xml_path']}[/green] ({meta['total_mb']} MB)")

        if not args.no_bench:
            console.print(f"  Benchmarking {m} across CPU / XPU / OV-GPU / OV-NPU ({args.n_stocks} stocks)...")
            b = benchmark_model_inference(ckpt_p, m, meta["xml_path"], n_stocks_scan=args.n_stocks)
            benchmarks[m] = b

    if benchmarks:
        tbl = Table(title="Heterogeneous Inference Benchmark (800-Stock CSI 800 Scan & 5,200-Stock Full-Market Projection)", header_style="bold cyan")
        for col in ("Model", "Backend", "800-Scan(ms)", "5200-Proj(ms)", "Speedup", "RankCorr", "MaxAbsDiff", "Status"):
            tbl.add_column(col)
        for m, b in benchmarks.items():
            for bk, info in b["backends"].items():
                tbl.add_row(
                    m.upper(),
                    info.get("device", bk),
                    str(info.get("scan_800_ms", "-")),
                    str(info.get("proj_5200_ms", "-")),
                    f"{info.get('speedup_vs_cpu', 1.0):.2f}x" if "speedup_vs_cpu" in info else "-",
                    str(info.get("rank_corr", "-")),
                    str(info.get("max_abs_diff", "-")),
                    info.get("status", "-"),
                )
        console.print(tbl)

        payload = {"updated_at": __import__("time").strftime("%Y-%m-%d %H:%M:%S"), "hardware": hw, "exported": exported, "benchmarks": benchmarks}
        with open(HW_BENCH_FILE, "w", encoding="utf-8") as f:
            json.dump(payload, f, ensure_ascii=False, indent=2)
        console.print(f"\n[bold green]Saved hardware benchmark -> {HW_BENCH_FILE}[/bold green]")


if __name__ == "__main__":
    main()
