"""
Low-Power Full-Market / CSI 800 Scanner on Intel AI Boost NPU (highflyer_v2).
Uses exported OpenVINO IR ensemble models to score CSI 800 + 9 watchlist stocks
in low-power NPU mode and prints top candidates + hardware latency telemetry.

Usage:
  highflyer_v2\\.venv\\Scripts\\python.exe highflyer_v2/scan_market_npu.py --device NPU --model ensemble
"""

import argparse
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
from rich.panel import Panel
from rich.table import Table

from core.paper_trader import paper_manager_hfv2


def main():
    parser = argparse.ArgumentParser(description="CSI 800 Low-Power NPU Market Scanner")
    parser.add_argument("--model", type=str, default="ensemble", choices=["ensemble", "gru_attn", "tcn", "patch_transformer", "alphanet"])
    parser.add_argument("--ckpt", type=str, default="prod_latest")
    parser.add_argument("--device", type=str, default="NPU", choices=["NPU", "GPU", "CPU", "auto"])
    parser.add_argument("--top", type=int, default=20)
    parser.add_argument("--no_live", action="store_true")
    args = parser.parse_args()

    console = Console()
    rankings, _, active_date, regime, scan_meta = paper_manager_hfv2._score_universe(
        model_mode=args.model,
        ckpt_mode=args.ckpt,
        infer_device=args.device,
        use_live_quotes=not args.no_live,
    )

    backend_desc = " | ".join(f"{m}:{v['backend']} ({v['latency_ms']}ms)" for m, v in scan_meta["backends"].items())
    console.print(Panel(
        f"[bold green]Scan Date: {active_date}[/bold green] | Scanned: [cyan]{scan_meta['n_scanned']}[/cyan] stocks | "
        f"Mode: [yellow]{args.model.upper()}[/yellow] | Total Infer: [bold cyan]{scan_meta['total_infer_ms']} ms[/bold cyan]\n"
        f"Backends: {backend_desc}\n"
        f"Market Regime: {'BULL (≥MA20)' if regime['is_bull_ma20'] else 'DEFENSE (<MA20)'} "
        f"({regime['ew_vs_ma20_pct']:+.2f}%) | SH+SZ Turnover: {regime['mkt_turnover_yi']:,.0f} 亿 | "
        f"500-300 Spread(5D): {regime['csi500_minus_csi300_5d_pct']:+.2f}%",
        border_style="green",
    ))

    tbl = Table(title=f"Top {args.top} Ranked CSI 800 Stocks ({args.model.upper()} on {args.device})", header_style="bold cyan")
    for col in ("Rank", "Code", "Name", "Industry", "Close", "Chg%", "Turn%", "Alpha", "Prob%", "Intra"):
        tbl.add_column(col)
    for r in rankings[: args.top]:
        intra_tag = ("60m " if r["has_intra60"] else "") + ("30m" if r["has_intra30"] else "") or "-"
        tbl.add_row(
            f"#{r['rank']}", r["code"], r["name"], r["industry"][:8],
            f"{r['close']:.2f}", f"{r['pct_change']:+.2f}%", f"{r['turn']:.2f}%",
            f"{r['pred_alpha']:+.3f}", f"{r['pred_prob']*100:.1f}%", intra_tag,
        )
    console.print(tbl)


if __name__ == "__main__":
    main()
