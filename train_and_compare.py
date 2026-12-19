"""
Multi-Architecture XPU Training & Comparison Pipeline (highflyer_v2).
Trains and systematically compares all 4 hidden_dim=128 architectures on Intel Arc 140T GPU (PyTorch XPU):
  1. gru_attn           (GRU + Temporal Attention + Last-Step Residual)
  2. tcn                (Causal Dilated 1D ConvNet, d=1,2,4,8)
  3. patch_transformer  (Conv1d Patch Tokenizer + Pre-LN Causal Multi-Head Attention)
  4. alphanet           (Multi-Window Rolling TS Operators + Pairwise Correlations -> ResMLP)
  5. ensemble           (Validation RankIC-weighted cross-sectional blend, zero OOS leakage)

Evaluates on:
  - Universe Time-OOS (2021~2026) Cross-Sectional IC / ICIR / RankIC / RankICIR / Q5-Q1 Spread
  - Inter-model prediction correlation matrix (ensemble diversity proof)
  - 9-stock Double-OOS strict A-share portfolio backtest (aligned with highflyer_v1)

Usage:
  highflyer_v2\\.venv\\Scripts\\python.exe highflyer_v2/train_and_compare.py --models all --hidden 128 --epochs 15
  highflyer_v2\\.venv\\Scripts\\python.exe highflyer_v2/train_and_compare.py --models all --prod
"""

import argparse
import json
import os
import sys
import time
from typing import Dict, List

if sys.platform == "win32":
    try:
        sys.stdout.reconfigure(encoding="utf-8")
        sys.stderr.reconfigure(encoding="utf-8")
    except Exception:
        pass

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, BASE_DIR)

import numpy as np
import pandas as pd
import torch
from rich.console import Console
from rich.panel import Panel
from rich.table import Table

from config import HighFlyerV2Config, MODEL_ARCHS, PROJECT_TITLE
from core.data_feed import (
    DATA_DIR,
    DATASET_STATS_FILE,
    load_local_training_bundle,
    load_watchlist_local_dfs,
)
from core.device import get_hardware_info, resolve_torch_device
from core.engine import BacktestEngineHFV2
from core.ensemble import (
    blend_predictions_cross_sectional,
    compute_prediction_correlation_matrix,
    compute_rank_ic_weights,
)
from core.features import (
    NUM_FEATURES,
    build_universe_dataset_v2,
    compute_market_regime_table,
    compute_panel_sector_relative_returns,
)
from core.metrics import calculate_performance_metrics
from core.progress import reset_progress_logs, update_progress
from core.trainer import (
    DEFAULT_WALKFORWARD_FOLDS,
    GPUFeatureStore,
    build_dynamic_prod_fold,
    compute_cross_sectional_metrics,
    predict_oos_universe_store,
    predict_watchlist_walkforward_v2,
    train_single_fold_v2,
)
from core.watchlist import load_watchlist


def main():
    parser = argparse.ArgumentParser(description=f"{PROJECT_TITLE} — Train & Compare")
    parser.add_argument("--models", type=str, default="all", help="Comma-separated list or 'all'")
    parser.add_argument("--hidden", type=int, default=128)
    parser.add_argument("--epochs", type=int, default=16)
    parser.add_argument("--batch_dates", type=int, default=6)
    parser.add_argument("--lr", type=float, default=6e-4)
    parser.add_argument("--patience", type=int, default=5)
    parser.add_argument("--seq_len", type=int, default=30)
    parser.add_argument("--horizon", type=int, default=5)
    parser.add_argument("--device", type=str, default="auto", choices=["auto", "xpu", "cpu"])
    parser.add_argument("--no_bf16", action="store_true")
    parser.add_argument("--no_pit_filter", action="store_true")
    parser.add_argument("--no_intraday", action="store_true")
    parser.add_argument("--entry_prob", type=float, default=0.50)
    parser.add_argument("--exit_prob", type=float, default=0.45)
    parser.add_argument("--prod", action="store_true", help="Train dynamic prod_YYYYMM + prod_latest checkpoints")
    parser.add_argument("--as_of", type=str, default=None)
    parser.add_argument("--skip_trained", action="store_true")
    args = parser.parse_args()

    console = Console()
    selected_models = MODEL_ARCHS if args.models.strip().lower() == "all" else [
        m.strip().lower() for m in args.models.split(",") if m.strip()
    ]
    for m in selected_models:
        if m not in MODEL_ARCHS:
            raise ValueError(f"Unknown model '{m}'. Choose from {MODEL_ARCHS}")

    cfg = HighFlyerV2Config(
        hidden_dim=args.hidden,
        epochs=args.epochs,
        batch_dates=args.batch_dates,
        lr=args.lr,
        patience=args.patience,
        seq_len=args.seq_len,
        horizon=args.horizon,
        device=args.device,
        use_amp_bf16=not args.no_bf16,
        pit_membership_filter=not args.no_pit_filter,
        use_intraday_features=not args.no_intraday,
        entry_score_threshold=args.entry_prob,
        exit_score_threshold=args.exit_prob,
    )

    hw = get_hardware_info()
    device = resolve_torch_device(cfg.device)
    console.print(Panel(
        f"[bold cyan]{PROJECT_TITLE}[/bold cyan]\n"
        f"Models: [yellow]{', '.join(selected_models)}[/yellow] (hidden_dim={cfg.hidden_dim}, features={NUM_FEATURES})\n"
        f"Hardware: [green]Python {hw['python_version']} | PyTorch {hw['torch_version']} | Device={device.type.upper()}[/green]"
        f"{' (' + hw['xpu_device_name'] + ')' if device.type == 'xpu' else ''}\n"
        f"BF16 AMP: {cfg.use_amp_bf16} | PIT Filter: {cfg.pit_membership_filter} | Intraday Fusion: {cfg.use_intraday_features}",
        border_style="cyan",
    ))

    watchlist = load_watchlist()
    watch_codes = [w["code"] for w in watchlist]

    # 1. Load cached CSI 800 + PIT ex-members + delisted bundle
    t0 = time.time()
    console.print("[bold yellow]1/4 Loading local CSI 800 + PIT + delisted + intraday bundle...[/bold yellow]")
    bundle = load_local_training_bundle(
        start_date=cfg.train_start_date,
        exclude_codes=watch_codes if cfg.exclude_watchlist_from_train else [],
        min_bars=cfg.min_stock_bars,
    )
    console.print(
        f"Loaded [bold green]{len(bundle['panel'])}[/bold green] stocks, "
        f"[cyan]{len(bundle['index_panel'])}[/cyan] indices, "
        f"[cyan]{len(bundle['pit_snapshots'])}[/cyan] PIT snapshots, "
        f"[cyan]{len(bundle['delisted_codes'])}[/cyan] delisted meta, "
        f"[cyan]{len(bundle['intraday_map'])}[/cyan] intraday-fused stocks in {time.time() - t0:.1f}s"
    )

    # 2. Build 42-channel causal dataset
    t1 = time.time()
    console.print("[bold yellow]2/4 Building 42-channel causal multi-scale tensor dataset...[/bold yellow]")
    dataset = build_universe_dataset_v2(
        panel=bundle["panel"],
        index_panel=bundle["index_panel"],
        industry_map=bundle["industry_map"],
        intraday_map=bundle["intraday_map"],
        pit_snapshots=bundle["pit_snapshots"],
        delisted_codes=bundle["delisted_codes"],
        pit_membership_filter=cfg.pit_membership_filter,
        seq_len=cfg.seq_len,
        horizon=cfg.horizon,
        z_norm_window=cfg.z_norm_window,
        clip_z=cfg.clip_z,
        use_intraday=cfg.use_intraday_features,
    )
    with open(DATASET_STATS_FILE, "w", encoding="utf-8") as f:
        json.dump(dataset.stats, f, ensure_ascii=False, indent=2)
    console.print(
        f"Built [bold green]{dataset.stats['n_total_samples']:,}[/bold green] samples "
        f"({dataset.stats['n_stocks_used']} stocks incl. [magenta]{dataset.stats['n_delisted_stocks']} delisted / "
        f"{dataset.stats['n_delisted_samples']:,} rows[/magenta]) | "
        f"{dataset.stats['n_trading_days']} days ({dataset.stats['date_min']}~{dataset.stats['date_max']}) | "
        f"Tensor={dataset.stats['tensor_memory_mb']} MB in {time.time() - t1:.1f}s"
    )

    # Keep entire feature tensor resident on Intel Arc 140T XPU VRAM
    t_gpu = time.time()
    store = GPUFeatureStore(dataset, device)
    console.print(f"Uploaded dataset feature store to [bold green]{device.type.upper()}[/bold green] in {time.time() - t_gpu:.2f}s")

    ckpt_dir = os.path.join(DATA_DIR, "checkpoints")
    os.makedirs(ckpt_dir, exist_ok=True)

    # Production mode (--prod): train latest prod_YYYYMM checkpoint for each model
    if args.prod:
        prod_fold = build_dynamic_prod_fold(args.as_of)
        reset_progress_logs()
        global_t0 = time.time()
        total_jobs = len(selected_models)
        update_progress(
            active=True, phase="train", stage=f"prod/{prod_fold.name}",
            message=f"开始训练生产权重 {prod_fold.name} ({len(selected_models)} 架构, {device.type.upper()})...",
            current=0, total=total_jobs, pct=0.0, elapsed_sec=0.0,
            log_line=f"PROD {prod_fold.name}: Train {prod_fold.train_start}~{prod_fold.train_end} | Val {prod_fold.val_start}~{prod_fold.val_end}",
            force=True,
        )
        prod_results = {}
        for job_idx, m in enumerate(selected_models):
            console.print(f"\n[bold cyan]>>> Training PROD {m.upper()} ({prod_fold.name})...[/bold cyan]")
            res = train_single_fold_v2(
                dataset, prod_fold, cfg, ckpt_dir, model_type=m, store=store, verbose=True,
                progress_ctx={"job_idx": job_idx, "job_total": total_jobs, "global_t0": global_t0},
            )
            prod_results[m] = res
        out_p = os.path.join(DATA_DIR, "prod_training_summary.json")
        with open(out_p, "w", encoding="utf-8") as f:
            json.dump({"fold": prod_fold.name, "dataset_stats": dataset.stats, "results": prod_results}, f, ensure_ascii=False, indent=2)
        update_progress(
            active=False, phase="done", stage="prod_complete",
            message=f"生产权重 {prod_fold.name} 训练完成 ({len(selected_models)} 架构)！准备导出 NPU IR。",
            current=total_jobs, total=total_jobs, pct=100.0,
            elapsed_sec=time.time() - global_t0,
            log_line=f"Saved prod summary -> {out_p}",
            force=True,
        )
        console.print(f"[bold green]Saved prod summary -> {out_p}[/bold green]")
        return

    # 3. Walk-Forward Training for each selected architecture
    console.print("\n[bold yellow]3/4 Running Purged Walk-Forward training (Fold 1/2/3)...[/bold yellow]")
    reset_progress_logs()
    global_t0 = time.time()
    total_jobs = len(selected_models) * len(DEFAULT_WALKFORWARD_FOLDS)
    job_counter = 0
    update_progress(
        active=True, phase="train", stage="start",
        message=f"开始训练 {len(selected_models)} 个架构 × {len(DEFAULT_WALKFORWARD_FOLDS)} 折 (hidden={cfg.hidden_dim}, {device.type.upper()})...",
        current=0, total=total_jobs, pct=0.0, elapsed_sec=0.0,
        log_line=f"样本量={dataset.stats['n_total_samples']:,} | 设备={device.type.upper()} | 架构={','.join(selected_models)}",
        force=True,
    )
    all_fold_results: Dict[str, List[Dict]] = {}
    val_avg_by_model: Dict[str, Dict[str, float]] = {}

    for m in selected_models:
        console.print(f"\n[bold cyan]━━━ Architecture: {m.upper()} (hidden_dim={cfg.hidden_dim}) ━━━[/bold cyan]")
        f_results = []
        for fold in DEFAULT_WALKFORWARD_FOLDS:
            ckpt_p = os.path.join(ckpt_dir, f"{fold.name}_{m}.pt")
            if args.skip_trained and os.path.exists(ckpt_p):
                ck = torch.load(ckpt_p, map_location="cpu", weights_only=False)
                f_results.append({
                    "model_type": m,
                    "fold": fold.name,
                    "checkpoint": ckpt_p,
                    "n_params": ck.get("n_params", 0),
                    "device_trained": ck.get("device_trained", ""),
                    "best_val_metrics": ck.get("val_metrics", {}),
                    "elapsed_sec": 0.0,
                })
                console.print(f"  [dim]Skipped existing {ckpt_p}[/dim]")
                job_counter += 1
                continue
            res = train_single_fold_v2(
                dataset, fold, cfg, ckpt_dir, model_type=m, store=store, verbose=True,
                progress_ctx={"job_idx": job_counter, "job_total": total_jobs, "global_t0": global_t0},
            )
            job_counter += 1
            f_results.append(res)
        all_fold_results[m] = f_results
        val_avg_by_model[m] = {
            "rank_ic": float(np.mean([r["best_val_metrics"].get("rank_ic", 0.0) for r in f_results])),
            "ic": float(np.mean([r["best_val_metrics"].get("ic", 0.0) for r in f_results])),
        }

    # 4. Evaluate Universe Time-OOS (2021~2026) for every model + Ensemble
    console.print("\n[bold yellow]4/4 Evaluating Universe Time-OOS & 9-stock Double-OOS backtest...[/bold yellow]")
    oos_dates_common = None
    oos_ya_common = None
    oos_yr_common = None
    oos_preds_a: Dict[str, np.ndarray] = {}
    oos_preds_p: Dict[str, np.ndarray] = {}
    model_summaries: Dict[str, Dict] = {}

    for m in selected_models:
        d_parts, pa_parts, pp_parts, ya_parts, yr_parts = [], [], [], [], []
        for fold, res in zip(DEFAULT_WALKFORWARD_FOLDS, all_fold_results[m]):
            mask = (dataset.dates >= fold.oos_start) & (dataset.dates <= fold.oos_end)
            idx = np.where(mask)[0]
            if len(idx) == 0:
                continue
            pa, pp = predict_oos_universe_store(res["checkpoint"], m, store, idx, batch_size=cfg.eval_batch_size)
            d_parts.append(dataset.dates[idx])
            pa_parts.append(pa)
            pp_parts.append(pp)
            ya_parts.append(dataset.y_alpha[idx].numpy())
            yr_parts.append(dataset.y_excess_raw[idx].numpy())

        cat_d = np.concatenate(d_parts)
        cat_pa = np.concatenate(pa_parts)
        cat_pp = np.concatenate(pp_parts)
        cat_ya = np.concatenate(ya_parts)
        cat_yr = np.concatenate(yr_parts)
        if oos_dates_common is None:
            oos_dates_common, oos_ya_common, oos_yr_common = cat_d, cat_ya, cat_yr

        oos_preds_a[m] = cat_pa
        oos_preds_p[m] = cat_pp
        univ_m = compute_cross_sectional_metrics(cat_d, cat_pa, cat_ya, cat_yr)

        model_summaries[m] = {
            "model_type": m,
            "n_params": all_fold_results[m][0].get("n_params", 0),
            "total_train_sec": round(sum(r.get("elapsed_sec", 0.0) for r in all_fold_results[m]), 1),
            "device_trained": all_fold_results[m][0].get("device_trained", ""),
            "folds": [
                {
                    "fold": r["fold"],
                    "val_ic": r["best_val_metrics"].get("ic", 0.0),
                    "val_rank_ic": r["best_val_metrics"].get("rank_ic", 0.0),
                    "q5_q1_spread_pct": r["best_val_metrics"].get("q5_q1_spread_pct", 0.0),
                    "elapsed_sec": r.get("elapsed_sec", 0.0),
                }
                for r in all_fold_results[m]
            ],
            "universe_oos_metrics": univ_m,
        }

    # Ensemble weights strictly from validation fold metrics (ZERO OOS leakage!)
    ens_weights = compute_rank_ic_weights(val_avg_by_model, floor=0.0)
    corr_matrix = compute_prediction_correlation_matrix(oos_preds_a) if len(oos_preds_a) > 1 else {}

    if len(selected_models) > 1 and oos_dates_common is not None:
        ens_a, ens_p = blend_predictions_cross_sectional(oos_dates_common, oos_preds_a, oos_preds_p, ens_weights)
        eq_weights = {m: round(1.0 / len(selected_models), 4) for m in selected_models}
        eq_a, eq_p = blend_predictions_cross_sectional(oos_dates_common, oos_preds_a, oos_preds_p, eq_weights)
        ens_metrics = compute_cross_sectional_metrics(oos_dates_common, ens_a, oos_ya_common, oos_yr_common)
        eq_metrics = compute_cross_sectional_metrics(oos_dates_common, eq_a, oos_ya_common, oos_yr_common)
        model_summaries["ensemble_equal"] = {
            "model_type": "ensemble_equal",
            "n_params": sum(model_summaries[m]["n_params"] for m in selected_models),
            "weights": eq_weights,
            "universe_oos_metrics": eq_metrics,
        }
        model_summaries["ensemble"] = {
            "model_type": "ensemble",
            "n_params": sum(model_summaries[m]["n_params"] for m in selected_models),
            "weights": ens_weights,
            "universe_oos_metrics": ens_metrics,
        }

    # Watchlist Double-OOS Backtest for each model + ensemble
    watch_dfs = load_watchlist_local_dfs(watch_codes, start_date=cfg.train_start_date)
    market_regime_df = compute_market_regime_table(bundle["index_panel"], cfg.z_norm_window, cfg.clip_z)
    # Sector relative returns for watchlist using full panel peers (no self-training leakage)
    full_for_sec = dict(bundle["panel"])
    full_for_sec.update(watch_dfs)
    sector_rel_map = compute_panel_sector_relative_returns(full_for_sec, bundle["industry_map"], market_regime_df)

    oos_dir = os.path.join(DATA_DIR, "oos_predictions")
    os.makedirs(oos_dir, exist_ok=True)
    watch_preds_by_model: Dict[str, Dict[str, pd.DataFrame]] = {}

    for m in selected_models:
        preds_map = predict_watchlist_walkforward_v2(
            watch_dfs, all_fold_results[m], cfg, market_regime_df, sector_rel_map, bundle["intraday_map"], model_type=m
        )
        watch_preds_by_model[m] = preds_map
        tot_init, tot_final, tot_bench, tot_trades = 0.0, 0.0, 0.0, 0
        for code, df_full in preds_map.items():
            df_eval = df_full[df_full["date"] >= pd.to_datetime(cfg.eval_start_date)].reset_index(drop=True)
            if len(df_eval) < 15:
                continue
            res = BacktestEngineHFV2(cfg).run(df_eval, stock_code=code)
            mt = calculate_performance_metrics(res["equity_curve"], res["trades"], cfg.initial_cash)
            if not mt:
                continue
            tot_init += cfg.initial_cash
            tot_final += mt["final_equity"]
            tot_bench += cfg.initial_cash * (1.0 + mt["benchmark_return_pct"] / 100.0)
            tot_trades += mt["total_trades"]
        ret_pct = (tot_final - tot_init) / tot_init * 100.0 if tot_init > 0 else 0.0
        b_pct = (tot_bench - tot_init) / tot_init * 100.0 if tot_init > 0 else 0.0
        model_summaries[m]["watchlist_double_oos"] = {
            "initial_capital": round(tot_init, 2),
            "final_equity": round(tot_final, 2),
            "total_return_pct": round(ret_pct, 2),
            "benchmark_return_pct": round(b_pct, 2),
            "excess_return_pct": round(ret_pct - b_pct, 2),
            "total_trades": tot_trades,
        }

    # Build Ensemble Double-OOS watchlist CSVs & backtest
    if len(selected_models) > 1:
        tot_init, tot_final, tot_bench, tot_trades = 0.0, 0.0, 0.0, 0
        per_stock_rows = []
        for item in watchlist:
            code = item["code"]
            if code not in watch_preds_by_model[selected_models[0]]:
                continue
            base_df = watch_preds_by_model[selected_models[0]][code].copy()
            pa_sum = np.zeros(len(base_df), dtype=np.float64)
            pp_sum = np.zeros(len(base_df), dtype=np.float64)
            w_sum = 0.0
            for m in selected_models:
                w = ens_weights.get(m, 0.0)
                if w <= 0:
                    continue
                mdf = watch_preds_by_model[m].get(code)
                if mdf is None:
                    continue
                pa_sum += w * mdf["pred_alpha"].fillna(0.0).to_numpy()
                pp_sum += w * mdf["pred_prob"].fillna(0.5).to_numpy()
                w_sum += w
            if w_sum > 0:
                base_df["pred_alpha"] = np.where(base_df["pred_alpha"].notna(), pa_sum / w_sum, np.nan)
                base_df["pred_prob"] = np.where(base_df["pred_prob"].notna(), pp_sum / w_sum, np.nan)
                base_df["oos_fold"] = "ensemble"
            base_df.to_csv(os.path.join(oos_dir, f"{code}_ensemble_oos.csv"), index=False)

            df_eval = base_df[base_df["date"] >= pd.to_datetime(cfg.eval_start_date)].reset_index(drop=True)
            if len(df_eval) < 15:
                continue
            res = BacktestEngineHFV2(cfg).run(df_eval, stock_code=code)
            mt = calculate_performance_metrics(res["equity_curve"], res["trades"], cfg.initial_cash)
            if mt:
                tot_init += cfg.initial_cash
                tot_final += mt["final_equity"]
                tot_bench += cfg.initial_cash * (1.0 + mt["benchmark_return_pct"] / 100.0)
                tot_trades += mt["total_trades"]
                per_stock_rows.append({"code": code, "name": item["name"], **mt})

        ret_pct = (tot_final - tot_init) / tot_init * 100.0 if tot_init > 0 else 0.0
        b_pct = (tot_bench - tot_init) / tot_init * 100.0 if tot_init > 0 else 0.0
        model_summaries["ensemble"]["watchlist_double_oos"] = {
            "initial_capital": round(tot_init, 2),
            "final_equity": round(tot_final, 2),
            "total_return_pct": round(ret_pct, 2),
            "benchmark_return_pct": round(b_pct, 2),
            "excess_return_pct": round(ret_pct - b_pct, 2),
            "total_trades": tot_trades,
            "per_stock": per_stock_rows,
        }

    # Print comparison leaderboard
    tbl = Table(title=f"{PROJECT_TITLE} — Architecture Leaderboard (hidden={cfg.hidden_dim}, 2021~2026 Time-OOS)", header_style="bold cyan")
    for col in ("Model", "Params", "Train(s)", "OOS IC", "ICIR", "RankIC", "RankICIR", "Q5-Q1%", "9-Stock Ret%", "Weight"):
        tbl.add_column(col)

    for key, info in model_summaries.items():
        um = info.get("universe_oos_metrics", {})
        wl = info.get("watchlist_double_oos", {})
        w_val = info.get("weights", {}).get(key, ens_weights.get(key, "-"))
        if key in ("ensemble", "ensemble_equal"):
            w_str = "BLEND"
        elif isinstance(w_val, float):
            w_str = f"{w_val:.3f}"
        else:
            w_str = str(w_val)
        tbl.add_row(
            key.upper(),
            f"{info.get('n_params', 0):,}",
            str(info.get("total_train_sec", "-")),
            f"{um.get('ic', 0):+.4f}",
            f"{um.get('icir', 0):+.3f}",
            f"{um.get('rank_ic', 0):+.4f}",
            f"{um.get('rank_icir', 0):+.3f}",
            f"{um.get('q5_q1_spread_pct', 0):+.3f}%",
            f"{wl.get('total_return_pct', 0):+.2f}%" if wl else "-",
            w_str,
        )
    console.print(tbl)

    comp_payload = {
        "updated_at": time.strftime("%Y-%m-%d %H:%M:%S"),
        "config": {
            "hidden_dim": cfg.hidden_dim,
            "num_features": NUM_FEATURES,
            "seq_len": cfg.seq_len,
            "horizon": cfg.horizon,
            "epochs": cfg.epochs,
            "device": device.type,
            "pit_membership_filter": cfg.pit_membership_filter,
            "use_intraday_features": cfg.use_intraday_features,
        },
        "dataset_stats": dataset.stats,
        "ensemble_weights": ens_weights,
        "correlation_matrix": corr_matrix,
        "models": model_summaries,
    }
    comp_path = os.path.join(DATA_DIR, "model_comparison.json")
    with open(comp_path, "w", encoding="utf-8") as f:
        json.dump(comp_payload, f, ensure_ascii=False, indent=2)
    update_progress(
        active=False, phase="done", stage="train_complete",
        message=f"训练与四架构对比全部完成！集成 RankIC={(model_summaries.get('ensemble', {}).get('universe_oos_metrics', {}).get('rank_ic', 0)):+.4f}",
        current=total_jobs, total=total_jobs, pct=100.0,
        elapsed_sec=time.time() - global_t0,
        log_line=f"对比报告已保存 -> {comp_path}",
        force=True,
    )
    console.print(f"\n[bold green]Saved model comparison -> {comp_path}[/bold green]")


if __name__ == "__main__":
    main()
