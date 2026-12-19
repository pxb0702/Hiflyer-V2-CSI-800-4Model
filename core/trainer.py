"""
XPU-Accelerated IC-Aware Cross-Sectional Trainer & Purged Walk-Forward Engine (highflyer_v2).
Optimized for Intel Arc 140T GPU (16GB) with Python 3.13 + PyTorch XPU:
  - Keeps entire [TotalBars, 42] feature matrix (~250-350 MB) & labels resident in XPU VRAM
    so sequence gathering `[B, seq_len, F]` happens in microseconds directly on GPU!
  - Optional bfloat16 AMP (`torch.amp.autocast('xpu', dtype=torch.bfloat16)`) for faster matmuls.
  - Precomputes grouped trading-day cross-section index slices once per fold for zero pandas overhead per epoch.
  - Compound loss: 0.40 * HuberLoss + 0.40 * (1 - Daily Pearson IC) + 0.20 * BCEWithLogitsLoss.
  - Early stopping strictly on Validation RankIC + 0.5 * IC.
"""

from contextlib import nullcontext
from dataclasses import asdict, dataclass
from datetime import datetime, timedelta
import json
import os
import random
import time
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F

from config import HighFlyerV2Config
from core.device import resolve_torch_device, supports_bf16_amp
from core.features import NUM_FEATURES, UniverseSampleIndexV2, build_stock_inference_sequences_v2
from core.models import build_model
from core.progress import update_progress


def set_seed(seed: int = 42) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if hasattr(torch, "xpu") and torch.xpu.is_available():
        try:
            torch.xpu.manual_seed_all(seed)
        except Exception:
            pass


def _rank_1d_np(x: np.ndarray) -> np.ndarray:
    order = np.argsort(x, kind="mergesort")
    ranks = np.empty_like(order, dtype=np.float64)
    ranks[order] = np.arange(len(x), dtype=np.float64)
    return ranks


def compute_cross_sectional_metrics(
    dates: np.ndarray,
    pred_alpha: np.ndarray,
    y_alpha: np.ndarray,
    y_excess_raw: np.ndarray,
) -> Dict[str, float]:
    df = pd.DataFrame({
        "date": dates,
        "pred": pred_alpha,
        "y": y_alpha,
        "y_raw": y_excess_raw,
    })
    ics, rank_ics, spreads = [], [], []
    for _, grp in df.groupby("date", sort=False):
        if len(grp) < 15:
            continue
        p = grp["pred"].to_numpy(dtype=np.float64)
        y = grp["y"].to_numpy(dtype=np.float64)
        yr = grp["y_raw"].to_numpy(dtype=np.float64)
        if np.std(p) < 1e-8 or np.std(y) < 1e-8:
            continue

        ic = float(np.corrcoef(p, y)[0, 1])
        ric = float(np.corrcoef(_rank_1d_np(p), _rank_1d_np(y))[0, 1])
        if np.isfinite(ic):
            ics.append(ic)
        if np.isfinite(ric):
            rank_ics.append(ric)

        q_cnt = max(1, len(p) // 5)
        ord_idx = np.argsort(p)
        spreads.append(float(np.mean(yr[ord_idx[-q_cnt:]])) - float(np.mean(yr[ord_idx[:q_cnt]])))

    mean_ic = float(np.mean(ics)) if ics else 0.0
    std_ic = float(np.std(ics)) if len(ics) > 1 else 1e-6
    mean_ric = float(np.mean(rank_ics)) if rank_ics else 0.0
    std_ric = float(np.std(rank_ics)) if len(rank_ics) > 1 else 1e-6
    mean_spread = float(np.mean(spreads)) * 100.0 if spreads else 0.0

    return {
        "ic": round(mean_ic, 5),
        "icir": round(mean_ic / (std_ic + 1e-6), 4),
        "rank_ic": round(mean_ric, 5),
        "rank_icir": round(mean_ric / (std_ric + 1e-6), 4),
        "q5_q1_spread_pct": round(mean_spread, 4),
        "n_dates": len(ics),
    }


def _ic_aware_loss(
    pred_alpha: torch.Tensor,
    pred_logit: torch.Tensor,
    y_alpha: torch.Tensor,
    y_dir: torch.Tensor,
    group_sizes: List[int],
) -> torch.Tensor:
    pa = pred_alpha.float()
    pl = pred_logit.float()
    ya = y_alpha.float()
    yd = y_dir.float()

    loss_huber = F.huber_loss(pa, ya, delta=1.0)
    loss_bce = F.binary_cross_entropy_with_logits(pl, yd)

    ic_losses = []
    pos = 0
    for sz in group_sizes:
        if sz >= 12:
            p_g = pa[pos : pos + sz]
            y_g = ya[pos : pos + sz]
            p_c = p_g - p_g.mean()
            y_c = y_g - y_g.mean()
            denom = torch.sqrt(torch.sum(p_c * p_c) * torch.sum(y_c * y_c) + 1e-8)
            ic_losses.append(1.0 - torch.sum(p_c * y_c) / denom)
        pos += sz

    loss_ic = torch.stack(ic_losses).mean() if ic_losses else torch.tensor(0.0, device=pa.device)
    return 0.40 * loss_huber + 0.40 * loss_ic + 0.20 * loss_bce


@dataclass
class FoldSpec:
    name: str
    train_start: str
    train_end: str
    val_start: str
    val_end: str
    oos_start: str
    oos_end: str


DEFAULT_WALKFORWARD_FOLDS: List[FoldSpec] = [
    FoldSpec("fold1_2021_2022", "2018-01-01", "2020-09-30", "2020-10-01", "2020-12-20", "2021-01-01", "2022-12-31"),
    FoldSpec("fold2_2023_2024", "2018-01-01", "2022-06-30", "2022-07-01", "2022-12-20", "2023-01-01", "2024-12-31"),
    FoldSpec("fold3_2025_2026", "2018-01-01", "2024-06-30", "2024-07-01", "2024-12-20", "2025-01-01", "2026-12-31"),
]


def build_dynamic_prod_fold(as_of_date: Optional[str] = None) -> FoldSpec:
    ref_dt = datetime.strptime(as_of_date, "%Y-%m-%d") if as_of_date else datetime.now()
    val_end_dt = ref_dt - timedelta(days=10)
    val_start_dt = val_end_dt - timedelta(days=155)
    train_end_dt = val_start_dt - timedelta(days=1)
    tag = f"prod_{ref_dt.strftime('%Y%m')}"
    return FoldSpec(
        name=tag,
        train_start="2018-01-01",
        train_end=train_end_dt.strftime("%Y-%m-%d"),
        val_start=val_start_dt.strftime("%Y-%m-%d"),
        val_end=val_end_dt.strftime("%Y-%m-%d"),
        oos_start=ref_dt.strftime("%Y-%m-%d"),
        oos_end=(ref_dt + timedelta(days=730)).strftime("%Y-%m-%d"),
    )


def sync_checkpoints_registry(checkpoint_dir: str) -> List[Dict]:
    os.makedirs(checkpoint_dir, exist_ok=True)
    registry_path = os.path.join(checkpoint_dir, "checkpoints_registry.json")
    entries: List[Dict] = []

    for fname in sorted(os.listdir(checkpoint_dir)):
        if not fname.endswith(".pt"):
            continue
        fpath = os.path.join(checkpoint_dir, fname)
        try:
            ckpt = torch.load(fpath, map_location="cpu", weights_only=False)
            fold = ckpt.get("fold", {})
            val_m = ckpt.get("val_metrics", {})
            cfg = ckpt.get("config", {})
            mtype = cfg.get("model_type", "gru_attn")
            tag = fname.replace(f"_{mtype}.pt", "").replace(".pt", "")
            short_alias = tag.split("_")[0] if tag.startswith("fold") else tag
            mtime_str = datetime.fromtimestamp(os.path.getmtime(fpath)).strftime("%Y-%m-%d %H:%M:%S")
            entries.append({
                "tag": tag,
                "short_alias": short_alias,
                "filename": fname,
                "model_type": mtype,
                "hidden_dim": cfg.get("hidden_dim", 128),
                "num_features": ckpt.get("num_features", NUM_FEATURES),
                "device_trained": ckpt.get("device_trained", "cpu"),
                "n_params": ckpt.get("n_params", 0),
                "alias_of": ckpt.get("alias_of", ""),
                "train_start": fold.get("train_start", ""),
                "train_end": fold.get("train_end", ""),
                "val_start": fold.get("val_start", ""),
                "val_end": fold.get("val_end", ""),
                "oos_start": fold.get("oos_start", ""),
                "val_ic": val_m.get("ic", 0.0),
                "val_rank_ic": val_m.get("rank_ic", 0.0),
                "q5_q1_spread_pct": val_m.get("q5_q1_spread_pct", 0.0),
                "updated_at": ckpt.get("created_at", mtime_str),
            })
        except Exception:
            continue

    entries.sort(key=lambda e: (
        0 if e["tag"] == "prod_latest" else (1 if e["tag"].startswith("prod_") else 2),
        e["model_type"],
        -(int("".join(filter(str.isdigit, e["tag"])) or 0)) if e["tag"].startswith("prod_") else e["tag"],
    ))

    with open(registry_path, "w", encoding="utf-8") as f:
        json.dump(entries, f, ensure_ascii=False, indent=2)
    return entries


class GPUFeatureStore:
    """Keeps the full [TotalBars, F] tensor resident in XPU VRAM for microsecond zero-copy gathering."""

    def __init__(self, dataset: UniverseSampleIndexV2, device: torch.device):
        self.device = device
        self.seq_len = dataset.seq_len
        self.all_features = dataset.all_features.to(device, non_blocking=False)
        self.global_end_pos = dataset.global_end_pos.to(device, non_blocking=False)
        self.y_alpha = dataset.y_alpha.to(device, non_blocking=False)
        self.y_dir = dataset.y_dir.to(device, non_blocking=False)
        self.offsets = torch.arange(-self.seq_len + 1, 1, dtype=torch.long, device=device).unsqueeze(0)

    def gather(self, idx_t: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        end_pos = self.global_end_pos.index_select(0, idx_t)
        idx_mat = end_pos.unsqueeze(1) + self.offsets  # [B, L]
        bx = self.all_features.index_select(0, idx_mat.reshape(-1)).view(end_pos.shape[0], self.seq_len, -1)
        by_a = self.y_alpha.index_select(0, idx_t)
        by_d = self.y_dir.index_select(0, idx_t)
        return bx, by_a, by_d


def _precompute_date_groups(sample_indices: np.ndarray, dates: np.ndarray) -> List[np.ndarray]:
    sub_dates = dates[sample_indices]
    df_idx = pd.DataFrame({"idx": sample_indices, "date": sub_dates})
    return [grp["idx"].to_numpy(dtype=np.int64) for _, grp in df_idx.groupby("date", sort=True)]


def _predict_store_indices(
    model: nn.Module,
    store: GPUFeatureStore,
    indices: np.ndarray,
    batch_size: int = 4096,
    use_amp: bool = False,
) -> Tuple[np.ndarray, np.ndarray]:
    model.eval()
    preds_alpha, preds_prob = [], []
    amp_ctx = (
        torch.amp.autocast(store.device.type, dtype=torch.bfloat16)
        if (use_amp and store.device.type in ("xpu", "cuda"))
        else nullcontext()
    )
    idx_all = torch.from_numpy(indices).to(store.device, dtype=torch.long)
    with torch.no_grad():
        for i in range(0, len(indices), batch_size):
            batch_idx = idx_all[i : i + batch_size]
            bx, _, _ = store.gather(batch_idx)
            with amp_ctx:
                pa, pl = model(bx)
            preds_alpha.append(pa.float().cpu().numpy())
            preds_prob.append(torch.sigmoid(pl.float()).cpu().numpy())
    return np.concatenate(preds_alpha), np.concatenate(preds_prob)


def train_single_fold_v2(
    dataset: UniverseSampleIndexV2,
    fold: FoldSpec,
    config: HighFlyerV2Config,
    checkpoint_dir: str,
    model_type: Optional[str] = None,
    store: Optional[GPUFeatureStore] = None,
    verbose: bool = True,
    progress_ctx: Optional[Dict] = None,
) -> Dict:
    mtype = (model_type or config.model_type).lower().strip()
    set_seed(config.seed)
    device = store.device if store is not None else resolve_torch_device(config.device)
    if store is None:
        store = GPUFeatureStore(dataset, device)

    use_amp = bool(config.use_amp_bf16 and supports_bf16_amp(device))
    amp_ctx = (
        torch.amp.autocast(device.type, dtype=torch.bfloat16)
        if (use_amp and device.type in ("xpu", "cuda"))
        else nullcontext()
    )

    dates = dataset.dates
    train_idx = np.where((dates >= fold.train_start) & (dates <= fold.train_end))[0]
    val_idx = np.where((dates >= fold.val_start) & (dates <= fold.val_end))[0]
    if len(train_idx) < 500 or len(val_idx) < 100:
        raise ValueError(f"Fold {fold.name} insufficient samples: train={len(train_idx)}, val={len(val_idx)}")

    n_feat = int(dataset.all_features.shape[1])
    model = build_model(
        model_type=mtype,
        num_features=n_feat,
        hidden_dim=config.hidden_dim,
        num_layers=config.num_layers,
        seq_len=config.seq_len,
        dropout=config.dropout,
        patch_len=config.patch_len,
        patch_stride=config.patch_stride,
        nhead=config.nhead,
    ).to(device)
    n_params = int(sum(p.numel() for p in model.parameters()))

    optimizer = torch.optim.AdamW(model.parameters(), lr=config.lr, weight_decay=config.weight_decay)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=config.epochs, eta_min=config.lr * 0.1)

    # Precompute date groups once per fold (eliminates repeated pandas groupby inside epoch loop)
    date_groups = _precompute_date_groups(train_idx, dates)
    val_dates_np = dates[val_idx]
    val_ya_np = dataset.y_alpha[val_idx].numpy()
    val_yr_np = dataset.y_excess_raw[val_idx].numpy()

    best_score = -1e9
    best_state = None
    best_metrics: Dict = {}
    no_improve = 0
    history = []
    t_fold_start = time.time()

    total_batches = max(1, (len(date_groups) + config.batch_dates - 1) // config.batch_dates)
    pctx = progress_ctx or {}
    job_idx = int(pctx.get("job_idx", 0))
    job_total = max(1, int(pctx.get("job_total", 1)))
    global_t0 = float(pctx.get("global_t0", t_fold_start))

    for epoch in range(1, config.epochs + 1):
        t_ep = time.time()
        model.train()
        random.shuffle(date_groups)
        epoch_loss = 0.0
        n_batches = 0

        for b_idx, i in enumerate(range(0, len(date_groups), config.batch_dates), 1):
            chunk = date_groups[i : i + config.batch_dates]
            flat_idx = np.concatenate(chunk, axis=0)
            sizes = [len(g) for g in chunk]
            idx_t = torch.from_numpy(flat_idx).to(device, dtype=torch.long)

            bx, by_a, by_d = store.gather(idx_t)
            optimizer.zero_grad(set_to_none=True)
            with amp_ctx:
                pa, pl = model(bx)
                loss = _ic_aware_loss(pa, pl, by_a, by_d, sizes)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()

            epoch_loss += float(loss.item())
            n_batches += 1

            if b_idx == 1 or b_idx % 10 == 0 or b_idx == total_batches:
                fold_frac = ((epoch - 1) + (b_idx / total_batches)) / config.epochs
                overall_pct = ((job_idx + fold_frac) / job_total) * 100.0
                el_all = time.time() - global_t0
                eta_all = (el_all * (100.0 - overall_pct) / overall_pct) if overall_pct > 0.5 else None
                update_progress(
                    active=True, phase="train", stage=f"{mtype}/{fold.name}",
                    message=f"训练 {mtype.upper()} · {fold.name} | Ep {epoch}/{config.epochs} Batch {b_idx}/{total_batches} | Loss={epoch_loss/n_batches:.4f}",
                    current=epoch, total=config.epochs, pct=overall_pct,
                    elapsed_sec=el_all,
                    rate_text=f"{device.type.upper()}{'·BF16' if use_amp else ''} ({job_idx+1}/{job_total}折)",
                    eta_sec=eta_all,
                    detail={
                        "model": mtype, "fold": fold.name, "job_idx": job_idx + 1, "job_total": job_total,
                        "epoch": epoch, "epochs": config.epochs, "batch": b_idx, "batches": total_batches,
                        "loss": round(epoch_loss / n_batches, 5),
                        "best_val_rank_ic": best_metrics.get("rank_ic", 0.0),
                        "best_val_ic": best_metrics.get("ic", 0.0),
                        "device": device.type.upper() + ("·BF16" if use_amp else ""),
                    },
                    min_interval_sec=0.5,
                )

        if device.type == "xpu":
            try:
                torch.xpu.synchronize()
            except Exception:
                pass
        scheduler.step()

        val_pred_a, _ = _predict_store_indices(model, store, val_idx, batch_size=config.eval_batch_size, use_amp=use_amp)
        val_m = compute_cross_sectional_metrics(val_dates_np, val_pred_a, val_ya_np, val_yr_np)
        avg_loss = epoch_loss / max(1, n_batches)
        score = val_m["rank_ic"] + 0.5 * val_m["ic"]
        ep_sec = time.time() - t_ep

        history.append({
            "epoch": epoch,
            "train_loss": round(avg_loss, 5),
            "epoch_sec": round(ep_sec, 2),
            **{f"val_{k}": v for k, v in val_m.items()},
        })

        if score > best_score:
            best_score = score
            best_metrics = dict(val_m)
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            no_improve = 0
        else:
            no_improve += 1

        fold_frac = epoch / config.epochs
        overall_pct = ((job_idx + fold_frac) / job_total) * 100.0
        el_all = time.time() - global_t0
        eta_all = (el_all * (100.0 - overall_pct) / overall_pct) if overall_pct > 0.5 else None
        ep_line = (
            f"[{mtype}|{fold.name}] Ep {epoch:02d}/{config.epochs} ({ep_sec:.1f}s) "
            f"Loss={avg_loss:.4f} ValIC={val_m['ic']:+.4f} RankIC={val_m['rank_ic']:+.4f} Q5-Q1={val_m['q5_q1_spread_pct']:+.2f}%"
        )
        update_progress(
            active=True, phase="train", stage=f"{mtype}/{fold.name}",
            message=ep_line,
            current=epoch, total=config.epochs, pct=overall_pct,
            elapsed_sec=el_all,
            rate_text=f"{ep_sec:.1f}s/轮 ({job_idx+1}/{job_total}折)",
            eta_sec=eta_all,
            detail={
                "model": mtype, "fold": fold.name, "job_idx": job_idx + 1, "job_total": job_total,
                "epoch": epoch, "epochs": config.epochs, "batch": total_batches, "batches": total_batches,
                "loss": round(avg_loss, 5),
                "val_ic": val_m["ic"], "val_rank_ic": val_m["rank_ic"], "val_q5_q1": val_m["q5_q1_spread_pct"],
                "best_val_rank_ic": best_metrics.get("rank_ic", 0.0),
                "best_val_ic": best_metrics.get("ic", 0.0),
                "device": device.type.upper() + ("·BF16" if use_amp else ""),
            },
            log_line=ep_line,
            force=True,
        )

        if verbose and (epoch == 1 or epoch % 3 == 0 or no_improve == 0):
            print(
                f"  [{mtype}|{fold.name}|{device.type.upper()}{'·BF16' if use_amp else ''}] "
                f"Ep {epoch:02d}/{config.epochs} ({ep_sec:.1f}s) | Loss={avg_loss:.4f} "
                f"| Val IC={val_m['ic']:+.4f} | RankIC={val_m['rank_ic']:+.4f} "
                f"| Q5-Q1={val_m['q5_q1_spread_pct']:+.2f}%",
                flush=True,
            )

        if no_improve >= config.patience:
            if verbose:
                print(
                    f"  [{mtype}|{fold.name}] Early stop @ ep {epoch} "
                    f"(best RankIC={best_metrics.get('rank_ic', 0):+.4f}, IC={best_metrics.get('ic', 0):+.4f})",
                    flush=True,
                )
            break

    os.makedirs(checkpoint_dir, exist_ok=True)
    ckpt_path = os.path.join(checkpoint_dir, f"{fold.name}_{mtype}.pt")
    now_str = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    cfg_dict = asdict(config)
    cfg_dict["model_type"] = mtype
    payload = {
        "model_state": best_state,
        "config": cfg_dict,
        "fold": asdict(fold),
        "val_metrics": best_metrics,
        "num_features": n_feat,
        "n_params": n_params,
        "device_trained": device.type + ("_bf16" if use_amp else ""),
        "created_at": now_str,
    }
    torch.save(payload, ckpt_path)

    if fold.name.startswith("prod_") and fold.name != "prod_latest":
        latest_path = os.path.join(checkpoint_dir, f"prod_latest_{mtype}.pt")
        latest_payload = dict(payload)
        latest_payload["alias_of"] = fold.name
        torch.save(latest_payload, latest_path)

    sync_checkpoints_registry(checkpoint_dir)

    return {
        "model_type": mtype,
        "fold": fold.name,
        "checkpoint": ckpt_path,
        "n_params": n_params,
        "device_trained": device.type + ("_bf16" if use_amp else ""),
        "train_samples": int(len(train_idx)),
        "val_samples": int(len(val_idx)),
        "best_val_metrics": best_metrics,
        "elapsed_sec": round(time.time() - t_fold_start, 2),
        "history": history,
    }


def predict_oos_universe_store(
    ckpt_path: str,
    model_type: str,
    store: GPUFeatureStore,
    indices: np.ndarray,
    batch_size: int = 4096,
) -> Tuple[np.ndarray, np.ndarray]:
    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    cfg = ckpt.get("config", {})
    n_feat = int(ckpt.get("num_features") or NUM_FEATURES)
    model = build_model(
        model_type=model_type,
        num_features=n_feat,
        hidden_dim=int(cfg.get("hidden_dim", 128)),
        num_layers=int(cfg.get("num_layers", 2)),
        seq_len=int(cfg.get("seq_len", 30)),
        dropout=float(cfg.get("dropout", 0.25)),
        patch_len=int(cfg.get("patch_len", 5)),
        patch_stride=int(cfg.get("patch_stride", 3)),
        nhead=int(cfg.get("nhead", 4)),
    ).to(store.device)
    model.load_state_dict(ckpt["model_state"])
    return _predict_store_indices(model, store, indices, batch_size=batch_size, use_amp=False)


def predict_watchlist_walkforward_v2(
    watchlist_dfs: Dict[str, pd.DataFrame],
    fold_results: List[Dict],
    config: HighFlyerV2Config,
    market_regime_df: Optional[pd.DataFrame],
    sector_rel_map: Optional[Dict[str, pd.DataFrame]],
    intraday_map: Optional[Dict[str, pd.DataFrame]],
    model_type: str,
) -> Dict[str, pd.DataFrame]:
    device = resolve_torch_device("cpu")
    loaded_models: List[Tuple[FoldSpec, nn.Module]] = []

    for res in fold_results:
        ckpt = torch.load(res["checkpoint"], map_location=device, weights_only=False)
        fold_spec = FoldSpec(**ckpt["fold"])
        cfg = ckpt.get("config", {})
        n_feat = int(ckpt.get("num_features") or NUM_FEATURES)
        model = build_model(
            model_type=model_type,
            num_features=n_feat,
            hidden_dim=int(cfg.get("hidden_dim", config.hidden_dim)),
            num_layers=int(cfg.get("num_layers", config.num_layers)),
            seq_len=int(cfg.get("seq_len", config.seq_len)),
            dropout=float(cfg.get("dropout", config.dropout)),
            patch_len=int(cfg.get("patch_len", config.patch_len)),
            patch_stride=int(cfg.get("patch_stride", config.patch_stride)),
            nhead=int(cfg.get("nhead", config.nhead)),
        ).to(device)
        model.load_state_dict(ckpt["model_state"])
        model.eval()
        loaded_models.append((fold_spec, model))

    out_dfs: Dict[str, pd.DataFrame] = {}
    for code, df in watchlist_dfs.items():
        if df is None or len(df) < 40:
            continue
        work = df.copy().reset_index(drop=True)
        work["pred_alpha"] = np.nan
        work["pred_prob"] = np.nan
        work["oos_fold"] = ""

        seqs, idxs = build_stock_inference_sequences_v2(
            df=work,
            market_regime_df=market_regime_df,
            sector_rel_df=(sector_rel_map or {}).get(code),
            intraday_df=(intraday_map or {}).get(code),
            seq_len=config.seq_len,
            z_norm_window=config.z_norm_window,
            clip_z=config.clip_z,
            use_intraday=config.use_intraday_features,
        )
        if len(seqs) == 0:
            out_dfs[code] = work
            continue

        bar_dates = pd.to_datetime(work.loc[idxs, "date"]).dt.strftime("%Y-%m-%d").to_numpy()
        with torch.no_grad():
            for fold_spec, model in loaded_models:
                mask = (bar_dates >= fold_spec.oos_start) & (bar_dates <= fold_spec.oos_end)
                if not np.any(mask):
                    continue
                bx = seqs[mask].to(device)
                pa, pl = model(bx)
                target_rows = idxs[mask]
                work.loc[target_rows, "pred_alpha"] = pa.cpu().numpy()
                work.loc[target_rows, "pred_prob"] = torch.sigmoid(pl).cpu().numpy()
                work.loc[target_rows, "oos_fold"] = fold_spec.name

        out_dfs[code] = work
    return out_dfs
