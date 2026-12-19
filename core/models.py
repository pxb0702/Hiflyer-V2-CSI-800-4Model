"""
PyTorch Sequence Neural Architectures for High-Flyer Pure-Data V2 (highflyer_v2).
Upgraded capacity: hidden_dim=128 default for million-scale CSI 800 + PIT + delisted training.

Four genuinely diverse model families:
1. HighFlyerGRUAttn        (gru_attn)          : Stem -> 2-layer GRU -> Additive Temporal Attention + Last Residual
2. HighFlyerTCN            (tcn)               : Stem -> Causal Dilated 1D ConvNet (d=1,2,4,8) -> Mean/Last Pool
3. HighFlyerPatchTransformer (patch_transformer): Conv1d Patch Tokenizer -> Pre-LN Causal Multi-Head Attention Blocks
4. HighFlyerAlphaNet       (alphanet)          : Quantitative rolling TS operators (mean/std/max/min/delta/decay/zscore/corr) -> ResMLP

All architectures output `(alpha, logit)` with static-shape friendly ops for clean OpenVINO IR / Intel AI Boost NPU export.
Includes `UnrolledGRUAttnExportWrapper` to guarantee bit-equivalent NPU compilation even if a target NPU driver
prefers primitive matmul/sigmoid/tanh graphs over fused `GRU` ONNX nodes.
"""

import math
from typing import Tuple
import torch
import torch.nn as nn
import torch.nn.functional as F


class DualAlphaHead(nn.Module):
    """Predicts standardized cross-sectional expected alpha & outperformance logit."""

    def __init__(self, in_dim: int, hidden_dim: int, dropout: float = 0.25):
        super().__init__()
        self.shared = nn.Sequential(
            nn.LayerNorm(in_dim),
            nn.Dropout(dropout),
            nn.Linear(in_dim, hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout * 0.5),
        )
        self.alpha_head = nn.Linear(hidden_dim, 1)
        self.prob_head = nn.Linear(hidden_dim, 1)

    def forward(self, h: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        z = self.shared(h)
        alpha = self.alpha_head(z).squeeze(-1)
        logit = self.prob_head(z).squeeze(-1)
        return alpha, logit


class HighFlyerGRUAttn(nn.Module):
    """GRU + Additive Temporal Attention + Last-Step Skip Connection (hidden=128 default)."""

    def __init__(
        self,
        num_features: int,
        hidden_dim: int = 128,
        num_layers: int = 2,
        dropout: float = 0.25,
    ):
        super().__init__()
        self.num_features = num_features
        self.hidden_dim = hidden_dim
        self.num_layers = num_layers
        self.stem = nn.Sequential(
            nn.Linear(num_features, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout * 0.5),
        )
        self.gru = nn.GRU(
            input_size=hidden_dim,
            hidden_size=hidden_dim,
            num_layers=num_layers,
            batch_first=True,
            dropout=dropout if num_layers > 1 else 0.0,
        )
        self.attn_proj = nn.Sequential(
            nn.Linear(hidden_dim, max(16, hidden_dim // 2)),
            nn.Tanh(),
            nn.Linear(max(16, hidden_dim // 2), 1),
        )
        self.head = DualAlphaHead(hidden_dim * 2, hidden_dim, dropout=dropout)

    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        h = self.stem(x)
        seq_out, _ = self.gru(h)
        attn_w = F.softmax(self.attn_proj(seq_out), dim=1)
        ctx = torch.sum(attn_w * seq_out, dim=1)
        last = seq_out[:, -1, :]
        return self.head(torch.cat([ctx, last], dim=-1))


class UnrolledGRUAttnExportWrapper(nn.Module):
    """
    Exact weight-equivalent unrolled GRU wrapper for OpenVINO IR / NPU export.
    Replaces fused nn.GRU loop with explicit Linear/Sigmoid/Tanh operations matching PyTorch GRU equations:
      r = sigmoid(x W_ir^T + b_ir + h W_hr^T + b_hr)
      z = sigmoid(x W_iz^T + b_iz + h W_hz^T + b_hz)
      n = tanh(x W_in^T + b_in + r * (h W_hn^T + b_hn))
      h' = (1 - z) * n + z * h
    """

    def __init__(self, src: HighFlyerGRUAttn):
        super().__init__()
        self.stem = src.stem
        self.attn_proj = src.attn_proj
        self.head = src.head
        self.hidden_dim = src.hidden_dim
        self.num_layers = src.num_layers

        for layer in range(src.num_layers):
            w_ih = getattr(src.gru, f"weight_ih_l{layer}").detach().clone()
            w_hh = getattr(src.gru, f"weight_hh_l{layer}").detach().clone()
            b_ih = getattr(src.gru, f"bias_ih_l{layer}").detach().clone()
            b_hh = getattr(src.gru, f"bias_hh_l{layer}").detach().clone()
            self.register_buffer(f"w_ih_{layer}", w_ih.t().contiguous())
            self.register_buffer(f"w_hh_{layer}", w_hh.t().contiguous())
            self.register_buffer(f"b_ih_{layer}", b_ih)
            self.register_buffer(f"b_hh_{layer}", b_hh)

    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        cur = self.stem(x)  # [B, L, H]
        seq_len = cur.shape[1]
        bsz = cur.shape[0]
        h_dim = self.hidden_dim

        for layer in range(self.num_layers):
            w_ih = getattr(self, f"w_ih_{layer}")
            w_hh = getattr(self, f"w_hh_{layer}")
            b_ih = getattr(self, f"b_ih_{layer}")
            b_hh = getattr(self, f"b_hh_{layer}")

            gi_all = torch.matmul(cur, w_ih) + b_ih  # [B, L, 3H]
            h = torch.zeros((bsz, h_dim), dtype=cur.dtype, device=cur.device)
            outputs = []
            for t in range(seq_len):
                gi = gi_all[:, t, :]
                gh = torch.matmul(h, w_hh) + b_hh
                i_r, i_z, i_n = gi[:, :h_dim], gi[:, h_dim : 2 * h_dim], gi[:, 2 * h_dim :]
                h_r, h_z, h_n = gh[:, :h_dim], gh[:, h_dim : 2 * h_dim], gh[:, 2 * h_dim :]
                r = torch.sigmoid(i_r + h_r)
                z = torch.sigmoid(i_z + h_z)
                n = torch.tanh(i_n + r * h_n)
                h = (1.0 - z) * n + z * h
                outputs.append(h.unsqueeze(1))
            cur = torch.cat(outputs, dim=1)

        attn_w = F.softmax(self.attn_proj(cur), dim=1)
        ctx = torch.sum(attn_w * cur, dim=1)
        last = cur[:, -1, :]
        return self.head(torch.cat([ctx, last], dim=-1))


class CausalConvBlock(nn.Module):
    def __init__(self, channels: int, kernel_size: int = 3, dilation: int = 1, dropout: float = 0.2):
        super().__init__()
        self.pad = (kernel_size - 1) * dilation
        self.conv1 = nn.Conv1d(channels, channels, kernel_size, dilation=dilation, padding=0)
        self.norm1 = nn.GroupNorm(1, channels)
        self.conv2 = nn.Conv1d(channels, channels, kernel_size, dilation=dilation, padding=0)
        self.norm2 = nn.GroupNorm(1, channels)
        self.drop = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = F.pad(x, (self.pad, 0))
        out = F.gelu(self.norm1(self.conv1(out)))
        out = self.drop(out)
        out = F.pad(out, (self.pad, 0))
        out = F.gelu(self.norm2(self.conv2(out)))
        return x + self.drop(out)


class HighFlyerTCN(nn.Module):
    """Causal Dilated Temporal Convolutional Network (receptive field >= 61 days for 4 blocks)."""

    def __init__(
        self,
        num_features: int,
        hidden_dim: int = 128,
        num_layers: int = 4,
        dropout: float = 0.25,
    ):
        super().__init__()
        n_blocks = max(3, num_layers)
        self.stem = nn.Sequential(
            nn.Linear(num_features, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU(),
        )
        self.blocks = nn.ModuleList([
            CausalConvBlock(hidden_dim, kernel_size=3, dilation=2 ** i, dropout=dropout * 0.5)
            for i in range(n_blocks)
        ])
        self.head = DualAlphaHead(hidden_dim * 2, hidden_dim, dropout=dropout)

    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        h = self.stem(x).transpose(1, 2)  # [B, H, L]
        for blk in self.blocks:
            h = blk(h)
        last = h[:, :, -1]
        mean_pool = h.mean(dim=-1)
        return self.head(torch.cat([mean_pool, last], dim=-1))


class ExplicitMHAEncoderBlock(nn.Module):
    """
    Pre-LN Transformer Encoder Block using explicit Q/K/V MatMul + Softmax attention.
    Compiles cleanly to OpenVINO IR & Intel AI Boost NPU with zero fused-op warnings.
    """

    def __init__(self, d_model: int, nhead: int = 4, ff_mult: int = 2, dropout: float = 0.2):
        super().__init__()
        assert d_model % nhead == 0, "d_model must be divisible by nhead"
        self.d_model = d_model
        self.nhead = nhead
        self.head_dim = d_model // nhead
        self.scale = 1.0 / math.sqrt(self.head_dim)

        self.norm1 = nn.LayerNorm(d_model)
        self.qkv = nn.Linear(d_model, d_model * 3)
        self.out_proj = nn.Linear(d_model, d_model)
        self.attn_drop = nn.Dropout(dropout)
        self.proj_drop = nn.Dropout(dropout)

        self.norm2 = nn.LayerNorm(d_model)
        self.ff = nn.Sequential(
            nn.Linear(d_model, d_model * ff_mult),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(d_model * ff_mult, d_model),
            nn.Dropout(dropout),
        )

    def forward(self, x: torch.Tensor, causal_bias: torch.Tensor) -> torch.Tensor:
        # x: [B, P, D], causal_bias: [1, 1, P, P]
        b, p, d = x.shape
        h = self.norm1(x)
        qkv = self.qkv(h).view(b, p, 3, self.nhead, self.head_dim).permute(2, 0, 3, 1, 4)
        q, k, v = qkv[0], qkv[1], qkv[2]  # [B, H, P, Dh]
        scores = torch.matmul(q, k.transpose(-2, -1)) * self.scale
        scores = scores + causal_bias
        attn = F.softmax(scores, dim=-1)
        attn = self.attn_drop(attn)
        ctx = torch.matmul(attn, v).transpose(1, 2).contiguous().view(b, p, d)
        x = x + self.proj_drop(self.out_proj(ctx))
        x = x + self.ff(self.norm2(x))
        return x


class HighFlyerPatchTransformer(nn.Module):
    """
    Patch-Transformer (PatchTST-inspired channel-mixing temporal patch architecture).
    Uses Conv1d patch embedding (fast & NPU-friendly) + causal Pre-LN Transformer blocks.
    """

    def __init__(
        self,
        num_features: int,
        hidden_dim: int = 128,
        num_layers: int = 3,
        seq_len: int = 30,
        patch_len: int = 5,
        patch_stride: int = 3,
        nhead: int = 4,
        dropout: float = 0.25,
    ):
        super().__init__()
        self.seq_len = seq_len
        self.patch_len = min(patch_len, seq_len)
        self.patch_stride = patch_stride
        self.num_patches = ((seq_len - self.patch_len) // patch_stride) + 1

        self.patch_embed = nn.Conv1d(
            in_channels=num_features,
            out_channels=hidden_dim,
            kernel_size=self.patch_len,
            stride=patch_stride,
        )
        self.patch_norm = nn.LayerNorm(hidden_dim)
        self.pos_emb = nn.Parameter(torch.randn(1, self.num_patches, hidden_dim) * 0.02)
        self.drop = nn.Dropout(dropout * 0.5)

        mask = torch.triu(torch.full((self.num_patches, self.num_patches), -1e4), diagonal=1)
        self.register_buffer("causal_bias", mask.view(1, 1, self.num_patches, self.num_patches))

        self.blocks = nn.ModuleList([
            ExplicitMHAEncoderBlock(hidden_dim, nhead=nhead, ff_mult=2, dropout=dropout)
            for _ in range(max(2, num_layers))
        ])
        self.final_norm = nn.LayerNorm(hidden_dim)
        self.attn_pool = nn.Sequential(
            nn.Linear(hidden_dim, max(16, hidden_dim // 2)),
            nn.Tanh(),
            nn.Linear(max(16, hidden_dim // 2), 1),
        )
        # Also include last-day raw snapshot skip connection for sharp short-term timing
        self.last_skip = nn.Linear(num_features, hidden_dim // 2)
        self.head = DualAlphaHead(hidden_dim * 2 + hidden_dim // 2, hidden_dim, dropout=dropout)

    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        # x: [B, L, F]
        tokens = self.patch_embed(x.transpose(1, 2)).transpose(1, 2)  # [B, P, H]
        p = tokens.shape[1]
        h = self.drop(self.patch_norm(tokens) + self.pos_emb[:, :p, :])
        cb = self.causal_bias[:, :, :p, :p]
        for blk in self.blocks:
            h = blk(h, cb)
        h = self.final_norm(h)
        aw = F.softmax(self.attn_pool(h), dim=1)
        ctx = torch.sum(aw * h, dim=1)
        last_patch = h[:, -1, :]
        skip = F.gelu(self.last_skip(x[:, -1, :]))
        return self.head(torch.cat([ctx, last_patch, skip], dim=-1))


class AlphaNetResBlock(nn.Module):
    def __init__(self, dim: int, dropout: float = 0.25):
        super().__init__()
        self.block = nn.Sequential(
            nn.LayerNorm(dim),
            nn.Linear(dim, dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(dim, dim),
            nn.Dropout(dropout * 0.5),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x + self.block(x)


class HighFlyerAlphaNet(nn.Module):
    """
    AlphaNet-style Quantitative Factor Extraction Network.
    Applies parallel multi-window financial time-series primitives:
      - ts_mean, ts_std, ts_max, ts_min, ts_delta, ts_decay_linear, ts_zscore over windows [5, 10, 20, seq_len]
      - pairwise cross-feature rolling correlations (ts_corr) on learned latent factors over [10, 20]
    All operators are vectorized static-shape tensor ops (no Python loops over samples, 100% NPU-ready).
    """

    def __init__(
        self,
        num_features: int,
        hidden_dim: int = 128,
        num_layers: int = 2,
        seq_len: int = 30,
        proj_dim: int = 12,
        dropout: float = 0.25,
    ):
        super().__init__()
        self.windows = [w for w in (5, 10, 20, seq_len) if w <= seq_len]
        if seq_len not in self.windows:
            self.windows.append(seq_len)
        self.corr_windows = [w for w in (10, 20) if w <= seq_len]

        self.factor_proj = nn.Sequential(
            nn.Linear(num_features, proj_dim),
            nn.LayerNorm(proj_dim),
            nn.Tanh(),
        )
        self.proj_dim = proj_dim

        # Pre-register linear decay weights for each window
        for w in self.windows:
            wt = torch.arange(1, w + 1, dtype=torch.float32)
            wt = (wt / wt.sum()).view(1, w, 1)
            self.register_buffer(f"decay_w_{w}", wt)

        # Upper-triangle flat indices for pairwise correlation matrix [proj_dim x proj_dim]
        tri_idx = []
        for i in range(proj_dim):
            for j in range(i + 1, proj_dim):
                tri_idx.append(i * proj_dim + j)
        self.n_pairs = len(tri_idx)
        self.register_buffer("tri_idx", torch.tensor(tri_idx, dtype=torch.long))

        # Raw summary features: last(F) + mean/std/delta over 5d and 20d (6*F) -> 7*F
        raw_summary_dim = num_features * (1 + 2 * 3)
        # Projected TS operators: 7 operators per window * proj_dim
        ts_op_dim = len(self.windows) * 7 * proj_dim
        # Pairwise correlation features across corr_windows
        corr_dim = len(self.corr_windows) * self.n_pairs
        total_in = raw_summary_dim + ts_op_dim + corr_dim

        self.in_norm = nn.LayerNorm(total_in)
        self.in_proj = nn.Sequential(
            nn.Dropout(dropout * 0.5),
            nn.Linear(total_in, hidden_dim * 2),
            nn.GELU(),
        )
        self.res_blocks = nn.ModuleList([
            AlphaNetResBlock(hidden_dim * 2, dropout=dropout)
            for _ in range(max(1, num_layers))
        ])
        self.head = DualAlphaHead(hidden_dim * 2, hidden_dim, dropout=dropout)

    def _window_ops(self, z: torch.Tensor, w: int) -> torch.Tensor:
        seg = z[:, -w:, :]  # [B, w, D]
        mean = seg.mean(dim=1)
        var = ((seg - mean.unsqueeze(1)) ** 2).mean(dim=1)
        std = torch.sqrt(var + 1e-6)
        mx = seg.amax(dim=1)
        mn = seg.amin(dim=1)
        delta = seg[:, -1, :] - seg[:, 0, :]
        decay_w = getattr(self, f"decay_w_{w}")
        decay = (seg * decay_w).sum(dim=1)
        zscore = torch.clamp((seg[:, -1, :] - mean) / (std + 1e-4), -5.0, 5.0)
        return torch.cat([mean, std, mx, mn, delta, decay, zscore], dim=-1)

    def _window_corr(self, z: torch.Tensor, w: int) -> torch.Tensor:
        seg = z[:, -w:, :]  # [B, w, D]
        centered = seg - seg.mean(dim=1, keepdim=True)
        norm = torch.sqrt((centered ** 2).sum(dim=1, keepdim=True) + 1e-6)
        unit = centered / norm  # [B, w, D]
        corr = torch.matmul(unit.transpose(1, 2), unit)  # [B, D, D]
        flat = corr.reshape(corr.shape[0], -1)
        return torch.index_select(flat, dim=1, index=self.tri_idx)

    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        # Raw multi-scale summary over full input features
        raw_feats = [x[:, -1, :]]
        for w in (5, 20):
            seg = x[:, -min(w, x.shape[1]) :, :]
            m = seg.mean(dim=1)
            s = torch.sqrt(((seg - m.unsqueeze(1)) ** 2).mean(dim=1) + 1e-6)
            d = seg[:, -1, :] - seg[:, 0, :]
            raw_feats.extend([m, s, d])

        # Learned latent factor projections -> TS primitives + pairwise correlations
        z = self.factor_proj(x)
        ts_feats = [self._window_ops(z, w) for w in self.windows]
        corr_feats = [self._window_corr(z, w) for w in self.corr_windows]

        feat = torch.cat(raw_feats + ts_feats + corr_feats, dim=-1)
        h = self.in_proj(self.in_norm(feat))
        for blk in self.res_blocks:
            h = blk(h)
        return self.head(h)


def build_model(
    model_type: str,
    num_features: int,
    hidden_dim: int = 128,
    num_layers: int = 2,
    seq_len: int = 30,
    dropout: float = 0.25,
    patch_len: int = 5,
    patch_stride: int = 3,
    nhead: int = 4,
) -> nn.Module:
    mtype = model_type.lower().strip()
    if mtype == "gru_attn":
        return HighFlyerGRUAttn(num_features, hidden_dim=hidden_dim, num_layers=num_layers, dropout=dropout)
    if mtype == "tcn":
        return HighFlyerTCN(num_features, hidden_dim=hidden_dim, num_layers=max(4, num_layers + 2), dropout=dropout)
    if mtype in ("patch_transformer", "transformer"):
        return HighFlyerPatchTransformer(
            num_features,
            hidden_dim=hidden_dim,
            num_layers=max(2, num_layers + 1),
            seq_len=seq_len,
            patch_len=patch_len,
            patch_stride=patch_stride,
            nhead=nhead,
            dropout=dropout,
        )
    if mtype == "alphanet":
        return HighFlyerAlphaNet(
            num_features,
            hidden_dim=hidden_dim,
            num_layers=num_layers,
            seq_len=seq_len,
            dropout=dropout,
        )
    raise ValueError(f"Unsupported model_type: {model_type}")
