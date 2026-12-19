"""
Configuration for High-Flyer Style Pure-Data Quantitative System V2 (highflyer_v2).
Project: 幻方量化模型训练V2 纯数据CSI800 | Port 5005

Key upgrades over V1 (highflyer_v1):
1. Expanded universe: CSI 300 (300) -> CSI 800 (800) + historical PIT snapshots + delisted stocks.
2. Enriched multi-scale features (42 channels): 20 pure OHLCV + 2 turnover + 6 market regime
   + 4 sector relative strength + 8 midfreq_t0 30m/60m intraday distribution + 2 availability masks.
3. Scaled capacity & architecture benchmark: hidden_dim=128 across
   GRU_ATTN / Causal TCN / Patch-Transformer / AlphaNet + Cross-Sectional Ensemble.
4. Heterogeneous Intel acceleration: Python 3.13 + PyTorch XPU (Intel Arc 140T 16GB) training
   + OpenVINO IR export running on Intel AI Boost NPU for low-power full-market scanning.
"""

from dataclasses import dataclass, field
from typing import Any, Dict, List


@dataclass
class HighFlyerV2Config:
    # Capital & Time Window
    initial_cash: float = 100_000.0        # RMB 100,000 per stock (9 stocks = RMB 900,000)
    train_start_date: str = "2018-01-01"   # Extended history for leak-free walk-forward
    eval_start_date: str = "2021-01-01"    # Aligned with V1 / swing_daily / mean_revert

    # Universe & Anti-Survivorship-Bias Controls
    universe_index: str = "csi800"         # "csi800" (CSI 300 + CSI 500)
    include_pit_history: bool = True       # Union of historical CSI 300/500 snapshots (2018~latest)
    include_delisted: bool = True          # Include historical delisted A-shares (outDate >= 2018-01-01)
    max_delisted_stocks: int = 300         # Cap delisted additions for balanced training & sync time
    pit_membership_filter: bool = True     # Filter CSI800 snapshots strictly point-in-time (no future inclusion)
    exclude_watchlist_from_train: bool = True  # Double-OOS: 9 watchlist stocks never seen in training
    pit_snapshot_freq: str = "semi"        # "semi" (2x/yr, ~18 snapshots) or "quarterly" (~36 snapshots)

    # Multi-Scale Pure-Data Sequence & Target Parameters
    seq_len: int = 30                      # Lookback window length (trading days)
    horizon: int = 5                       # Forward excess return prediction horizon (days)
    z_norm_window: int = 60                # Causal rolling z-score window
    clip_z: float = 5.0                    # Outlier clip threshold after normalization
    min_stock_bars: int = 90               # Lower than V1 (120) so shorter-lived delisted stocks can contribute
    use_intraday_features: bool = True     # Fuse midfreq_t0 30m/60m intraday distribution features

    # Model Capacity & Architecture
    model_type: str = "gru_attn"           # "gru_attn", "tcn", "patch_transformer", "alphanet", "ensemble"
    hidden_dim: int = 128                  # Upgraded from 64 -> 128 for million-scale CSI 800 panel
    num_layers: int = 2
    dropout: float = 0.25
    patch_len: int = 5                     # Patch-Transformer patch window length (days)
    patch_stride: int = 3                  # Patch-Transformer stride (30 -> 9 overlapping patches)
    nhead: int = 4                         # Transformer attention heads (128 / 4 = 32 per head)

    # Training Hyperparameters (tuned for Intel Arc 140T 16GB XPU + ~800 stocks/date)
    device: str = "auto"                   # "auto" (prefers xpu -> cpu), "xpu", "cpu"
    use_amp_bf16: bool = True              # Use bfloat16 autocast on XPU if beneficial & supported
    batch_dates: int = 6                   # ~4,000~5,000 samples/step across PIT CSI 800 dates
    epochs: int = 18
    lr: float = 6e-4
    weight_decay: float = 1e-3
    patience: int = 5
    seed: int = 42
    eval_batch_size: int = 4096

    # OpenVINO / NPU Export & Inference
    infer_device: str = "auto"             # "auto" (prefers NPU -> GPU -> CPU), "NPU", "GPU", "CPU"
    ov_batch_size: int = 64                # Static batch size for Intel AI Boost NPU IR compilation
    ov_fp16_compress: bool = True          # Compress IR weights to FP16 for NPU efficiency

    # A-Share Market Microstructure Rules (aligned with V1)
    lot_size: int = 100
    t_plus_one: bool = True
    max_position_pct: float = 0.95
    auto_board_risk_scaling: bool = True

    # Costs & Slippage
    commission_rate: float = 0.0003        # 万三
    min_commission: float = 5.0
    stamp_duty_rate: float = 0.0005        # 卖出 0.05%
    transfer_fee_rate: float = 0.00001     # 0.001%
    slippage_pct: float = 0.0008           # 0.08%

    # Signal Execution & Risk Guard
    entry_score_threshold: float = 0.54
    entry_alpha_threshold: float = 0.0015
    exit_score_threshold: float = 0.46
    min_holding_days: int = 1
    max_holding_days: int = 15
    stop_loss_pct: float = 0.08
    take_profit_pct: float = 0.20
    trailing_activate_pct: float = 0.08
    trailing_drawdown_pct: float = 0.05


MODEL_ARCHS: List[str] = ["gru_attn", "tcn", "patch_transformer", "alphanet"]

SERVER_HOST = "0.0.0.0"
SERVER_PORT = 5005
PROJECT_TITLE = "幻方量化模型训练V2 纯数据CSI800"

DEFAULT_WATCHLIST: List[Dict[str, Any]] = [
    {
        "code": "002463",
        "name": "沪电股份",
        "market": "SZ",
        "desc": "PCB印制电路板龙头 | AI服务器高多层板及新能源汽车车载板核心供应商",
    },
    {
        "code": "688629",
        "name": "华丰科技",
        "market": "SH",
        "desc": "防务与通讯连接器龙头 | 高速背板连接器核心标的，深度受益算力基础设施",
    },
    {
        "code": "002475",
        "name": "立讯精密",
        "market": "SZ",
        "desc": "精密制造与消费电子龙头 | 苹果核心供应链，汽车线束与通信业务多轮驱动",
    },
    {
        "code": "600176",
        "name": "中国巨石",
        "market": "SH",
        "desc": "玻璃纤维全球绝对龙头 | 规模与成本壁垒极高，风电与高端复材需求支撑",
    },
    {
        "code": "600183",
        "name": "生益科技",
        "market": "SH",
        "desc": "覆铜板CCL全球领先 | 高频高速覆铜板技术领先，AI算力及通信升级受益",
    },
    {
        "code": "603986",
        "name": "兆易创新",
        "market": "SH",
        "desc": "存储芯片与MCU龙头 | NOR Flash全球前列，汽车级MCU与DRAM协同布局",
    },
    {
        "code": "601995",
        "name": "中金公司",
        "market": "SH",
        "desc": "头部投行券商旗舰 | 跨境业务与投资银行综合实力卓越，财富管理快速增长",
    },
    {
        "code": "688825",
        "name": "长鑫科技",
        "market": "SH",
        "desc": "存储芯片自主创新核心标的 | 国产DRAM存储产业链核心基石，成长空间广阔",
    },
    {
        "code": "600089",
        "name": "特变电工",
        "market": "SH",
        "desc": "输变电与多晶硅龙头 | 全球特高压核心设备供应商，兼具新能源与煤电双轮驱动",
    },
]
