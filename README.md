# 幻方量化模型训练 V2 — 纯数据 CSI800 (`Hiflyer-V2-CSI-800-4Model`)

在 `highflyer_v1`（沪深 300 / 20 通道 / `hidden_dim=64` / CPU / Port 5004）的基础上全面升级，运行端口 **`5005`**。

## 核心升级

1. **扩大样本量与消除幸存者偏差**：
   - 训练池扩至 **中证 800（活跃 800 只）+ 18 期历史半年度 PIT 快照并集（1,393 只）+ 250 只历史退市名单**，构建 **`1,918,454` 条样本**（`2018-03-19 ~ 2026-12-11`，`2,121` 个交易日，含 **`243` 只历史退市股 / `287,120` 条样本**）。
   - 9 只自选股全程严格隔离用于双重样本外（Double-OOS）验证。
   - 使用 Parquet 本地高速缓存（`data/cache/`，不随仓库提交，运行 `sync_data.py` 自动重建）。

2. **市场环境与多尺度特征（42 维严格因果通道）**：
   - `20` 维纯日线量价 + `2` 维真实换手率 + `6` 维大盘环境（沪深 300 收益/波动、上证+深成总成交额比、中证 500−沪深 300 风格差）+ `4` 维 Leave-One-Out 行业相对强弱 + `8` 维 `midfreq_t0` 30m/60m 日内分布融合特征 + `2` 维可用性掩码。
   - 严格因果性单元测试：`max |feats[:120] - shocked_feats[:120]| = 0.00000000e+00`。

3. **四架构 `hidden_dim=128` 对比与 Ensemble 集成**：
   - `GRU_ATTN`（245,891 参数）：2 层 GRU + 时序注意力 + 末步残差
   - `Causal TCN`（435,714 参数）：4 层因果膨胀一维卷积（dilation `1,2,4,8`）
   - `Patch-Transformer`（479,171 参数）：Conv1d 时序切片 Tokenize + Pre-LN 因果多头注意力
   - `AlphaNet`（495,250 参数）：多窗口并行金融时序算子 + 隐因子成对滚动相关性 + 残差 MLP
   - `Ensemble`（1,656,026 参数）：严格基于验证集 RankIC 权重的截面标准化集成

4. **异构硬件加速（Intel Core Ultra 9 285H）**：
   - **训练端**：Python 3.13 + **PyTorch `2.16.0+xpu`** → **Intel Arc 140T GPU (16GB)**（特征张量整块 `471.88 MB` 驻留显存 + BF16 AMP）
   - **推理端**：通过 `torch.export.export` + `ov.convert_model` 导出静态 `batch=64` FP16 **OpenVINO IR**（4 个模型合计 **`5.013 MB`**）→ **Intel AI Boost NPU** 低功耗全市场扫描

5. **实盘模拟与实时监控（Port `5005`）**：
   - `¥1,000,000` 共享资金池，**均分槽位**（`max_positions=10`，单股上限 `¥10万`，压低单票风险）。
   - **`A1 + B3` 风控与降换手规则**：`min_holding_days=5`、`exit_rank_pct=0.35`、`max_holding_days=15`；默认启用 **中证 800 `MA60`** 宏观防熊（关闭易抖动的 `MA20`），跌破 `MA60` 时开启 `bear_force_trim` 强制减仓至最多 **`2` 仓（≤ 20% 仓位）**。
   - **盘中每小时风险守护**（硬止损 / 止盈 / 追踪回撤保盈，盘中不提前换仓）+ 尾盘 **`14:48~15:02`** 调仓 + **`15:05+`** 收盘日报微信推送。
   - 顶部 **1.5 秒实时进度条**（`/api/progress`），支持下载与训练阶段进度、速度、ETA 与日志查看。

---

## 2021~2026 严格 Time-OOS 实测结果（`1,440` 个交易日）

| 模型 | 参数量 | XPU 训练耗时 | ALL OOS IC / RankIC / Q5-Q1 | 仅活跃中证800 IC / RankIC / Q5-Q1 | 9股 Double-OOS（基准 `+136.74%`） | 集成权重 |
|---|---:|---:|---:|---:|---:|---:|
| V1 基线 (`GRU_ATTN`, 沪深300, h=64) | 62,147 | — | `+0.0258` / `+0.0296` / `+0.292%` | — | `+1.30%` / `+19.39%` | — |
| `GRU_ATTN` | 245,891 | `828.9s` | `+0.0951` / `+0.0529` / `+0.931%` | `+0.0423` / `+0.0401` / `+0.428%` | `+57.13%` | `0.2354` |
| `Causal TCN` | 435,714 | `4886.8s` | `+0.0813` / `+0.0450` / `+0.847%` | `+0.0349` / `+0.0343` / `+0.379%` | `+36.79%` | `0.2771` |
| `Patch-Transformer` | 479,171 | `955.7s` | `+0.0910` / `+0.0415` / `+0.748%` | `+0.0315` / `+0.0293` / `+0.268%` | `+42.84%` | `0.2052` |
| `AlphaNet` | 495,250 | `248.2s` | `+0.1043` / `+0.0548` / `+0.958%` | `+0.0478` / `+0.0437` / `+0.463%` | `+121.31%` | `0.2824` |
| **`Ensemble` (Val RankIC加权)** | 1,656,026 | — | **`+0.1094` / `+0.0604` / `+1.018%`** | 全部 4 架构 6/6 年 RankIC 全正 | `+83.68%` | **BLEND** |

- **异构推理基准（`prod_latest` `800` 股扫描）**：PyTorch XPU 4 模型合计 `51.96 ms` | OpenVINO GPU `58.11 ms` | **Intel AI Boost NPU `270.50 ms`**（全部 `RankCorr ≥ 0.99999`）。
- **`prod_202612` 生产权重**（`Train 2018-01-01 ~ 2026-06-29` | `Val 2026-06-30 ~ 2026-12-02` | `OOS ≥ 2026-12-12`）：`GRU_ATTN` Val IC `+0.0637` / Q5-Q1 `+0.803%`，`TCN` Val IC `+0.0441` / Q5-Q1 `+0.220%`，`AlphaNet` Val IC `+0.0174` / RankIC `-0.0185`，`Patch-Transformer` Val IC `+0.0124` / RankIC `-0.0278`。

---

## 快速使用

```powershell
# 0. 安装 Python 3.13 + PyTorch XPU + OpenVINO 依赖
py -3.13 -m venv .venv
.venv\Scripts\python.exe -m pip install torch --index-url https://download.pytorch.org/whl/xpu
.venv\Scripts\python.exe -m pip install -r requirements.txt

# 1. 同步 CSI800 + 历史 PIT 快照 + 退市股 + 大盘指数 + 融合 midfreq_t0 30m/60m
.venv\Scripts\python.exe sync_data.py --start_date 2018-01-01 --freq semi

# 2. 训练并系统对比 4 架构 + 集成（Walk-Forward 3 折）
.venv\Scripts\python.exe train_and_compare.py --models all --hidden 128 --epochs 14

# 3. 训练最新生产权重 (--prod)
.venv\Scripts\python.exe train_and_compare.py --models alphanet,gru_attn,patch_transformer,tcn --hidden 128 --epochs 14 --prod

# 4. 导出 OpenVINO IR 并在 Intel AI Boost NPU 上运行基准测试
.venv\Scripts\python.exe export_openvino.py --models all --ckpt prod_latest --batch 64

# 5. 使用 NPU 低功耗扫描全池 CSI 800
.venv\Scripts\python.exe scan_market_npu.py --device NPU --model ensemble

# 6. 启动 Web 监控终端 (Port 5005)
.venv\Scripts\python.exe start_dashboard.py
```

> **说明**：本项目仅用于量化模型研究与模拟盘验证，不构成任何投资建议。微信推送配置请通过 Web 终端或本地 `data/paper_config.json` 设置（已被 `.gitignore` 忽略）。
