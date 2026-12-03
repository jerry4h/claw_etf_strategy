# 量化方法论与工程审计报告（2026-12）

## 一、已落地的代码与数据修复

### 1. [P0] 增量更新接入复权因子（`scripts/update_etf_data_tushare.py`）+ 修复 `2026-09-18` 国债 ETF 分红缺口
- **问题根因**：`update_etf_data_tushare.py` 此前仅拉取 `pro.fund_daily()` 未复权收盘价并按锚点比值缩放，未调用 `pro.fund_adj()`。经 Tushare 核查，`511010.SH`（国债 ETF）在 **`2026-09-18`** 发生除息（`adj_factor`: `1.0375 → 1.0421`，分红约 `+0.443%`），导致 `data/all_etfs_nav_latest.csv` 中 `2026-09-18` 起 11 周国债净值被静默压低 `0.443%`（周收益由真实 `+0.105%` 失真为 `-0.337%`）。
- **修复**：
  - 新增 `fetch_adj_daily()`：同时拉取 `fund_daily` 与 `fund_adj`，以 `adj_close = close * adj_factor` 计算缩放比例与增量净值；若 `fund_adj` 缺失则显式抛出 `RuntimeError` 中断，杜绝静默写入未复权数据。
  - 修复 `data/all_etfs_nav_latest.csv` 中 `2026-09-18` 起 11 行国债 ETF 数值（× `1.0421 / 1.0375`）。

### 2. [P0] 消除回测引擎与实盘脚本的口径偏差（`src/backtest.py`）
- **问题根因**：`calculate_volatility_tapered` 在预热首周 `i=14`（`2013-08-30`）输出 `vol=NaN`，导致进攻层评分初始化为 `-np.inf`。`src/backtest.py` 用 `not np.isnan(scores_vec[j])` 过滤时把 `-np.inf` 当成有效分选入进攻 ETF；而 `scripts/rebalance_live.py` 正确跳过并将 100% 仓位分配至防御层，造成 `--verify` 长期存在 `Δ≈0.0064` 漂移。
- **修复**：
  - 将 `src/backtest.py` 中的 `not np.isnan(scores_vec[j])` 改为 `np.isfinite(scores_vec[j])`。
  - 无有效进攻标的时，将 `eff_def_for_alloc = 1.0` 传入 `allocate()`，与 `rebalance_live.py` 100% 对齐。

### 3. [P1] 回测引擎新增自然权重漂移模式（`track_weight_drift=True`）+ 实盘执行审计脚本（`scripts/realistic_execution_eval.py`）
- `run_backtest(..., track_weight_drift=True)` 按每周实际收益更新期末漂移权重，再参与下周 `2.5%` 调仓阈值判断与真实换手费扣减（默认 `False` 以保持历史版本回归测试逐位兼容）。
- 新增 `scripts/realistic_execution_eval.py`，可一键评估任意配置的自然漂移、多档成本、周一开/收盘成交延迟、PVD 消融与 Tapered Vol 滞后影响。

---

## 二、量化诊断核心数据（v4.6，修复国债分红后）

### 1. `2026-08 ~ 2026-11` 回撤归因（高点 `2026-10-09`，区间 MaxDD `5.29%`）
- 核心拖累集中在两周**纳指 + 黄金同步急跌**：
  - `2026-10-23`（组合 `-2.06%`）：纳指 `-4.8%`、黄金 `-4.15%`，当周防御比 `63.1%`；
  - `2026-11-20`（组合 `-3.20%`）：纳指 `-7.0%`、黄金 `-8.45%`，当周防御比仅 `52.5%`（`nasdaq_vol=18.6%` 尚未充分抬升）。
- 未触发 8% 止损线；`2026-11-27` 信号已把防御比例抬升至 `71.4%`（红利低波 37.7% + 国债 33.7%）。

### 2. 自然漂移 & 单边成本敏感性（全样本 2013-08 ~ 2026-11）
| 口径 | 年化 | MaxDD | Sharpe | Calmar | 年化换手 |
|---|---:|---:|---:|---:|---:|
| Baseline (0.5bp, no drift) | 14.75% | 5.76% | 1.526 | 2.56 | — |
| Drift + 0.5bp | 14.78% | 5.73% | 1.530 | 2.58 | 5.59x |
| Drift + 5bp | 14.49% | 5.74% | 1.497 | 2.53 | 5.59x |
| Drift + 10bp | 14.17% | 5.74% | 1.460 | 2.47 | 5.59x |
| Drift + 20bp | 13.54% | 5.75% | 1.385 | 2.35 | 5.59x |

结论：自然权重漂移本身对指标影响极小，策略对 10~20bp 真实交易成本具备较强韧性。

### 3. 周五信号 → 周一实盘成交延迟（2019-02 ~ 2026-11，全 5 ETF 日线齐全）
| 执行方式 | 年化 | MaxDD | Sharpe | Calmar |
|---|---:|---:|---:|---:|
| 周五收盘（回测假设 T+0） | 17.14% | 5.29% | 1.700 | 3.24 |
| **下周一开盘成交（实盘上午）** | **17.70%** | **6.21%** | **1.523** | **2.85** |
| 下周一收盘成交（实盘尾盘） | 17.25% | 7.86% | 1.355 | 2.19 |

结论：**回测 T+0 假设高估 Sharpe 约 0.18~0.35、低估 MaxDD 约 0.9~2.6pp**；实盘执行上，**周一开盘显著优于周一收盘**。

### 4. 需谨慎评估的两项策略级遗留项（未静默修改，避免破坏 v4.6 对抗标定）
1. **`calculate_volatility_tapered` 隐性滞后 1 周**：因使用 `pct_change().values`（首行 `NaN` 导致索引偏移 +1）仍切片 `w_rets[i-window:i]`，比 `calculate_volatility` 固定多滞后 1 周。直接去掉滞后在 `2026-08~11` 样本外可小幅压低回撤（`5.29% → 5.04%`），但在 `2018-10-12` 单周会从黄金切到中证 500 导致全样本 MaxDD 升至 `9.06%`。若要修复，必须在 v4.7 走完整对抗重标定。
2. **PVD 门控口径**：当前检查全 5 只 ETF 原始动量 `#1 − #2 < 0.05`（禁用 PVD 后全样本 Sharpe `1.526 → 1.468`，MaxDD `5.76% → 5.85%`）。建议在下一轮迭代（v4.7）里作为独立课题走 E2/E3 门禁评估是否简化或改为进攻层 `#2 − #3` 得分差。

---

## 三、日粒度 MaxDD 接入（2026-12-03 补充）

- **问题**：原回测与看板仅按周五快照计算周粒度 MaxDD（`5.76%`），完全掩盖周内急跌。
- **修复**：
  - 构建全样本日频复权净值 `data/all_etfs_daily_nav.csv`（`2013-07-29 ~ 2026-11-27`，3,242 交易日，全 5 ETF 乘 `fund_adj`，红利低波上市前由 `H20269.CSI` 回填）。
  - `src/backtest.py` 新增 `compute_daily_nav_curve()`，在 `BacktestResult` 输出 `daily_nav_series` 及 `daily_max_drawdown` / `daily_current_drawdown` / `daily_calmar_ratio`。
  - `scripts/gen_dashboard.py` 与 `scripts/run_backtest.py` 切换为日粒度 MaxDD 为主指标；`scripts/weekly_refresh.py` 新增 `step2b_update_daily_nav()` 自动增量维护。
- **日频 vs 周频真实对照（`v4.6`）**：
  - 全样本 MaxDD：**8.17%**（`2026-03-23`）vs 周频 `5.76%`（+2.41pp）
  - 当前回撤（`2026-11-27`）：**6.02%** vs 周频 `5.05%`
  - 近 3 月最大回撤：**7.18%** vs 周频 `5.29%`
  - Calmar：**1.81** vs 周频 `2.57`
