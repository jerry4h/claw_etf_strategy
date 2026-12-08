# v4.7 全天双线 A/B 决战与全隐患消除终极报告

- **完成时间**：2026-12-04 14:04:52
- **最终裁决**：**GO (B_5etf)**
- **生产安全边界**：生产仓库 `/home/ubuntu/claw_etf_strategy`（`main` 分支）**零改动**；全部产物位于独立工作树 `/home/ubuntu/claw_etf_strategy_v47`（分支 `feat/v4.7-candidate`）。

---

## 一、双线冠军 vs v4.6 生产基线 — 六大预注册硬门禁决战表

| 硬门禁项 | 预注册门槛 | v4.6 生产基线 | Track A 冠军 (6-ETF 含 511880) | Track B 冠军 (5-ETF 原池) |
|---|---|---:|---:|---:|
| **日频 MaxDD (T+1 10bp+漂移)** | ≤ 7.00% | 7.87% (`2026-03-23`) | **6.14%** (`2020-02-03`) ✅ PASS | **6.08%** (`2018-02-09`) ✅ PASS |
| **T+1 10bp 真实 Sharpe** | ≥ 1.407 | 1.4272 | **1.4814** ✅ PASS | **1.5055** ✅ PASS |
| **T+1 10bp 年化 / 日频 Calmar** | 参考 | 14.80% / 1.88 | **14.19% / 2.31** | **14.38% / 2.37** |
| **7-seed 全情景对抗 (`--corr`)** | PASS & ≤12% | PASS (`11.63%`) | **PASS (11.63%)** ✅ PASS | **PASS (11.63%)** ✅ PASS |
| **200-path 三通道 OOS** | `TRUE_ROBUST` | 基线 | **`TRUE_ROBUST`** ✅ PASS | **`TRUE_ROBUST`** ✅ PASS |
| **分段 (13-18 / 19-26) & 20bp** | ≥1.0 & ≥1.25 | 1.18 / 1.58 / 1.36 | **1.14 / 1.70 / 1.40** ✅ PASS | **1.18 / 1.71 / 1.42** ✅ PASS |
| **`--verify` & `pytest`** | Δ=0 & 全绿 | — | ✅ PASS | ✅ PASS |
| **综合门禁裁决** | 6/6 PASS | 生产基线 | **🏆 GO** | **🏆 GO** |

---

## 二、滑点压力测试与 Walk-Forward 滚动样本外检验

| 模型 | 5bp Sharpe | 10bp Sharpe | 20bp Sharpe | 30bp Sharpe | 2014–16 Sh | 2017–19 Sh | 2020–22 Sh | 2023–26 Sh |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `v4.6 生产基线` | 1.462 | 1.427 | 1.356 | 1.285 | 1.66 | 1.51 | 0.90 | 1.79 |
| `Track A (6-ETF)` | 1.523 | 1.481 | 1.398 | 1.314 | 1.61 | 1.55 | 0.91 | 1.96 |
| `Track B (5-ETF)` | 1.546 | 1.506 | 1.425 | 1.343 | 1.67 | 1.56 | 0.93 | 1.97 |

### 6-ETF 低风险防御资产 2020–2026 子样本对照（511880 银华日利 vs 511360 短融ETF）
- **`511880.SH` 银华日利**：Sharpe `1.422`，日频 MaxDD `5.70%`，年化 `13.87%`
- **`511360.SH` 短融ETF**：Sharpe `1.422`，日频 MaxDD `5.70%`，年化 `13.87%`

---

## 三、冠军核心配置参数

- **Track A (6-ETF) 冠军** (`A_6etf_054_qdii358`): `{"cash_etf_enabled": true, "cash_base_ratio": 0.0, "vol_defense_mode": "offensive_blend", "vol_blend_alpha": 0.65, "bond_stress_enabled": false, "bond_stress_mom_window": 8, "bond_stress_mom_threshold": 0.0, "bond_stress_dd_window": 26, "bond_stress_dd_threshold": 0.015, "bond_stress_shift": 0.0, "pvd_gate_mode": "legacy", "def_alloc": 0.35, "step_low": 0.075, "step_high": 0.38, "max_def": 0.83, "qdii_premium_enabled": true, "qdii_premium_tiers": [[0.03, 0.25], [0.05, 0.5], [0.08, 0.75]]}`
- **Track B (5-ETF) 冠军** (`B_5etf_037_qdii358`): `{"cash_etf_enabled": false, "vol_defense_mode": "offensive_blend", "vol_blend_alpha": 0.6, "bond_stress_enabled": false, "bond_stress_mom_window": 8, "bond_stress_mom_threshold": 0.0, "bond_stress_dd_window": 26, "bond_stress_dd_threshold": 0.015, "bond_stress_shift": 0.0, "bond_stress_5etf_hl_cap": 0.9, "pvd_gate_mode": "legacy", "def_alloc": 0.35, "step_low": 0.075, "step_high": 0.38, "max_def": 0.83, "qdii_premium_enabled": true, "qdii_premium_tiers": [[0.03, 0.25], [0.05, 0.5], [0.08, 0.75]]}`

---

## 四、实盘一致性 (`rebalance_live.py --verify`) 与回归测试

- **Pytest**：`...............                                                          [100%]
15 passed in 19.69s`
- **Track A `--verify`**：`PASS`
- **Track B `--verify`**：`PASS`
