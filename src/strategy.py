"""Strategy logic -- scoring, selection, defense ratio, allocation, rebalance/stop-loss checks.

v3.1 (C1 optimal + dynamic margin):
  - ENABLED:  inv_vol_allocation (D6), max_single_alloc cap (D2B), overflow_to_defense_only
  - DISABLED: tiered stop loss (D1), ptiered stop loss (Phase A-2), stateful stop loss,
              individual momentum filter (D4), softmax allocation (D5),
              dynamic weights (D1), constituent signals (T32), regime classifier (T35)

Legacy/disabled feature implementations are in src/legacy/ and re-exported
from this module for backward compatibility with backtest.py and tests.
"""

from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd
import yaml


@dataclass
class StrategyConfig:
    """Strategy parameters loaded from YAML."""

    # 策略标识
    name: str = "虾池ETF轮动 v3.1"
    version: str = "3.1"

    # 评分权重
    mom_w: float = 1.0       # 4周动量权重
    vol_w: float = 1.10       # 20周波动率权重

    # 选股
    top_n: int = 2            # 选几只进攻 ETF
    score_margin: float = 0.02     # TOP_N 分数差距门槛（防噪声换仓）
    trend_confirm_weeks: int = 0  # 趋势确认：候选对连续N周一致才切换（0=关闭）
    dynamic_margin_sensitivity: float = 1.0  # 动态margin灵敏度（0=关闭）
    dynamic_margin_window: int = 4           # 动态margin回看窗口（周）

    # v4.0 Vol Taper: 扩大窗口+边界渐退(鲁棒模式,降低 sigma 轴脆弱性)
    vol_taper_enabled: bool = False   # 默认关,保持 rolling(11)
    vol_taper_window: int = 14        # 扩大后的波动率窗口(周)
    vol_taper_len: int = 5            # 最老 N 周线性降权
    vol_taper_lag_fix: bool = False   # v4.7: 修复 tapered_vol 隐性 1 周滞后

    # v4.0 EWMA 因子（消除 rolling 窗口截断跳变，前端平滑）
    ewma_factors_enabled: bool = False  # 默认关，不改 v3.1 因子行为
    ewma_mom_halflife: int = 8          # EWMA 动量半衰期(周)
    ewma_vol_halflife: int = 11         # EWMA 波动率半衰期(周)

    # v4.0 SNR 自适应（信噪比检测器：高波动/低区分时自动减少活跃度）
    snr_adaptive_enabled: bool = False  # 默认关，不改 v3.1 行为
    snr_ewma_halflife: int = 8          # EWMA 半衰期(周)，越大越平滑
    snr_vol_baseline: float = 0.18      # 基线年化波动率(纳指历史中位数~18%)

    # 因子窗口
    mom_window: int = 6       # P2 fix: was 4, matched to YAML default
    vol_window: int = 11      # P2 fix: was 20, matched to YAML default
    pe_window_years: int = 5

    # 防御参数
    def_alloc: float = 0.25   # 基准防御比例
    step_low: float = 0.15    # vol 三段式下限
    step_high: float = 0.35   # vol 三段式上限
    max_def: float = 0.95     # 极限防御比例
    hongli_ratio: float = 0.50  # 防御层中红利低波占比

    # Layer 3.5: 危机相关性收敛保护
    crisis_corr_window: int = 26        # 滚动窗口(周)
    crisis_corr_threshold: float = 0.60  # 相关性触发阈值
    crisis_corr_slope: float = 1.875     # 线性斜率
    crisis_corr_max_boost: float = 0.15  # 最大防御加成(pp)
    crisis_corr_ewma_enabled: bool = False   # v4.4: Layer 3.5 EWMA 相关估计(默认关=v4.3行为)
    crisis_corr_ewma_halflife: int = 8       # EWMA 半衰期(周)
    # v4.6: 定向 boost (Layer 3.5 分级应用, 默认关=v4.5 行为)
    # 预研依据: exp_directed_boost.md — T1+V3 混合分级 (灰区定向降进攻,
    # 显性危机满额防御), 需 EWMA 相关估计前置 (directed 依赖 EWMA corr_level)
    directed_boost_enabled: bool = False
    directed_boost_threshold: float = 0.45    # EWMA corr 触发阈值 (覆盖灰区 0.3-0.5)
    directed_boost_slope: float = 0.75        # 斜率 (0.65 处达满格)
    directed_boost_corr_split: float = 0.60   # 分级边界: >split 满额 def+=b; ≤split 定向 def+=b(1-def)
    ashare_vol_boost_enabled: bool = False   # M3: 中证500 vol 危机加成(默认关)
    ashare_vol_crisis_threshold: float = 0.90  # 中证500 vol 过去2年百分位触发阈值
    ashare_vol_max_boost: float = 0.15         # 最大防御加成
    ashare_vol_slope: float = 1.5              # 线性斜率 (max_boost/(1-threshold))
    ashare_vol_pct_window: int = 104           # 百分位回看窗口(周, ~2年)
    # 注：iVIX 危机加成(ivix_vol_*)已删除——无数据源、引擎无调用路径，属死代码(审计 H1)。

    # 动态红利低波公式参数
    hongli_intercept: float = 0.80   # 截距(也是clip上限)
    hongli_vol_coeff: float = 2.67   # 波动率系数

    # 调仓
    rebalance_threshold: float = 0.025   # 调仓阈值
    fee_rate: float = 0.00005           # 单边费率
    anchor: str = 'W-MON'

    # 风控（原始）
    stop_loss: float = 0.08        # 止损阈值
    recovery_weeks: int = 4        # 止损恢复观察周数

    # Legacy features preserved for backward compatibility
    # === 三层分级止损（D1）=== DISABLED in v3.0 final
    tiered_stop_loss: bool = False
    l1_drawdown: float = 0.04
    l1_defense: float = 0.50
    l2_drawdown: float = 0.06
    l2_defense: float = 0.95
    l3_weekly_drop: float = -0.03
    l3_down_weeks: int = 3
    l3_window: int = 4
    l2_recovery_weeks: int = 4
    l3_recovery_weeks: int = 2

    # === Phase A-2: 分层止损 (position-based) === DISABLED in v3.0 final
    ptiered_stop_loss: bool = False
    p_recovery_weeks: int = 8
    p_l1_dd_low: float = 0.05
    p_l1_dd_high: float = 0.08
    p_l1_position: float = 0.80
    p_l2_dd_low: float = 0.08
    p_l2_dd_high: float = 0.12
    p_l2_position: float = 0.50
    p_l3_dd_threshold: float = 0.12
    p_l3_position: float = 0.20

    # === 权重上限（D2B）=== ENABLED in v3.0 final (max_single_alloc=0.40)
    max_single_alloc: float = 0.40

    # === P1 Fix #1: 市场状态感知止损 === DISABLED in v3.0 final
    stateful_stop_loss: bool = False
    ms_bull_mom: float = 0.10
    ms_correction_mom: float = -0.05
    ms_crisis_mom: float = -0.12
    ms_low_vol_pct: float = 0.33
    ms_mid_vol_pct: float = 0.50
    ms_high_vol_pct: float = 0.67
    ms_shallow_dd: float = 0.03
    ms_moderate_dd: float = 0.08
    ms_deep_dd: float = 0.15
    ss_bull_l1: float = 0.08
    ss_bull_l1_def: float = 0.50
    ss_bull_l2: float = 0.12
    ss_bull_l2_def: float = 0.80
    ss_bull_recovery: int = 1
    ss_normal_l1: float = 0.06
    ss_normal_l1_def: float = 0.50
    ss_normal_l2: float = 0.10
    ss_normal_l2_def: float = 0.85
    ss_normal_recovery: int = 2
    ss_correction_l1: float = 0.04
    ss_correction_l1_def: float = 0.60
    ss_correction_l2: float = 0.07
    ss_correction_l2_def: float = 0.95
    ss_correction_recovery: int = 2
    ss_crisis_l1: float = 0.03
    ss_crisis_l1_def: float = 0.70
    ss_crisis_l2: float = 0.05
    ss_crisis_l2_def: float = 0.95
    ss_crisis_recovery: int = 2

    # === P1 Fix #2: 权重上限修复 === ENABLED (overflow_to_defense_only=true)
    overflow_to_defense_only: bool = True
    # Dynamic cap DISABLED in v3.0 final
    dynamic_weight_cap: bool = False
    dc_bull_cap: float = 0.50
    dc_normal_cap: float = 0.35
    dc_correction_cap: float = 0.30
    dc_crisis_cap: float = 0.25

    # === Direction D4: 单ETF动量过滤器 === DISABLED in v3.0 final
    d4_enabled: bool = False
    d4_momentum_window: int = 8
    d4_momentum_threshold: float = 0.0
    d4_action: str = 'replace'
    d4_min_candidates: int = 3

    # === Direction D5: Softmax-Weighted Allocation === DISABLED in v3.0 final
    softmax_enabled: bool = False
    softmax_temperature: float = 1.0
    softmax_hard_top_n_fallback: int = 2
    softmax_min_candidates: int = 2

    # === Phase 5b: Regime-Conditional Softmax === DISABLED in v3.0 final
    softmax_regime_enabled: dict = field(default_factory=dict)
    softmax_regime_temperature: dict = field(default_factory=dict)

    # === Direction D6: Inv-Vol Weighted Allocation === ENABLED in v3.0 final
    inv_vol_enabled: bool = False
    inv_vol_window: int = 10  # P2 fix: was 8, matched to YAML default

    # === Direction D1: 动态动量/波动率权重 === DISABLED in v3.0 final
    d1_enabled: bool = False
    d1_lookback: int = 12
    d1_tq_low: float = 0.0
    d1_tq_high: float = 2.0
    d1_mom_w_low: float = 0.25
    d1_mom_w_high: float = 0.45
    d1_vol_w_low: float = 0.20
    d1_vol_w_high: float = 0.40
    d1_weight_sum: float = 0.65

    # === T32: Constituent-Stock Signals (CWM + CONC) === DISABLED in v3.0 final
    constituent_signals_enabled: bool = False
    constituent_signals_path: str = 'data/tushare/constituent_signals.csv'
    cwm_weight: float = 0.10
    conc_weight: float = 0.03
    cwm_window: int = 12

    # === T35: Market Regime Classifier === DISABLED in v3.0 final
    regime_enabled: bool = False
    regime_data_path: str = 'data/tushare/regime_signals.csv'
    regime_overrides: dict = field(default_factory=dict)
    regime_3state: bool = False

    # === PVD 条件激活因子 (v4.5) === DISABLED by default
    pvd_enabled: bool = False
    pvd_w: float = 0.15
    pvd_window: int = 8
    pvd_min_periods: int = 6
    pvd_score_gap_threshold: float = 0.05
    pvd_vol_pct_range: tuple = (0.25, 0.75)
    pvd_gate_mode: str = 'legacy'     # v4.7: 'legacy' | 'offensive_score_23'
    # === v4.7 多资产/组合级波动率防御 ===
    vol_defense_mode: str = 'nasdaq'  # 'nasdaq' | 'offensive_max' | 'offensive_blend' | 'portfolio_target'
    portfolio_target_vol: float = 0.08  # 仅 vol_defense_mode=='portfolio_target' 时使用
    vol_blend_alpha: float = 0.50       # offensive_blend 权重: nasdaq + alpha * max(0, max_sel - nasdaq)
    track_weight_drift: bool = False  # v4.7: 回测自然仓位漂移
    # === v4.7/v4.8 6-ETF 货币/短融资产 + 国债走弱防御切换 + QDII 溢价减仓 ===
    cash_etf_enabled: bool = False
    cash_base_ratio: float = 0.0            # 常规状态下，非红利防御仓位(国债+货基)中配置货基ETF的基准比例
    cash_synthetic_annual_rate: float = 0.020  # 5-ETF 合成对抗路径下货基ETF的保守年化收益率(低于rf=2.5%,零白送alpha)
    bond_stress_enabled: bool = False
    bond_stress_mom_window: int = 8         # 国债ETF动量观察窗口(周)
    bond_stress_mom_threshold: float = 0.0  # 国债动量低于该阈值触发国债走弱切换
    bond_stress_dd_window: int = 26         # 国债ETF回撤观察窗口(周)
    bond_stress_dd_threshold: float = 0.015 # 国债回撤超过该阈值触发国债走弱切换
    bond_stress_shift: float = 0.80         # 触发时将国债份额向货基(6-ETF)或红利(5-ETF)切换的比例
    bond_stress_5etf_hl_cap: float = 0.90   # 5-ETF 模式下国债走弱切换后的红利占比上限
    qdii_premium_enabled: bool = False
    qdii_premium_path: str = 'data/experiments/v4_7_fullday/premium_513100SH_latest.csv'
    qdii_premium_tiers: tuple = ((0.05, 0.50),)  # ((溢价阈值, 纳指仓位折减比例), ...)
    qdii_premium_lag_days: int = 2               # QDII 官方净值披露滞后保护(默认 T-2 交易日, 零前视)
    # === v4.8 红利低波/自建Div10 三档仓位量化 (减少个股零碎换手, 遵循宏观风控) ===
    hongli_gear_enabled: bool = False
    hongli_gear_levels: tuple = (0.32, 0.16, 0.0)   # (高档, 中档, 清仓档)
    hongli_gear_deadband: float = 0.11              # 换档死区 (抑制微调碎单)
    hongli_gear_emergency_exit: float = 0.05        # 原始仓位 <= 该阈值直接清仓 (不被死区卡住)
    hongli_gear_extra_fee: float = 0.0              # 红利个股调仓额外单边冲击与印花税摩擦 (如 0.0015)

    # === PE 估值防御调制 (v4.6) === DISABLED by default
    # E2 依据: exp_pe_defense_e2.md — pe_pct(t-1)>阈值 时 def_ratio +δ (封顶 max_def)
    pe_defense_enabled: bool = False
    pe_defense_pct_threshold: float = 0.90
    pe_defense_delta: float = 0.10

    # 数据路径
    nav_path: str = 'data/all_etfs_nav_2013_2026_h20269_scaled.csv'
    daily_nav_path: str | None = None
    pe_path: str = 'data/300etf_pe_percentile_weekly.csv'
    start_date: str | None = None
    end_date: str | None = None

    # 报告
    risk_free_rate: float = 0.025
    vol_ddof: int = 0                       # 波动率 std 自由度 (0=当前; 1=金融学惯例)
    hedge_cost_weekly: float = 0.0          # 对冲成本(周), 按比例从纳指ETF分配中扣除


# ---------------------------------------------------------------------------
# Config loading helpers (regime-related parsing)
# ---------------------------------------------------------------------------

def _parse_regime_overrides(raw: dict) -> dict:
    """Convert string-keyed regime overrides from YAML to Regime-enum-keyed dict."""
    if not raw:
        return {}
    from src.regime import Regime
    STRING_TO_REGIME = {
        'RISK_ON': Regime.RISK_ON,
        'CAUTIOUS': Regime.CAUTIOUS,
        'DEFENSIVE': Regime.DEFENSIVE,
        'BUBBLE_WARN': Regime.BUBBLE_WARN,
        'CRISIS': Regime.CRISIS,
    }
    result = {}
    for key, val in raw.items():
        regime = STRING_TO_REGIME.get(key)
        if regime is not None and isinstance(val, dict):
            result[regime] = dict(val)
    return result


def _parse_regime_softmax_enabled(raw: dict) -> dict:
    """Parse per-regime softmax_enabled overrides from YAML regime section."""
    if not raw:
        return {}
    from src.regime import Regime
    STRING_TO_REGIME = {
        'RISK_ON': Regime.RISK_ON,
        'CAUTIOUS': Regime.CAUTIOUS,
        'DEFENSIVE': Regime.DEFENSIVE,
        'BUBBLE_WARN': Regime.BUBBLE_WARN,
        'CRISIS': Regime.CRISIS,
    }
    result = {}
    for key, val in raw.items():
        regime = STRING_TO_REGIME.get(key)
        if regime is not None and isinstance(val, dict):
            sm_enabled = val.get('softmax_enabled')
            if sm_enabled is not None:
                result[regime] = bool(sm_enabled)
    return result


def _parse_regime_softmax_temperature(raw: dict) -> dict:
    """Parse per-regime softmax_temperature overrides from YAML regime section."""
    if not raw:
        return {}
    from src.regime import Regime
    STRING_TO_REGIME = {
        'RISK_ON': Regime.RISK_ON,
        'CAUTIOUS': Regime.CAUTIOUS,
        'DEFENSIVE': Regime.DEFENSIVE,
        'BUBBLE_WARN': Regime.BUBBLE_WARN,
        'CRISIS': Regime.CRISIS,
    }
    result = {}
    for key, val in raw.items():
        regime = STRING_TO_REGIME.get(key)
        if regime is not None and isinstance(val, dict):
            sm_temp = val.get('softmax_temperature')
            if sm_temp is not None:
                result[regime] = float(sm_temp)
    return result


def load_config(config_path: str | Path) -> StrategyConfig:
    """
    Load strategy configuration from YAML file.

    Args:
        config_path: Path to YAML configuration file

    Returns:
        StrategyConfig instance
    """
    with open(config_path, 'r') as f:
        raw = yaml.safe_load(f)

    strategy = raw.get('strategy', {})
    scoring = raw.get('scoring', {})
    selection = raw.get('selection', {})
    factors_cfg = raw.get('factors', {})
    defense = raw.get('defense', {})
    crisis_corr = raw.get('crisis_correlation', {})
    crisis_corr_ewma_cfg = raw.get('crisis_correlation_ewma', {})
    hongli_formula = raw.get('hongli_formula', {})
    rebalance = raw.get('rebalance', {})
    risk = raw.get('risk_control', {})
    stop_loss_cfg = raw.get('stop_loss', {})
    phase_a2_cfg = raw.get('phase_a2_stop_loss', {})
    allocation_cfg = raw.get('allocation', {})
    market_state_cfg = raw.get('market_state', {})
    d4_cfg = raw.get('d4_individual_filter', {})
    softmax_cfg = raw.get('softmax_allocation', {})
    inv_vol_cfg = raw.get('inv_vol_allocation', {})
    ashare_vol_cfg = raw.get('ashare_vol', {})
    d1_cfg = raw.get('dynamic_weighting', {})
    constituent_cfg = raw.get('constituent_signals', {})
    regime_cfg = raw.get('regime_classifier', {})
    pvd_cfg = raw.get('pvd_factor', {})
    directed_boost_cfg = raw.get('directed_boost', {})
    pe_defense = raw.get('pe_defense', {})
    cash_cfg = raw.get('cash_etf', {})
    bond_stress_cfg = raw.get('bond_stress_router', {})
    qdii_prem_cfg = raw.get('qdii_premium', {})
    _raw_tiers = qdii_prem_cfg.get('tiers', [[0.05, 0.50]])
    _parsed_tiers = tuple((float(t[0]), float(t[1])) for t in _raw_tiers)
    hl_gear_cfg = raw.get('hongli_gear', {})
    _raw_levels = hl_gear_cfg.get('levels', [0.32, 0.16, 0.0])
    _parsed_levels = tuple(float(x) for x in _raw_levels)
    data_cfg = raw.get('data', {})
    reporting = raw.get('reporting', {})

    # 严格模式：关键字段若缺失（YAML 未提供），直接报错，
    # 杜绝静默回退到错误默认值（如 max_single_alloc=1.0 关掉风控）。
    _critical = {
        'scoring': ['mom_w', 'vol_w'],
        'selection': ['top_n', 'score_margin', 'dynamic_margin_sensitivity'],
        'rebalance': ['threshold'],
        'defense': ['def_alloc', 'step_low', 'step_high'],
        'allocation': ['max_single_alloc'],
        'inv_vol_allocation': ['enabled'],  # 审计 M2: 生产启用的核心分配开关，缺失应报错而非静默退等权
    }
    _missing = []
    for _sec, _keys in _critical.items():
        _d = raw.get(_sec, {}) or {}
        for _k in _keys:
            if _k not in _d:
                _missing.append(_sec + '.' + _k)
    if _missing:
        raise ValueError('load_config: 缺失关键配置字段 -> ' + ', '.join(_missing))

    return StrategyConfig(
        name=strategy.get('name', '虾池ETF轮动'),
        version=strategy.get('version', '2.3'),
        mom_w=scoring.get('mom_w', 1.0),
        vol_w=scoring.get('vol_w', 1.10),
        top_n=selection.get('top_n', 2),
        score_margin=selection.get('score_margin', 0.02),
        trend_confirm_weeks=selection.get('trend_confirm_weeks', 0),
        dynamic_margin_sensitivity=selection.get('dynamic_margin_sensitivity', 1.0),
        dynamic_margin_window=selection.get('dynamic_margin_window', 4),
        mom_window=factors_cfg.get('mom_window', 6),
        vol_window=factors_cfg.get('vol_window', 11),
        pe_window_years=factors_cfg.get('pe_window_years', 5),
        def_alloc=defense.get('def_alloc', 0.25),
        step_low=defense.get('step_low', 0.15),
        step_high=defense.get('step_high', 0.35),
        max_def=defense.get('max_def', 0.95),
        hongli_ratio=defense.get('hongli_ratio', 0.50),
        # Layer 3.5: 危机相关性收敛
        crisis_corr_window=crisis_corr.get('window', 26),
        crisis_corr_threshold=crisis_corr.get('corr_threshold', 0.60),
        crisis_corr_slope=crisis_corr.get('boost_slope', 1.875),
        crisis_corr_max_boost=crisis_corr.get('max_boost', 0.15),
        # v4.4: Layer 3.5 EWMA 相关估计(crisis_correlation_ewma 段，缺失时默认关)
        crisis_corr_ewma_enabled=crisis_corr_ewma_cfg.get('ewma_enabled', False),
        crisis_corr_ewma_halflife=crisis_corr_ewma_cfg.get('ewma_halflife', 8),
        # 动态红利低波公式
        hongli_intercept=hongli_formula.get('intercept', 0.80),
        hongli_vol_coeff=hongli_formula.get('vol_coeff', 2.67),
        rebalance_threshold=rebalance.get('threshold', 0.025),
        fee_rate=rebalance.get('fee_rate', 0.00005),
        anchor=rebalance.get('anchor', 'W-MON'),
        stop_loss=risk.get('stop_loss', 0.08),
        recovery_weeks=risk.get('recovery_weeks', 4),
        # D1: 三层分级止损 (DISABLED)
        tiered_stop_loss=stop_loss_cfg.get('tiered', False),
        l1_drawdown=stop_loss_cfg.get('l1_drawdown', 0.04),
        l1_defense=stop_loss_cfg.get('l1_defense', 0.50),
        l2_drawdown=stop_loss_cfg.get('l2_drawdown', 0.06),
        l2_defense=stop_loss_cfg.get('l2_defense', 0.95),
        l3_weekly_drop=stop_loss_cfg.get('l3_weekly_drop', -0.03),
        l3_down_weeks=stop_loss_cfg.get('l3_down_weeks', 3),
        l3_window=stop_loss_cfg.get('l3_window', 4),
        l2_recovery_weeks=stop_loss_cfg.get('l2_recovery_weeks', 4),
        # Phase A-2: 分层止损 (DISABLED)
        ptiered_stop_loss=phase_a2_cfg.get('enabled', False),
        p_recovery_weeks=phase_a2_cfg.get('recovery_weeks', 8),
        p_l1_dd_low=phase_a2_cfg.get('l1_dd_low', 0.05),
        p_l1_dd_high=phase_a2_cfg.get('l1_dd_high', 0.08),
        p_l1_position=phase_a2_cfg.get('l1_position', 0.80),
        p_l2_dd_low=phase_a2_cfg.get('l2_dd_low', 0.08),
        p_l2_dd_high=phase_a2_cfg.get('l2_dd_high', 0.12),
        p_l2_position=phase_a2_cfg.get('l2_position', 0.50),
        p_l3_dd_threshold=phase_a2_cfg.get('l3_dd_threshold', 0.12),
        p_l3_position=phase_a2_cfg.get('l3_position', 0.20),
        l3_recovery_weeks=stop_loss_cfg.get('l3_recovery_weeks', 2),
        # D2B: 权重上限
        max_single_alloc=allocation_cfg.get('max_single_alloc', 0.40),
        # P1 Fix #1: 市场状态感知止损 (DISABLED)
        stateful_stop_loss=market_state_cfg.get('stateful_stop_loss', False),
        ms_bull_mom=market_state_cfg.get('ms_bull_mom', 0.10),
        ms_correction_mom=market_state_cfg.get('ms_correction_mom', -0.05),
        ms_crisis_mom=market_state_cfg.get('ms_crisis_mom', -0.12),
        ms_low_vol_pct=market_state_cfg.get('ms_low_vol_pct', 0.33),
        ms_mid_vol_pct=market_state_cfg.get('ms_mid_vol_pct', 0.50),
        ms_high_vol_pct=market_state_cfg.get('ms_high_vol_pct', 0.67),
        ms_shallow_dd=market_state_cfg.get('ms_shallow_dd', 0.03),
        ms_moderate_dd=market_state_cfg.get('ms_moderate_dd', 0.08),
        ms_deep_dd=market_state_cfg.get('ms_deep_dd', 0.15),
        ss_bull_l1=market_state_cfg.get('ss_bull_l1', 0.08),
        ss_bull_l1_def=market_state_cfg.get('ss_bull_l1_def', 0.50),
        ss_bull_l2=market_state_cfg.get('ss_bull_l2', 0.12),
        ss_bull_l2_def=market_state_cfg.get('ss_bull_l2_def', 0.80),
        ss_bull_recovery=market_state_cfg.get('ss_bull_recovery', 1),
        ss_normal_l1=market_state_cfg.get('ss_normal_l1', 0.06),
        ss_normal_l1_def=market_state_cfg.get('ss_normal_l1_def', 0.50),
        ss_normal_l2=market_state_cfg.get('ss_normal_l2', 0.10),
        ss_normal_l2_def=market_state_cfg.get('ss_normal_l2_def', 0.85),
        ss_normal_recovery=market_state_cfg.get('ss_normal_recovery', 2),
        ss_correction_l1=market_state_cfg.get('ss_correction_l1', 0.04),
        ss_correction_l1_def=market_state_cfg.get('ss_correction_l1_def', 0.60),
        ss_correction_l2=market_state_cfg.get('ss_correction_l2', 0.07),
        ss_correction_l2_def=market_state_cfg.get('ss_correction_l2_def', 0.95),
        ss_correction_recovery=market_state_cfg.get('ss_correction_recovery', 2),
        ss_crisis_l1=market_state_cfg.get('ss_crisis_l1', 0.03),
        ss_crisis_l1_def=market_state_cfg.get('ss_crisis_l1_def', 0.70),
        ss_crisis_l2=market_state_cfg.get('ss_crisis_l2', 0.05),
        ss_crisis_l2_def=market_state_cfg.get('ss_crisis_l2_def', 0.95),
        ss_crisis_recovery=market_state_cfg.get('ss_crisis_recovery', 2),
        # P1 Fix #2: 权重上限修复
        overflow_to_defense_only=allocation_cfg.get('overflow_to_defense_only', True),
        dynamic_weight_cap=allocation_cfg.get('dynamic_weight_cap', False),
        dc_bull_cap=allocation_cfg.get('dc_bull_cap', 0.50),
        dc_normal_cap=allocation_cfg.get('dc_normal_cap', 0.35),
        dc_correction_cap=allocation_cfg.get('dc_correction_cap', 0.30),
        dc_crisis_cap=allocation_cfg.get('dc_crisis_cap', 0.25),
        # D4: 单ETF动量过滤器 (DISABLED)
        d4_enabled=d4_cfg.get('enabled', False),
        d4_momentum_window=min(d4_cfg.get('momentum_window', 8), 8),
        d4_momentum_threshold=max(d4_cfg.get('momentum_threshold', 0.0), -0.07),
        d4_action=d4_cfg.get('action', 'replace'),
        d4_min_candidates=d4_cfg.get('min_candidates', 3),
        # D5: Softmax-Weighted Allocation (DISABLED)
        softmax_enabled=softmax_cfg.get('enabled', False),
        softmax_temperature=softmax_cfg.get('temperature', 1.0),
        softmax_hard_top_n_fallback=softmax_cfg.get('hard_top_n_fallback', 2),
        softmax_min_candidates=softmax_cfg.get('min_candidates', 2),
        # D6: Inv-Vol Weighted Allocation (ENABLED)
        inv_vol_enabled=inv_vol_cfg.get('enabled', False),
        inv_vol_window=inv_vol_cfg.get('window', 10),
        # 审计 H2: 引擎已消费但此前 load_config 未接线，导致只能锁默认值——现接入
        # v4.1: EWMA 因子参数从 YAML factors 段读取
        vol_taper_enabled=factors_cfg.get('vol_taper_enabled', False),
        vol_taper_window=factors_cfg.get('vol_taper_window', 14),
        vol_taper_len=factors_cfg.get('vol_taper_len', 5),
        vol_taper_lag_fix=factors_cfg.get('vol_taper_lag_fix', False),
        ewma_factors_enabled=factors_cfg.get('ewma_factors_enabled', False),
        ewma_mom_halflife=factors_cfg.get('ewma_mom_halflife', 16),
        ewma_vol_halflife=factors_cfg.get('ewma_vol_halflife', 6),
        vol_ddof=factors_cfg.get('vol_ddof', 0),
        hedge_cost_weekly=rebalance.get('hedge_cost_weekly', 0.0),
        # 审计 M1: 中证500 vol 危机加成接入 YAML(ashare_vol 段)，默认关
        ashare_vol_boost_enabled=ashare_vol_cfg.get('enabled', False),
        ashare_vol_crisis_threshold=ashare_vol_cfg.get('crisis_threshold', 0.90),
        ashare_vol_max_boost=ashare_vol_cfg.get('max_boost', 0.15),
        ashare_vol_slope=ashare_vol_cfg.get('slope', 1.5),
        ashare_vol_pct_window=ashare_vol_cfg.get('pct_window', 104),
        # D1: 动态权重 (DISABLED)
        d1_enabled=d1_cfg.get('enabled', False),
        d1_lookback=d1_cfg.get('lookback', 12),
        d1_tq_low=d1_cfg.get('tq_low', 0.0),
        d1_tq_high=d1_cfg.get('tq_high', 2.0),
        d1_mom_w_low=d1_cfg.get('mom_w_low', 0.25),
        d1_mom_w_high=d1_cfg.get('mom_w_high', 0.45),
        d1_vol_w_low=d1_cfg.get('vol_w_low', 0.20),
        d1_vol_w_high=d1_cfg.get('vol_w_high', 0.40),
        d1_weight_sum=d1_cfg.get('weight_sum', 0.65),
        # T32: Constituent-Stock Signals (DISABLED)
        constituent_signals_enabled=constituent_cfg.get('enabled', False),
        constituent_signals_path=constituent_cfg.get('signals_path', 'data/tushare/constituent_signals.csv'),
        cwm_weight=constituent_cfg.get('cwm_weight', 0.10),
        conc_weight=constituent_cfg.get('conc_weight', 0.03),
        cwm_window=constituent_cfg.get('cwm_window', 12),
        # T35: Regime classifier (DISABLED)
        regime_enabled=regime_cfg.get('enabled', False),
        regime_data_path=regime_cfg.get('data_path', 'data/tushare/regime_signals.csv'),
        regime_overrides=_parse_regime_overrides(regime_cfg.get('regimes', {})),
        regime_3state=regime_cfg.get('three_state', False),
        # Phase 5b: regime-conditional softmax (DISABLED)
        softmax_regime_enabled=_parse_regime_softmax_enabled(
            regime_cfg.get('regimes', {})
        ),
        softmax_regime_temperature=_parse_regime_softmax_temperature(
            regime_cfg.get('regimes', {})
        ),
        # PVD 条件激活因子 (v4.5)
        pvd_enabled=pvd_cfg.get('enabled', False),
        pvd_w=pvd_cfg.get('weight', 0.15),
        pvd_window=pvd_cfg.get('window', 8),
        pvd_min_periods=pvd_cfg.get('min_periods', 6),
        pvd_score_gap_threshold=pvd_cfg.get('score_gap_threshold', 0.05),
        pvd_vol_pct_range=(pvd_cfg.get('vol_pct_low', 0.25), pvd_cfg.get('vol_pct_high', 0.75)),
        pvd_gate_mode=pvd_cfg.get('gate_mode', 'legacy'),
        vol_defense_mode=defense.get('vol_defense_mode', 'nasdaq'),
        portfolio_target_vol=defense.get('portfolio_target_vol', 0.08),
        vol_blend_alpha=defense.get('vol_blend_alpha', 0.50),
        track_weight_drift=rebalance.get('track_weight_drift', False),
        cash_etf_enabled=cash_cfg.get('enabled', False),
        cash_base_ratio=cash_cfg.get('base_ratio', 0.0),
        cash_synthetic_annual_rate=cash_cfg.get('synthetic_annual_rate', 0.020),
        bond_stress_enabled=bond_stress_cfg.get('enabled', False),
        bond_stress_mom_window=bond_stress_cfg.get('mom_window', 8),
        bond_stress_mom_threshold=bond_stress_cfg.get('mom_threshold', 0.0),
        bond_stress_dd_window=bond_stress_cfg.get('dd_window', 26),
        bond_stress_dd_threshold=bond_stress_cfg.get('dd_threshold', 0.015),
        bond_stress_shift=bond_stress_cfg.get('shift', 0.80),
        bond_stress_5etf_hl_cap=bond_stress_cfg.get('hl_cap_5etf', 0.90),
        qdii_premium_enabled=qdii_prem_cfg.get('enabled', False),
        qdii_premium_path=qdii_prem_cfg.get('path', 'data/experiments/v4_7_fullday/premium_513100SH_latest.csv'),
        qdii_premium_tiers=_parsed_tiers,
        qdii_premium_lag_days=int(qdii_prem_cfg.get('lag_days', 2)),
        hongli_gear_enabled=bool(hl_gear_cfg.get('enabled', False)),
        hongli_gear_levels=_parsed_levels,
        hongli_gear_deadband=float(hl_gear_cfg.get('deadband', 0.11)),
        hongli_gear_emergency_exit=float(hl_gear_cfg.get('emergency_exit', 0.05)),
        hongli_gear_extra_fee=float(hl_gear_cfg.get('extra_fee', 0.0)),
        # v4.6: 定向 boost + PE 防御调制 (默认全关, 零扰动基线)
        directed_boost_enabled=directed_boost_cfg.get('enabled', False),
        directed_boost_threshold=directed_boost_cfg.get('threshold', 0.45),
        directed_boost_slope=directed_boost_cfg.get('slope', 0.75),
        directed_boost_corr_split=directed_boost_cfg.get('corr_split', 0.60),
        pe_defense_enabled=pe_defense.get('enabled', False),
        pe_defense_pct_threshold=pe_defense.get('pct_threshold', 0.90),
        pe_defense_delta=pe_defense.get('delta', 0.10),
        nav_path=data_cfg.get('nav_path', ''),
        daily_nav_path=data_cfg.get('daily_nav_path', None),
        pe_path=data_cfg.get('pe_path', ''),
        start_date=data_cfg.get('start_date'),
        end_date=data_cfg.get('end_date'),
        risk_free_rate=reporting.get('risk_free_rate', 0.025),
    )
    # v4.6 前置校验: 定向 boost 依赖 EWMA 相关估计 (corr_level 分级判断)
    if cfg.directed_boost_enabled and not cfg.crisis_corr_ewma_enabled:
        raise ValueError("directed_boost 需要 crisis_correlation_ewma.ewma_enabled=true "
                         "(分级应用依赖 EWMA corr_level)")
    return cfg


# ETF definitions — single source of truth in data_loader.py, re-exported here
# for backward compatibility with modules that import from strategy.py.
from src.data_loader import ETFS, OFFENSIVE_IDX, DEFENSIVE_IDX  # noqa: E402


# ---------------------------------------------------------------------------
# Core strategy functions (ACTIVE in v3.0 final)
# ---------------------------------------------------------------------------

def score_offensive(
    momentum: pd.DataFrame,
    volatility: pd.DataFrame,
    date: pd.Timestamp,
    config: StrategyConfig,
    off_idx: list[int] | None = None
) -> dict[str, float]:
    """
    Compute offensive ETF composite scores (v2.3 formula, val_w removed).

    score = mom_w * momentum - vol_w * volatility

    Only computed for OFFENSIVE ETFs. Active in v3.0 final.

    Args:
        momentum: Momentum DataFrame (already shifted)
        volatility: Volatility DataFrame (already shifted)
        date: Current rebalance date
        config: Strategy configuration
        off_idx: Offensive ETF index list (defaults to global OFFENSIVE_IDX)

    Returns:
        {"纳指ETF": 0.12, "中证500ETF": 0.05, "黄金ETF": 0.08}
    """
    _off_idx = off_idx if off_idx is not None else OFFENSIVE_IDX

    if date not in momentum.index:
        return {}

    scores = {}
    for j in _off_idx:
        etf = ETFS[j]
        if etf in momentum.columns and etf in volatility.columns:
            mom_val = momentum.loc[date, etf]
            vol_val = volatility.loc[date, etf]
            if pd.notna(mom_val) and pd.notna(vol_val):
                scores[etf] = config.mom_w * mom_val - config.vol_w * vol_val
            else:
                scores[etf] = float('-inf')

    return scores


def select_top(
    scores: dict[str, float],
    top_n: int
) -> list[str]:
    """
    Select the top_n highest-scoring offensive ETFs. Active in v3.0 final.

    Args:
        scores: ETF -> score dictionary
        top_n: Number to select

    Returns:
        ["纳指ETF", "黄金ETF"]
    """
    sorted_etfs = sorted(scores.items(), key=lambda x: x[1], reverse=True)
    valid = [(etf, s) for etf, s in sorted_etfs if s > float('-inf')]
    return [etf for etf, _ in valid[:top_n]]


def calculate_defense_ratio(
    nasdaq_vol: float,
    config: StrategyConfig,
    base_def_alloc: float | None = None,
) -> float:
    """
    Three-segment defense ratio based on Nasdaq volatility. Active in v3.0 final.

    - nasdaq_vol < step_low:    base (baseline, e.g. 25%)
    - nasdaq_vol > step_high:   max_def (maximum, e.g. 95%)
    - between:                  linear interpolation

    Args:
        nasdaq_vol: Nasdaq annualized volatility
        config: Strategy configuration
        base_def_alloc: Override baseline defense ratio. If None, uses config.def_alloc.
                        Useful when regime system overrides the baseline.

    Returns:
        Defense ratio (0~1)
    """
    base = base_def_alloc if base_def_alloc is not None else config.def_alloc

    if pd.isna(nasdaq_vol):
        return base

    # 退化保护：step_high == step_low 时 (nasdaq_vol - step_low)/(step_high - step_low)
    # 分母为零得到 NaN；按是否越过阈值返回 0/1 的 frac，避免防御比率变 NaN 传播。
    if config.step_high == config.step_low:
        return config.max_def if nasdaq_vol >= config.step_low else base

    if nasdaq_vol < config.step_low:
        return base
    elif nasdaq_vol > config.step_high:
        return config.max_def
    else:
        ratio = (nasdaq_vol - config.step_low) / (config.step_high - config.step_low)
        return base + (config.max_def - base) * ratio


def allocate(
    selected: list[str],
    defense_ratio: float,
    config: StrategyConfig,
    etf_names: list[str] | None = None,
    off_idx: list[int] | None = None,
    def_idx: list[int] | None = None,
    eff_hl_ratio: float | None = None,
    off_weights: list[float] | None = None,
    apply_cap: bool = False,
    bond_to_cash_ratio: float = 0.0,
) -> np.ndarray:
    """
    Compute full position allocation (numpy array). Active in v3.0 final.

    Integrates all allocation layers:
      - Defense: dynamic hongli ratio + inv-vol offensive weights + max cap
      - Falls back to static config values when optional params not provided

    Args:
        selected: Selected offensive ETF names
        defense_ratio: Defense ratio (from Layer 3)
        config: Strategy configuration
        etf_names: ETF name list (defaults to global ETFS)
        off_idx: Offensive ETF index list
        def_idx: Defensive ETF index list
        eff_hl_ratio: Effective hongli ratio (from compute_dynamic_hongli).
                      If None, uses config.hongli_ratio.
        off_weights: Per-ETF offensive weights (e.g., from compute_inv_vol_weights).
                     Must match len(selected). If None, uses equal weight.
        apply_cap: If True and config.max_single_alloc < 1.0, apply weight cap.

    Returns:
        np.ndarray shape=(n_etfs,), per-ETF positions
    """
    _etf_names = etf_names if etf_names is not None else ETFS
    _def_idx = def_idx if def_idx is not None else DEFENSIVE_IDX
    _off_idx = off_idx if off_idx is not None else OFFENSIVE_IDX
    n_etfs = len(_etf_names)
    hl_ratio = eff_hl_ratio if eff_hl_ratio is not None else config.hongli_ratio

    alloc = np.zeros(n_etfs)

    # Defense layer
    if _def_idx:
        alloc[_def_idx[0]] = defense_ratio * hl_ratio
        rest_idx = _def_idx[1:]
        if len(rest_idx) == 1:
            alloc[rest_idx[0]] = defense_ratio * (1 - hl_ratio)
        elif len(rest_idx) >= 2:
            # 区分国债与货币/短融资产 (v4.7/v4.8 6-ETF 防御结构)
            cash_ids = [j for j in rest_idx if any(k in _etf_names[j] for k in ('货基', '货币', '短融'))]
            bond_ids = [j for j in rest_idx if j not in cash_ids]
            if cash_ids and bond_ids:
                c_ratio = float(np.clip(bond_to_cash_ratio, 0.0, 1.0))
                bond_slice = defense_ratio * (1 - hl_ratio)
                for j in cash_ids:
                    alloc[j] = bond_slice * c_ratio / len(cash_ids)
                for j in bond_ids:
                    alloc[j] = bond_slice * (1.0 - c_ratio) / len(bond_ids)
            else:
                rest_weight = defense_ratio * (1 - hl_ratio) / len(rest_idx)
                for j in rest_idx:
                    alloc[j] = rest_weight

    # Offensive layer
    if selected:
        off_total = 1 - defense_ratio
        if off_weights is not None and len(off_weights) == len(selected):
            for etf, w in zip(selected, off_weights):
                idx = _etf_names.index(etf)
                alloc[idx] = off_total * w
        else:
            off_weight = off_total / len(selected)
            for etf in selected:
                idx = _etf_names.index(etf)
                alloc[idx] = off_weight

    # Max allocation cap (D2B)
    if apply_cap and config.max_single_alloc < 1.0:
        alloc = apply_max_alloc_cap(
            alloc, config.max_single_alloc, _off_idx,
            overflow_to_defense_only=config.overflow_to_defense_only,
            def_idx=_def_idx,
        )

    return alloc


def _select_hongli_gear(
    raw_hl: float,
    prev_gear: float | None,
    config: StrategyConfig,
) -> float:
    """Select quantized Hongli/Div10 sleeve target gear with deadband and emergency exit."""
    levels = tuple(sorted((float(x) for x in config.hongli_gear_levels), reverse=True))
    g_hi, g_mid, g_lo = levels[0], levels[1], levels[2]
    cur_g = g_hi if prev_gear is None else float(prev_gear)
    if raw_hl <= float(config.hongli_gear_emergency_exit):
        return g_lo
    if abs(raw_hl - cur_g) >= float(config.hongli_gear_deadband):
        if raw_hl < (g_lo + g_mid) / 2.0:
            return g_lo
        if raw_hl < (g_mid + g_hi) / 2.0:
            return g_mid
        return g_hi
    return cur_g


def apply_hongli_gear(
    alloc: np.ndarray,
    prev_gear: float | None,
    hl_idx: int | None,
    bond_idx: int | None,
    cash_idx: int | None,
    config: StrategyConfig,
) -> tuple[np.ndarray, float | None]:
    """Quantize Hongli/Div10 weight to 3-gear steps (e.g. 32%/16%/0%) within defense sleeve."""
    if not getattr(config, 'hongli_gear_enabled', False) or hl_idx is None:
        return alloc, prev_gear
    alloc = alloc.copy()
    raw_hl = float(alloc[hl_idx])
    eff_g = _select_hongli_gear(raw_hl, prev_gear, config)
    avail_cash = float(alloc[cash_idx]) if cash_idx is not None else 0.0
    avail_bond = float(alloc[bond_idx]) if bond_idx is not None else 0.0
    hl_use = min(eff_g, raw_hl + avail_cash + avail_bond)
    diff = hl_use - raw_hl
    if diff > 0.0:
        if cash_idx is not None:
            tc = min(float(alloc[cash_idx]), diff)
            alloc[cash_idx] -= tc
            diff -= tc
        if bond_idx is not None and diff > 0.0:
            tb = min(float(alloc[bond_idx]), diff)
            alloc[bond_idx] -= tb
            diff -= tb
        alloc[hl_idx] = hl_use - diff
    elif diff < 0.0:
        alloc[hl_idx] = hl_use
        freed = -diff
        if cash_idx is not None and bond_idx is not None:
            tot_bc = avail_cash + avail_bond
            cr = (avail_cash / tot_bc) if tot_bc > 1e-12 else 0.0
            alloc[cash_idx] += freed * cr
            alloc[bond_idx] += freed * (1.0 - cr)
        else:
            sink_idx = bond_idx if bond_idx is not None else cash_idx
            if sink_idx is not None:
                alloc[sink_idx] += freed
    return alloc, eff_g


def apply_hongli_gear_dict(
    alloc: dict[str, float],
    prev_gear: float | None,
    hl_col: str | None,
    bond_col: str | None,
    cash_col: str | None,
    config: StrategyConfig,
) -> tuple[dict[str, float], float | None]:
    """Dict-keyed counterpart of apply_hongli_gear() for rebalance_live.py parity."""
    if not getattr(config, 'hongli_gear_enabled', False) or not hl_col:
        return alloc, prev_gear
    out = dict(alloc)
    raw_hl = float(out.get(hl_col, 0.0))
    eff_g = _select_hongli_gear(raw_hl, prev_gear, config)
    avail_cash = float(out.get(cash_col, 0.0)) if cash_col else 0.0
    avail_bond = float(out.get(bond_col, 0.0)) if bond_col else 0.0
    hl_use = min(eff_g, raw_hl + avail_cash + avail_bond)
    diff = hl_use - raw_hl
    if diff > 0.0:
        if cash_col:
            tc = min(float(out.get(cash_col, 0.0)), diff)
            out[cash_col] = float(out.get(cash_col, 0.0)) - tc
            diff -= tc
        if bond_col and diff > 0.0:
            tb = min(float(out.get(bond_col, 0.0)), diff)
            out[bond_col] = float(out.get(bond_col, 0.0)) - tb
            diff -= tb
        out[hl_col] = hl_use - diff
    elif diff < 0.0:
        out[hl_col] = hl_use
        freed = -diff
        if cash_col and bond_col:
            tot_bc = avail_cash + avail_bond
            cr = (avail_cash / tot_bc) if tot_bc > 1e-12 else 0.0
            out[cash_col] = float(out.get(cash_col, 0.0)) + freed * cr
            out[bond_col] = float(out.get(bond_col, 0.0)) + freed * (1.0 - cr)
        else:
            sink_col = bond_col if bond_col else cash_col
            if sink_col:
                out[sink_col] = float(out.get(sink_col, 0.0)) + freed
    return out, eff_g


def check_rebalance(
    current_alloc: np.ndarray,
    new_alloc: np.ndarray,
    threshold: float
) -> bool:
    """
    Check if any ETF position change exceeds threshold. Active in v3.0 final.

    Args:
        current_alloc: Current allocation array
        new_alloc: New allocation array
        threshold: Rebalance threshold (max single-ETF change)

    Returns:
        True if rebalancing is needed
    """
    max_change = np.max(np.abs(new_alloc - current_alloc))
    return max_change >= threshold


def check_stop_loss(
    current_nav: float,
    peak_nav: float,
    threshold: float = 0.08
) -> bool:
    """
    Check if stop-loss is triggered. Active in v3.0 final.

    Args:
        current_nav: Current NAV
        peak_nav: Peak NAV
        threshold: Stop-loss threshold (e.g. 0.08)

    Returns:
        True if stop-loss triggered
    """
    if peak_nav == 0:
        return False
    return (peak_nav - current_nav) / peak_nav >= threshold


# ---------------------------------------------------------------------------
# D2B: Max allocation cap (ACTIVE in v3.0 final with max_single_alloc=0.40)
# ---------------------------------------------------------------------------

def apply_max_alloc_cap(
    alloc: np.ndarray,
    max_single: float,
    offensive_idx: list[int],
    overflow_to_defense_only: bool = True,
    dynamic_cap: bool = False,
    market_state=None,
    config: StrategyConfig | None = None,
    def_idx: list[int] | None = None
) -> np.ndarray:
    """
    Apply single-asset weight cap to offensive ETFs.

    v2.5: overflow_to_defense_only=True sends excess to defense layer only.
    dynamic_cap=True uses market-state-dependent caps (DISABLED in v3.0 final).

    Active in v3.0 final (max_single_alloc=0.40).

    Args:
        alloc: Original allocation array (shape=(n_etfs,))
        max_single: Max single-asset weight (e.g. 0.40)
        offensive_idx: Offensive ETF index list
        overflow_to_defense_only: True=v2.5 fix, False=v2.4 behavior
        dynamic_cap: Whether to enable dynamic caps (disabled in v3.0)
        market_state: Current market state (needed for dynamic_cap)
        config: Strategy config (needed for dynamic_cap)
        def_idx: Defensive ETF index list (defaults to global DEFENSIVE_IDX)

    Returns:
        Corrected allocation array
    """
    # Import MarketState only when needed (for dynamic_cap path)
    _def_idx = def_idx if def_idx is not None else DEFENSIVE_IDX

    alloc = alloc.copy()
    if max_single >= 1.0:
        return alloc

    # Dynamic cap
    effective_max = max_single
    if dynamic_cap and market_state is not None and config is not None:
        from experiments.legacy_disabled.market_state import MarketState
        dynamic_caps = {
            MarketState.BULL:       config.dc_bull_cap,
            MarketState.NORMAL:     config.dc_normal_cap,
            MarketState.CORRECTION: config.dc_correction_cap,
            MarketState.CRISIS:     config.dc_crisis_cap,
        }
        effective_max = dynamic_caps.get(market_state, max_single)

    for idx in offensive_idx:
        if alloc[idx] > effective_max:
            excess = alloc[idx] - effective_max
            alloc[idx] = effective_max

            if overflow_to_defense_only:
                # v2.5: excess goes to defense layer
                n_def = len(_def_idx)
                if n_def > 0:
                    def_total = sum(alloc[j] for j in _def_idx)
                    if def_total > 0:
                        for j in _def_idx:
                            alloc[j] += excess * (alloc[j] / def_total)
                    else:
                        for j in _def_idx:
                            alloc[j] += excess / n_def
            else:
                # v2.4: original behavior (distribute to other offensive ETFs first)
                other_off = [j for j in offensive_idx
                            if j != idx and alloc[j] < effective_max]
                if other_off:
                    total_capacity = sum(effective_max - alloc[j] for j in other_off)
                    if total_capacity >= excess:
                        for j in other_off:
                            remaining = effective_max - alloc[j]
                            share = excess * (remaining / total_capacity)
                            alloc[j] += share
                    else:
                        for j in other_off:
                            alloc[j] = effective_max
                        residual = excess - total_capacity
                        n_def = len(_def_idx)
                        if n_def > 0:
                            def_total = sum(alloc[j] for j in _def_idx)
                            if def_total > 0:
                                for j in _def_idx:
                                    alloc[j] += residual * (alloc[j] / def_total)
                            else:
                                for j in _def_idx:
                                    alloc[j] += residual / n_def
                else:
                    # No other offensive ETFs to absorb -> send to defense
                    n_def = len(_def_idx)
                    if n_def > 0:
                        def_total = sum(alloc[j] for j in _def_idx)
                        if def_total > 0:
                            for j in _def_idx:
                                alloc[j] += excess * (alloc[j] / def_total)
                        else:
                            for j in _def_idx:
                                alloc[j] += excess / n_def

    return alloc


# ---------------------------------------------------------------------------
# Legacy feature re-exports (implementations in src/legacy/)
# These functions are DISABLED in v3.0 final but re-exported for
# backward compatibility with backtest.py and tests.
# ---------------------------------------------------------------------------

from experiments.legacy_disabled.tiered_stop import check_stop_loss_tiered  # noqa: E402  # DISABLED in v3.0
from experiments.legacy_disabled.ptiered_stop import check_stop_loss_ptiered  # noqa: E402  # DISABLED in v3.0
from experiments.legacy_disabled.market_state import (  # noqa: E402  # DISABLED in v3.0
    MarketState,
    detect_market_state,
    check_stop_loss_stateful,
)
from experiments.legacy_disabled.d4_filter import apply_individual_momentum_filter  # noqa: E402  # DISABLED in v3.0
from experiments.legacy_disabled.softmax import compute_softmax_allocation  # noqa: E402  # DISABLED in v3.0
from experiments.legacy_disabled.dynamic_weights import compute_dynamic_weights  # noqa: E402  # DISABLED in v3.0
