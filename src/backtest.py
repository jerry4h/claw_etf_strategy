"""统一回测引擎 — 单次回测与绩效计算。"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

from src.data_loader import (
    ETFS, OFFENSIVE_IDX, DEFENSIVE_IDX,
    load_nav_data, load_pe_percentile, resample_weekly, classify_etfs
)
from src.factors import compute_all_factors, calculate_pe_percentile
from src.engine_core import (
    compute_crisis_boost, compute_crisis_boost_directed, compute_dynamic_hongli,
    compute_ashare_vol_boost,
    compute_inv_vol_weights, compute_score_margin, compute_snr_margin,
    apply_trend_confirmation, compute_pvd_vol_gates,
)
from src.strategy import (
    StrategyConfig, load_config,
    score_offensive, select_top, calculate_defense_ratio,
    allocate, apply_hongli_gear, check_rebalance, check_stop_loss,
    check_stop_loss_tiered, check_stop_loss_ptiered, MarketState,
    detect_market_state, check_stop_loss_stateful,
    apply_max_alloc_cap,
    apply_individual_momentum_filter, compute_dynamic_weights,
    compute_softmax_allocation
)
# regime features are disabled in final config; import only when available
try:
    from src.regime import (
        load_regime_data, build_regime_lookup, build_regime_lookup_3state,
        get_regime_overrides, get_regime_overrides_3state,
        Regime
    )
except ImportError:
    # Stubs for when regime module is not available
    class Regime:
        RISK_ON = "RISK_ON"
        CAUTIOUS = "CAUTIOUS"
        DEFENSIVE = "DEFENSIVE"
        BUBBLE_WARN = "BUBBLE_WARN"
        CRISIS = "CRISIS"
        @staticmethod
        def _missing_(name):  # support Regime(name) calls used in the code
            return name
    def load_regime_data(*args, **kwargs) -> None: return None
    def build_regime_lookup(*args, **kwargs) -> None: return None
    def build_regime_lookup_3state(*args, **kwargs) -> None: return None
    def get_regime_overrides(*args, **kwargs) -> dict: return {}
    def get_regime_overrides_3state(*args, **kwargs) -> dict: return {}
from src.utils import (
    annualize_return, compute_max_drawdown, compute_sharpe,
    compute_calmar, compute_annual_volatility
)


@dataclass
class BacktestResult:
    """回测结果"""
    nav_series: pd.DataFrame      # 逐周净值、峰值、回撤、仓位
    metrics: dict                 # 年化、回撤、夏普、胜率等
    config: StrategyConfig        # 使用的配置（可复现）
    weekly_records: list[dict] = field(default_factory=list)  # 逐周明细
    daily_nav_series: pd.DataFrame | None = None              # 逐日盯市净值与日粒度回撤


def compute_daily_nav_curve(
    nav_series: pd.DataFrame,
    weekly_nav_index: pd.DatetimeIndex,
    daily_nav_df: pd.DataFrame,
    etf_names: list[str] | None = None,
) -> pd.DataFrame:
    """基于周频持仓权重与日频复权净值，计算逐日盯市净值与日粒度回撤曲线。

    每周调仓日在持有期初扣减当周换手费，周内按各 ETF 日收益率自然漂移权重，
    从而真实捕捉周内急跌（如周一熔断/黑天鹅）产生的日粒度最大回撤。
    """
    if nav_series.empty or daily_nav_df.empty:
        return pd.DataFrame(columns=["nav", "peak", "drawdown", "daily_return"])

    if etf_names is None:
        etf_names = [c.replace("weight_", "") for c in nav_series.columns if c.startswith("weight_")]

    missing = [e for e in etf_names if e not in daily_nav_df.columns]
    if missing:
        return pd.DataFrame(columns=["nav", "peak", "drawdown", "daily_return"])

    w_dates = list(weekly_nav_index)
    pos_map = {dt: idx for idx, dt in enumerate(w_dates)}
    daily_rets = daily_nav_df[etf_names].sort_index().pct_change().fillna(0.0)

    records = []
    nav = 1.0
    peak = 1.0

    for dt_end, row in nav_series.iterrows():
        idx = pos_map.get(dt_end)
        if idx is None or idx == 0:
            continue
        dt_start = w_dates[idx - 1]
        cur_w = np.array([float(row[f"weight_{e}"]) for e in etf_names], dtype=float)
        fee_cost = float(row.get("fee_cost", 0.0))
        nav *= (1.0 - fee_cost)

        sub_days = daily_rets.loc[(daily_rets.index > dt_start) & (daily_rets.index <= dt_end)]
        for day_dt, r_row in sub_days.iterrows():
            r_vec = r_row.values.astype(float)
            port_r = float(np.dot(cur_w, r_vec))
            nav *= (1.0 + port_r)
            peak = max(peak, nav)
            dd = (peak - nav) / peak if peak > 0 else 0.0
            records.append({
                "date": day_dt,
                "nav": nav,
                "peak": peak,
                "drawdown": dd,
                "daily_return": port_r,
            })
            drifted = cur_w * (1.0 + r_vec)
            s = drifted.sum()
            if s > 0:
                cur_w = drifted / s

    if not records:
        return pd.DataFrame(columns=["nav", "peak", "drawdown", "daily_return"])
    return pd.DataFrame(records).set_index("date")


def run_backtest(
    config: StrategyConfig,
    start_date: str | None = None,
    end_date: str | None = None,
    data_path: str | Path | None = None,
    pe_path: str | Path | None = None,
    track_weight_drift: bool = False,
    daily_nav_path: str | Path | None = None,
) -> BacktestResult:
    """
    统一回测引擎。

    流程：
    1. data_loader.load_nav_data() + load_pe_percentile()
    2. data_loader.resample_weekly()（若需要）
    3. factors.compute_all_factors()
    4. 逐周循环：评分 → 选股 → 防御 → 止损 → 分配 → 调仓 → 扣费
    5. 汇总绩效指标 (D5 softmax integrated)

    Args:
        config: 策略配置
        start_date: 回测起始日期（覆盖 config）
        end_date: 回测结束日期（覆盖 config）
        data_path: NAV 数据路径（覆盖 config）
        pe_path: PE 数据路径（覆盖 config）

    Returns:
        BacktestResult
    """
    # === 1. 数据加载 ===
    _nav_path = data_path or config.nav_path
    _pe_path = pe_path or config.pe_path

    # 解析相对路径
    project_root = Path(__file__).resolve().parent.parent
    if not Path(_nav_path).is_absolute():
        _nav_path = project_root / _nav_path
    if _pe_path and not Path(_pe_path).is_absolute():
        _pe_path = project_root / _pe_path

    nav_df = load_nav_data(_nav_path)
    weekly_nav = resample_weekly(nav_df, anchor=config.anchor)
    if getattr(config, 'cash_etf_enabled', False) and not any(
        any(k in col for k in ('货基', '货币', '短融')) for col in weekly_nav.columns
    ):
        # 5-ETF 合成对抗/OOS路径自动补齐保守货币ETF列(年化低于 rf=2.5%, 不引入额外超额收益)
        _r_w = (1.0 + getattr(config, 'cash_synthetic_annual_rate', 0.020)) ** (1.0 / 52.0) - 1.0
        weekly_nav = weekly_nav.copy()
        weekly_nav['货基ETF'] = 100.0 * ((1.0 + _r_w) ** np.arange(len(weekly_nav)))

    # PE 数据
    pe_df = None
    if _pe_path and Path(_pe_path).exists():
        pe_df = load_pe_percentile(_pe_path)

    # === 2. 日期过滤 ===
    start = start_date or config.start_date
    end = end_date or config.end_date
    if start:
        weekly_nav = weekly_nav[weekly_nav.index >= pd.to_datetime(start)]
    if end:
        weekly_nav = weekly_nav[weekly_nav.index <= pd.to_datetime(end)]

    # === 3. 因子计算 ===
    # --- v4.6 PE 防御调制预计算 (慢变量, pe_defense_enabled 时才计算; 对齐口径
    #     同 C1/E2 探针: 5年滚动分位 + shift(1) 防前视 + ffill asof 周一→周五标签) ---
    # --- v4.7/v4.8 QDII 513100 溢价减仓预计算 (仅对真实市场数据生效; 合成 GARCH/Bootstrap 临时路径无真实溢价, 自动跳过防日历泄漏) ---
    _is_synthetic_path = any(
        tok in str(_nav_path) for tok in ('_synth_', '_score_', '_boot_', '_oos_', '/tmp/', 'adversarial/_')
    )
    _qdii_premium_values = None
    if getattr(config, 'qdii_premium_enabled', False) and not _is_synthetic_path:
        _prem_p = Path(getattr(config, 'qdii_premium_path', 'data/experiments/v4_7_fullday/premium_513100SH_latest.csv'))
        if not _prem_p.is_absolute():
            _prem_p = project_root / _prem_p
        if _prem_p.exists():
            _pdf = pd.read_csv(_prem_p)
            _pdf['date'] = pd.to_datetime(_pdf['date'])
            _ps = _pdf.set_index('date')['premium'].sort_index()
            _lag_d = int(getattr(config, 'qdii_premium_lag_days', 2))
            if _lag_d > 0:
                _ps = _ps.shift(_lag_d)
            # 仅在周频索引与真实日期区间重叠时映射，避免合成路径误用真实日期外推
            _aligned = _ps.reindex(weekly_nav.index, method='ffill', limit=10)
            _qdii_premium_values = _aligned.values

    _pe_defense_values = None
    if config.pe_defense_enabled and pe_df is not None and not pe_df.empty:
        _pe_pct = calculate_pe_percentile(pe_df, window_years=config.pe_window_years)
        _pe_pct = _pe_pct.shift(1).reindex(weekly_nav.index, method="ffill")
        _pe_defense_values = _pe_pct["pe_percentile"].values

    # --- PVD: 加载周频成交量数据（仅 pvd_enabled 时）---
    weekly_vol = None
    if config.pvd_enabled:
        from src.data_loader import load_weekly_volume_from_cache
        _cache_dir = project_root / 'data' / 'experiments' / 'tushare_cache'
        if _cache_dir.exists():
            weekly_vol = load_weekly_volume_from_cache(
                _cache_dir, weekly_nav.index, list(weekly_nav.columns))

    config_dict = {
        'factors': {
            'mom_window': config.mom_window,
            'vol_window': config.vol_window,
            'vol_ddof': config.vol_ddof,
            'pe_window_years': config.pe_window_years,
            'ewma_factors_enabled': config.ewma_factors_enabled,
            'ewma_mom_halflife': config.ewma_mom_halflife,
            'ewma_vol_halflife': config.ewma_vol_halflife,
            'vol_taper_enabled': config.vol_taper_enabled,
            'vol_taper_window': config.vol_taper_window,
            'vol_taper_len': config.vol_taper_len,
            'vol_taper_lag_fix': getattr(config, 'vol_taper_lag_fix', False),
            'pvd_enabled': config.pvd_enabled,
            'pvd_window': config.pvd_window,
            'pvd_min_periods': config.pvd_min_periods,
        }
    }
    factors = compute_all_factors(weekly_nav, pe_df, config_dict, weekly_vol=weekly_vol)
    momentum = factors['momentum']
    volatility = factors['volatility']

    # === T32: 成分股信号加载（CWM + CONC）===
    _constituent_raw = {}  # end_date_str -> {etf_name -> {'cwm': float, 'conc': float}}
    _constituent_enabled = config.constituent_signals_enabled
    if _constituent_enabled:
        signals_path = project_root / config.constituent_signals_path
        if signals_path.exists():
            import csv as _csv
            with open(signals_path, newline='', encoding='utf-8') as f:
                reader = _csv.DictReader(f)
                for row in reader:
                    d = row['end_date'].strip()
                    etf = row['etf_name'].strip()
                    _constituent_raw.setdefault(d, {})[etf] = {
                        'cwm': float(row.get('cwm', 0) or 0),
                        'conc': float(row.get('conc', 0) or 0),
                    }

    # === 4. 转为 numpy 加速回测 ===
    w_prices = weekly_nav.values
    w_index = weekly_nav.index
    n_weeks = len(w_index)
    w_rets = np.diff(w_prices, axis=0) / w_prices[:-1]

    # 因子转为 numpy（对齐回测逻辑）
    mom_values = momentum.values
    vol_values = volatility.values

    # ETF 索引（动态分类）
    etf_names = list(weekly_nav.columns)
    n_etfs = len(etf_names)
    off_idx, def_idx, NASDAQ_IDX = classify_etfs(etf_names)
    CSI500_IDX = etf_names.index('中证500ETF') if '中证500ETF' in etf_names else -1

    # === T32: 构建成分股信号前向填充查找表（必须在此处，w_index 已定义）===
    constituent_signal_lookup = {}  # week_date_str -> {etf_name -> {'cwm': float, 'conc': float}}
    if _constituent_enabled and _constituent_raw:
        sorted_sig_dates = sorted(_constituent_raw.keys())
        for week_dt in w_index:
            week_str = week_dt.strftime('%Y%m%d')
            # 找到 <= week_str 的最新季度末信号日期
            best_date = None
            for sd in sorted_sig_dates:
                if sd <= week_str:
                    best_date = sd
                else:
                    break
            if best_date:
                constituent_signal_lookup[week_str] = _constituent_raw.get(best_date, {})

    # === T35: 市场状态分类器加载 ===
    _regime_enabled = config.regime_enabled
    _regime_lookup = {}
    _regime_3state = config.regime_3state
    if _regime_enabled:
        regime_path = project_root / config.regime_data_path
        if regime_path.exists():
            regime_df = load_regime_data(str(regime_path))
            if _regime_3state:
                _regime_lookup = build_regime_lookup_3state(regime_df)
                print(f"  [regime] Loaded {len(_regime_lookup)} 3-state regime classifications")
            else:
                _regime_lookup = build_regime_lookup(regime_df)
                print(f"  [regime] Loaded {len(_regime_lookup)} regime classifications")
        else:
            print(f"  [regime] WARNING: regime data not found at {regime_path}")
            _regime_enabled = False

    # === 5. 逐周回测 ===
    # EWMA 无硬预热窗口但前几期不稳定;保守取 max(原始窗口, halflife*2)
    if config.ewma_factors_enabled:
        start_idx = max(config.ewma_mom_halflife * 2, config.ewma_vol_halflife * 2, config.vol_window, config.mom_window)
    elif config.vol_taper_enabled:
        start_idx = max(config.vol_taper_window, config.mom_window)
    else:
        start_idx = max(config.vol_window, config.mom_window)
    nav = 1.0
    peak = 1.0
    last_alloc = np.zeros(n_etfs)
    last_selected = None
    prev_hl_gear = None  # 上一次选中的进攻 ETF（用于 score_margin 过滤）
    pending_selected = None  # 趋势确认：候选进攻对（indices frozenset）
    pending_count = 0        # 候选对连续保持的周数
    gap_history = []
    snr_state = {}  # v4.0 SNR 自适应持久状态
    eff_rebal_threshold = config.rebalance_threshold  # 默认值,SNR 模式下逐周更新         # 动态margin: score gap历史记录
    max_dd = 0.0

    # 止损状态（原始 + 三层 + 状态感知）
    in_stop_loss = False
    stop_loss_weeks = 0
    stop_loss_level = 0      # 三层止损当前层级 (0=无, 1=L1, 2=L2, 3=L3)
    tiered_recovery_weeks = 0  # 三层止损恢复计数
    recent_weekly_rets = []   # 最近几周策略收益率（用于 L3 熔断判断）

    # 市场状态感知止损状态
    recovery_ctr = 0
    in_recovery = False
    previous_def = 0.0
    market_state = MarketState.NORMAL  # 当前市场状态

    weekly_records = []

    # === PVD 条件激活预计算（循环外一次性，零开销当 pvd_enabled=False）===
    _pvd_active = config.pvd_enabled and 'pvd' in factors
    _pvd_values = None
    _pvd_gate_lo = _pvd_gate_hi = None
    if _pvd_active:
        _pvd_values = factors['pvd'].values  # (n_weeks, n_etfs)
        # 审查修复(前视偏差): 原全样本 p25/p75 含未来数据, 改为 expanding 无前视门限
        # (共享 engine_core.compute_pvd_vol_gates, 与 rebalance_live 同口径)
        _pvd_gate_lo, _pvd_gate_hi = compute_pvd_vol_gates(
            vol_values[:, NASDAQ_IDX], config.pvd_vol_pct_range)

    for i in range(start_idx, n_weeks - 1):
        date = w_index[i]

        # --- D1: 动态动量/波动率权重 (P1, 默认关闭, 纯无状态) ---
        if config.d1_enabled:
            d1_mom_w, d1_vol_w = compute_dynamic_weights(w_rets, i, config, off_idx=off_idx)
        else:
            d1_mom_w, d1_vol_w = config.mom_w, config.vol_w

        # --- T35: 市场状态分类器 → 参数覆写 ---
        current_regime = Regime.CAUTIOUS  # default
        eff_mom_w = d1_mom_w
        eff_vol_w = d1_vol_w
        eff_top_n = config.top_n
        eff_def_alloc = config.def_alloc
        eff_stop_loss = config.stop_loss

        if _regime_enabled and _regime_lookup:
            date_str = date.strftime('%Y%m%d')
            regime_info = _regime_lookup.get(date_str)
            if regime_info:
                current_regime = regime_info['regime']
                if _regime_3state:
                    overrides = get_regime_overrides_3state(current_regime, config.regime_overrides)
                else:
                    overrides = get_regime_overrides(current_regime, config.regime_overrides)
                if overrides:
                    eff_mom_w = overrides.get('mom_w_override', eff_mom_w)
                    eff_vol_w = overrides.get('vol_w_override', eff_vol_w)
                    eff_top_n = overrides.get('top_n_override', eff_top_n)
                    eff_def_alloc = overrides.get('def_alloc_override', eff_def_alloc)
                    eff_stop_loss = overrides.get('stop_loss_override', eff_stop_loss)

        # --- Phase 5b: Regime-conditional softmax resolution ---
        eff_softmax_enabled = config.softmax_enabled
        eff_softmax_temperature = config.softmax_temperature
        eff_softmax_hard_top_n = config.softmax_hard_top_n_fallback

        if current_regime in config.softmax_regime_enabled:
            eff_softmax_enabled = config.softmax_regime_enabled[current_regime]
        if current_regime in config.softmax_regime_temperature:
            eff_softmax_temperature = config.softmax_regime_temperature[current_regime]

        # --- 评分 ---
        scores_vec = np.full(n_etfs, -np.inf)
        for j in off_idx:
            mom_val = mom_values[i, j]
            vol_val = vol_values[i, j]
            if not np.isnan(mom_val) and not np.isnan(vol_val):
                scores_vec[j] = eff_mom_w * mom_val - eff_vol_w * vol_val

        # --- T32: 成分股信号加分（CWM + CONC）---
        if _constituent_enabled and constituent_signal_lookup:
            date_str = date.strftime('%Y%m%d')
            sigs = constituent_signal_lookup.get(date_str, {})
            if sigs:
                for j in off_idx:
                    etf = etf_names[j]
                    if etf in sigs and not np.isnan(scores_vec[j]):
                        cwm_val = sigs[etf].get('cwm', 0.0)
                        conc_val = sigs[etf].get('conc', 0.0)
                        scores_vec[j] += config.cwm_weight * cwm_val + config.conc_weight * conc_val

        # --- PVD 条件激活 (v4.5 / v4.7) ---
        if _pvd_active:
            _nv = vol_values[i, NASDAQ_IDX]
            if not np.isnan(_nv) and _pvd_gate_lo[i] <= _nv <= _pvd_gate_hi[i]:
                _pvd_mode = getattr(config, 'pvd_gate_mode', 'legacy')
                _gap = np.inf
                if _pvd_mode == 'offensive_score_23':
                    # v4.7 修正口径：仅看进攻层综合评分 #top_n 与 #(top_n+1) 的临界差距
                    _off_sc = sorted([scores_vec[j] for j in off_idx if np.isfinite(scores_vec[j])], reverse=True)
                    if len(_off_sc) > eff_top_n:
                        _gap = _off_sc[eff_top_n - 1] - _off_sc[eff_top_n]
                else:
                    # legacy v4.5/v4.6 口径：全池原始动量 #1 - #2
                    _valid_mom = [(mom_values[i, j], j) for j in range(n_etfs)
                                  if not np.isnan(mom_values[i, j]) and mom_values[i, j] > -np.inf]
                    if len(_valid_mom) >= 2:
                        _valid_mom.sort(key=lambda x: x[0], reverse=True)
                        _gap = _valid_mom[0][0] - _valid_mom[1][0]
                if _gap < config.pvd_score_gap_threshold:
                    for j in off_idx:
                        if not np.isnan(_pvd_values[i, j]) and scores_vec[j] > -np.inf:
                            scores_vec[j] += config.pvd_w * _pvd_values[i, j]

        # --- 选 top_n (or softmax all-offensive) ---
        off_scores = [(scores_vec[j], j) for j in off_idx if np.isfinite(scores_vec[j])]
        off_scores.sort(key=lambda x: x[0], reverse=True)

        # D5: Softmax initial selection — ALL offensive ETFs
        if eff_softmax_enabled:
            selected_off = [j for _, j in off_scores]
        else:
            selected_off = [j for _, j in off_scores[:eff_top_n]]

        # --- Score Margin: 防噪声换仓（仅非 softmax 模式）---
        if not eff_softmax_enabled and last_selected is not None:
            if len(off_scores) > eff_top_n:
                gap = off_scores[eff_top_n - 1][0] - off_scores[eff_top_n][0]
                # v4.0 SNR 自适应 or v3.1 dynamic_margin
                if config.snr_adaptive_enabled:
                    nasdaq_vol_i = vol_values[i, 0] if vol_values[i, 0] > 0 else 0.18
                    eff_margin, eff_rebal_threshold, snr_state = compute_snr_margin(
                        gap, nasdaq_vol_i, snr_state, config)
                else:
                    eff_margin, gap_history = compute_score_margin(gap, gap_history, config)
                    eff_rebal_threshold = config.rebalance_threshold

                if config.score_margin > 0 or config.dynamic_margin_sensitivity > 0 or config.snr_adaptive_enabled:
                    if gap < eff_margin:
                        valid_last = [j for j in last_selected if j in off_idx and np.isfinite(scores_vec[j])]
                        if len(valid_last) == eff_top_n:
                            selected_off = valid_last
            else:
                # off_scores <= eff_top_n: no gap to track, keep gap_history fresh
                pass

        # --- Trend Confirmation: 趋势确认（候选对连续N周一致才切换）---
        # 使用共享函数 (engine_core.apply_trend_confirmation)
        if config.trend_confirm_weeks > 0 and not eff_softmax_enabled and last_selected is not None:
            selected_off, pending_selected, pending_count = apply_trend_confirmation(
                selected_off, last_selected, pending_selected, pending_count, config
            )

        # --- D4: 单ETF动量过滤器 (P0, 默认关闭, 纯无状态) ---
        # D4 runs before softmax — filters weak ETFs before weights are computed
        extra_defense = 0.0
        if config.d4_enabled:
            selected_off, extra_defense = apply_individual_momentum_filter(
                selected_off, w_rets, i, config, scores_vec, off_idx=off_idx
            )

        # --- D5: Softmax-Weighted Allocation (computed AFTER D4 filter) ---
        sm_weights = None
        if eff_softmax_enabled and selected_off:
            # T26b: Clamp to hard_top_n before softmax — only top N ETFs get weight
            selected_top = selected_off[:eff_softmax_hard_top_n]
            off_scores_dict = {etf_names[j]: float(scores_vec[j]) for j in selected_top
                               if not np.isnan(scores_vec[j])}
            sm_weights = compute_softmax_allocation(off_scores_dict, eff_softmax_temperature)

        # --- 波动率防御调节（v4.6 仅用纳指 / v4.7 多资产或组合目标波动率）---
        nasdaq_vol = vol_values[i, NASDAQ_IDX]
        _vdef_mode = getattr(config, 'vol_defense_mode', 'nasdaq')
        if _vdef_mode == 'nasdaq' or not selected_off:
            def_ratio = calculate_defense_ratio(nasdaq_vol, config, base_def_alloc=eff_def_alloc)
        elif _vdef_mode == 'offensive_max':
            _sel_vols = [vol_values[i, j] for j in selected_off if not np.isnan(vol_values[i, j])]
            _trig_vol = max(_sel_vols) if _sel_vols else nasdaq_vol
            def_ratio = calculate_defense_ratio(_trig_vol, config, base_def_alloc=eff_def_alloc)
        elif _vdef_mode == 'offensive_blend':
            _sel_vols = [vol_values[i, j] for j in selected_off if not np.isnan(vol_values[i, j])]
            _max_sel = max(_sel_vols) if _sel_vols else nasdaq_vol
            _a = getattr(config, 'vol_blend_alpha', 0.50)
            _trig_vol = (nasdaq_vol + _a * max(0.0, _max_sel - nasdaq_vol)) if not np.isnan(nasdaq_vol) else _max_sel
            def_ratio = calculate_defense_ratio(_trig_vol, config, base_def_alloc=eff_def_alloc)
        elif _vdef_mode == 'portfolio_target':
            _sel_vols = [vol_values[i, j] for j in selected_off if not np.isnan(vol_values[i, j])]
            if _sel_vols:
                # 近似进攻组合波动率（按 inv-vol 均权近似，保守取均值 * 0.85 或直接均值）
                _est_off_vol = float(np.mean(_sel_vols))
                _tgt = getattr(config, 'portfolio_target_vol', 0.08)
                _raw_def = 1.0 - _tgt / max(_est_off_vol, 1e-6)
                def_ratio = float(np.clip(_raw_def, eff_def_alloc, config.max_def))
            else:
                def_ratio = calculate_defense_ratio(nasdaq_vol, config, base_def_alloc=eff_def_alloc)
        else:
            def_ratio = calculate_defense_ratio(nasdaq_vol, config, base_def_alloc=eff_def_alloc)

        # --- Layer 3.5: 危机相关性收敛保护 ---
        # v4.6: directed_boost 分级应用 (预研 exp_directed_boost.md T1+V3):
        #   显性危机 (EWMA corr > corr_split) 满额防御 boost;
        #   灰区 (≤ corr_split) 定向降进攻 def += b×(1−def), 避免 bond_bear 中
        #   把权重推向下跌中的防御资产。
        if config.directed_boost_enabled:
            crisis_boost, _corr_level = compute_crisis_boost_directed(
                w_rets, i, off_idx, config)
            if crisis_boost > 0:
                if _corr_level > config.directed_boost_corr_split:
                    def_ratio = min(def_ratio + crisis_boost, 1.0)
                else:
                    def_ratio = min(def_ratio + crisis_boost * (1.0 - def_ratio), 1.0)
        else:
            # 使用共享函数 (engine_core.compute_crisis_boost)
            crisis_boost = compute_crisis_boost(w_rets, i, off_idx, config)
            if crisis_boost > 0:
                def_ratio = min(def_ratio + crisis_boost, 1.0)

        # --- M3: 中证500 vol 危机加成 ---
        ashare_boost = compute_ashare_vol_boost(vol_values, i, CSI500_IDX, config)
        if ashare_boost > 0:
            def_ratio = min(def_ratio + ashare_boost, 1.0)

        # --- v4.6: PE 估值防御调制 (慢变量; 高估值期抬升防御下限, E2 门禁 PASS) ---
        if _pe_defense_values is not None:
            _pe_v = _pe_defense_values[i]
            if not np.isnan(_pe_v) and _pe_v > config.pe_defense_pct_threshold:
                def_ratio = min(def_ratio + config.pe_defense_delta, config.max_def)

        # --- 市场状态感知止损（P1 Fix #1, 替代三层止损）---
        if config.stateful_stop_loss:
            # 计算状态判定所需信号
            # nasdaq_12w_ret: 从 w_rets 历史计算
            if i >= 12:
                nasdaq_12w_ret = np.prod(1 + w_rets[i-12:i, NASDAQ_IDX]) - 1
            else:
                nasdaq_12w_ret = 0.0

            # nasdaq_vol_pct: 纳指20w波动率在2年(104周)窗口内的百分位
            if i >= 20:
                current_vol = np.std(w_rets[i-20:i, NASDAQ_IDX], ddof=config.vol_ddof) * np.sqrt(52)
                vol_history = [np.std(w_rets[max(0, j-20):j, NASDAQ_IDX], ddof=config.vol_ddof) * np.sqrt(52)
                               for j in range(max(20, i-104), i+1)]
                nasdaq_vol_pct = sum(1 for v in vol_history if v < current_vol) / len(vol_history)
            else:
                nasdaq_vol_pct = 0.5  # 默认中位

            # 当前回撤
            dd_current = (peak - nav) / peak if peak > 0 else 0.0

            market_state = detect_market_state(nasdaq_12w_ret, nasdaq_vol_pct, dd_current, config)

            ss_def, in_recovery, recovery_ctr = check_stop_loss_stateful(
                nav, peak, market_state, config, previous_def, recovery_ctr, in_recovery
            )
            if ss_def > 0:
                def_ratio = max(def_ratio, ss_def)
            previous_def = ss_def

        # --- 止损保护（Phase A-2 分层 vs D1 三层 vs 原始单层）---
        if config.ptiered_stop_loss:
            level, forced_def = check_stop_loss_ptiered(nav, peak, config)
            def_ratio = max(def_ratio, forced_def)
        elif config.tiered_stop_loss:
            weekly_ret_realized = recent_weekly_rets[-1] if recent_weekly_rets else 0.0

            level, forced_def = check_stop_loss_tiered(
                nav, peak, weekly_ret_realized, recent_weekly_rets, config
            )
            if level >= 2:
                # L2/L3: 强制高防御 + 恢复期计数
                def_ratio = forced_def
                if stop_loss_level == 0:
                    stop_loss_level = level
                    tiered_recovery_weeks = 0
            elif level == 1:
                # L1: 预警 — 防御比例至少 50%
                def_ratio = max(def_ratio, forced_def)
                stop_loss_level = 0
                tiered_recovery_weeks = 0
            else:
                # 无触发
                if stop_loss_level >= 2:
                    # 恢复期内保持高防御
                    def_ratio = config.l2_defense
                    tiered_recovery_weeks += 1
                    recovery_needed = (
                        config.l2_recovery_weeks if stop_loss_level == 2
                        else config.l3_recovery_weeks
                    )
                    if tiered_recovery_weeks >= recovery_needed:
                        stop_loss_level = 0
                        tiered_recovery_weeks = 0
                else:
                    stop_loss_level = 0
                    tiered_recovery_weeks = 0
        elif not config.stateful_stop_loss:
            # 原始单层止损逻辑（保持不变）
            if not in_stop_loss and check_stop_loss(nav, peak, eff_stop_loss):
                in_stop_loss = True
                stop_loss_weeks = 0

            if in_stop_loss:
                def_ratio = max(def_ratio, config.max_def)  # 审计 M3: 用 max_def 而非硬编码
                stop_loss_weeks += 1
                if stop_loss_weeks >= config.recovery_weeks:
                    in_stop_loss = False

        # --- D4 extra_defense: max(vol阶段防御, D4额外防御) ---
        def_ratio = max(def_ratio, extra_defense)

        # --- 构建仓位 (使用增强的 allocate()) ---
        # 动态hongli_ratio：使用共享函数 (engine_core.compute_dynamic_hongli)
        if def_idx and len(def_idx) >= 2:
            hl_vol = vol_values[i, def_idx[0]]
            eff_hl_ratio = compute_dynamic_hongli(hl_vol, config)
        else:
            eff_hl_ratio = config.hongli_ratio

        # --- v4.7/v4.8 国债走弱防御切换 (严格因果: 仅用 nav_values[:i+1]) ---
        _cash_ids = [j for j in def_idx if any(k in etf_names[j] for k in ('货基', '货币', '短融'))]
        _bond_ids = [j for j in def_idx[1:] if j not in _cash_ids] if len(def_idx) >= 2 else []
        _bond_idx = _bond_ids[0] if _bond_ids else None
        _cash_idx = _cash_ids[0] if _cash_ids else None
        _bond_to_cash = getattr(config, 'cash_base_ratio', 0.0) if _cash_idx is not None else 0.0

        if getattr(config, 'bond_stress_enabled', False) and _bond_idx is not None:
            _nav_arr = weekly_nav.values
            _bm_w = getattr(config, 'bond_stress_mom_window', 8)
            _bd_w = getattr(config, 'bond_stress_dd_window', 26)
            _b_mom = (_nav_arr[i, _bond_idx] / _nav_arr[i - _bm_w, _bond_idx] - 1.0) if i >= _bm_w else 0.0
            _b_peak = float(np.max(_nav_arr[max(0, i - _bd_w):i + 1, _bond_idx]))
            _b_dd = (_b_peak - float(_nav_arr[i, _bond_idx])) / _b_peak if _b_peak > 0 else 0.0
            _bond_stressed = (
                _b_mom < getattr(config, 'bond_stress_mom_threshold', 0.0)
                or _b_dd > getattr(config, 'bond_stress_dd_threshold', 0.015)
            )
            if _bond_stressed:
                _shift = float(getattr(config, 'bond_stress_shift', 0.80))
                if _cash_idx is not None:
                    _bond_to_cash = max(_bond_to_cash, _shift)
                elif len(def_idx) >= 2:
                    # 5-ETF 国债走弱切换: 仅当红利低波相对国债动量更强时，将部分国债份额转向红利低波
                    _hl_idx = def_idx[0]
                    _hl_mom = (_nav_arr[i, _hl_idx] / _nav_arr[i - _bm_w, _hl_idx] - 1.0) if i >= _bm_w else 0.0
                    if _hl_mom > _b_mom:
                        _cap = float(getattr(config, 'bond_stress_5etf_hl_cap', 0.90))
                        eff_hl_ratio = min(_cap, eff_hl_ratio + (1.0 - eff_hl_ratio) * _shift)

        # D5: Softmax-Weighted Allocation (特殊路径, DISABLED in v3.0)
        if sm_weights is not None:
            alloc = allocate(
                [], def_ratio, config,
                etf_names=etf_names, off_idx=off_idx, def_idx=def_idx,
                eff_hl_ratio=eff_hl_ratio,
            )
            for j in selected_off:
                etf_name = etf_names[j]
                alloc[j] = (1 - def_ratio) * sm_weights.get(etf_name, 0.0)
        else:
            # 常规路径: inv-vol or equal-weight, 使用增强 allocate()
            off_weights = None
            if config.inv_vol_enabled and selected_off:
                off_weights = compute_inv_vol_weights(
                    w_rets, selected_off, i, config.inv_vol_window, config.vol_ddof
                )

            selected_names = [etf_names[j] for j in selected_off] if selected_off else []
            use_static_cap = config.max_single_alloc < 1.0 and not config.dynamic_weight_cap
            # 无有效进攻标的时（如预热首周 vol=NaN），剩余仓位全部归防御，与 rebalance_live.py 一致
            eff_def_for_alloc = 1.0 if not selected_names else def_ratio
            alloc = allocate(
                selected_names, eff_def_for_alloc, config,
                etf_names=etf_names, off_idx=off_idx, def_idx=def_idx,
                eff_hl_ratio=eff_hl_ratio,
                off_weights=off_weights,
                apply_cap=use_static_cap,
                bond_to_cash_ratio=_bond_to_cash,
            )

        # --- v4.8 红利低波/自建Div10 三档阶梯量化 (严守宏观防御总仓, 消除微调碎单) ---
        _hl_idx_gear = def_idx[0] if def_idx else None
        if getattr(config, 'hongli_gear_enabled', False) and _hl_idx_gear is not None:
            alloc, prev_hl_gear = apply_hongli_gear(
                alloc, prev_hl_gear, _hl_idx_gear, _bond_idx, _cash_idx, config
            )

        # --- v4.7/v4.8 QDII 513100 溢价减仓 (纳指溢价超阈值时按阶梯减仓并转入低波防御资产) ---
        if _qdii_premium_values is not None and alloc[NASDAQ_IDX] > 0:
            _pv = _qdii_premium_values[i]
            if not np.isnan(_pv):
                _hc = 0.0
                for _thr, _frac in sorted(getattr(config, 'qdii_premium_tiers', ((0.05, 0.50),))):
                    if _pv > _thr:
                        _hc = _frac
                if _hc > 0:
                    _cut = alloc[NASDAQ_IDX] * _hc
                    alloc[NASDAQ_IDX] -= _cut
                    _dest = _cash_idx if _cash_idx is not None else _bond_idx
                    if _dest is not None:
                        alloc[_dest] += _cut

        # --- 权重上限（D2B）— 仅 dynamic_cap 路径需要单独处理 ---
        if config.max_single_alloc < 1.0 and config.dynamic_weight_cap:
            alloc = apply_max_alloc_cap(
                alloc, config.max_single_alloc, off_idx,
                overflow_to_defense_only=config.overflow_to_defense_only,
                dynamic_cap=True,
                market_state=market_state if config.stateful_stop_loss else None,
                config=config,
                def_idx=def_idx
            )

        # --- 调仓阈值检查 ---
        if i > start_idx:
            max_change = np.max(np.abs(alloc - last_alloc))
            _reb_thresh = eff_rebal_threshold if config.snr_adaptive_enabled else config.rebalance_threshold
            if max_change < _reb_thresh:
                alloc = last_alloc.copy()

        # --- 调仓手续费 ---
        turnover = np.sum(np.abs(alloc - last_alloc))
        fee_cost = turnover * config.fee_rate
        _hl_extra_fee = float(getattr(config, 'hongli_gear_extra_fee', 0.0))
        if (
            i > start_idx
            and getattr(config, 'hongli_gear_enabled', False)
            and _hl_extra_fee > 0.0
            and _hl_idx_gear is not None
        ):
            fee_cost += abs(float(alloc[_hl_idx_gear] - last_alloc[_hl_idx_gear])) * _hl_extra_fee

        # --- 周收益 ---
        wret = sum(
            alloc[j] * w_rets[i, j]
            for j in range(n_etfs)
            if not np.isnan(w_rets[i, j])
        )
        # 汇率对冲成本（仅当配置启用）：按纳指仓位比例计提周度成本
        if config.hedge_cost_weekly > 0:
            wret -= alloc[NASDAQ_IDX] * config.hedge_cost_weekly
        nav *= (1 + wret - fee_cost)
        peak = max(peak, nav)

        # 追踪最近几周策略收益率（用于 L3 熔断判断）
        recent_weekly_rets.append(wret - fee_cost)

        dd = (peak - nav) / peak
        if dd > max_dd:
            max_dd = dd

        # --- 记录 ---
        record = {
            'date': w_index[i + 1],  # 下一周才知道收益
            'nav': nav,
            'peak': peak,
            'drawdown': dd,
            'weekly_return': wret - fee_cost,
            'def_ratio': def_ratio,
            'in_stop_loss': in_stop_loss,
            'stop_loss_level': stop_loss_level,
            'market_state': str(market_state),
            'regime': str(current_regime.value),
            'nasdaq_vol': nasdaq_vol,
            'turnover': turnover,
            'fee_cost': fee_cost,
        }
        # 记录仓位
        for k, etf in enumerate(etf_names):
            record[f'weight_{etf}'] = alloc[k]

        weekly_records.append(record)
        if track_weight_drift or getattr(config, 'track_weight_drift', False):
            # 按本周实际收益更新自然漂移后的期末权重，避免未调仓周"免费再平衡"
            drifted = np.array([
                alloc[j] * (1.0 + (0.0 if np.isnan(w_rets[i, j]) else w_rets[i, j]))
                for j in range(n_etfs)
            ], dtype=float)
            drifted_sum = drifted.sum()
            last_alloc = (drifted / drifted_sum) if drifted_sum > 0 else alloc.copy()
        else:
            last_alloc = alloc.copy()
        last_selected = selected_off.copy()

    # === 6. 构建 nav_series ===
    nav_df_result = pd.DataFrame(weekly_records)
    nav_df_result['date'] = pd.to_datetime(nav_df_result['date'])
    nav_df_result = nav_df_result.set_index('date')

    # === 7. 计算指标 ===
    metrics = compute_metrics(
        nav_df_result, config.risk_free_rate,
        def_baseline=config.def_alloc,  # v4.2 fix: 防御周口径跟随 config.def_alloc, 不再硬编码 0.25
    )
    metrics['weekly_max_drawdown'] = metrics['max_drawdown']

    # === 7b. 日粒度盯市净值与日频最大回撤（若存在日频复权净值文件）===
    daily_nav_series = None
    _daily_path = None
    if daily_nav_path is not None:
        _daily_path = Path(daily_nav_path)
    elif data_path is None:
        _cfg_daily = getattr(config, 'daily_nav_path', None)
        if _cfg_daily:
            _dp = Path(_cfg_daily)
            if not _dp.is_absolute():
                _dp = project_root / _dp
            if _dp.exists():
                _daily_path = _dp
        if _daily_path is None:
            _default_daily = project_root / 'data' / 'all_etfs_daily_nav.csv'
            if _default_daily.exists():
                _daily_path = _default_daily

    if _daily_path is not None and _daily_path.exists():
        _daily_df = pd.read_csv(_daily_path, index_col=0, parse_dates=True)
        if getattr(config, 'cash_etf_enabled', False) and '货基ETF' in etf_names and '货基ETF' not in _daily_df.columns:
            _dt_days = (_daily_df.index - _daily_df.index[0]).days.to_numpy(dtype=float)
            _daily_df = _daily_df.copy()
            _daily_df['货基ETF'] = (1.0 + getattr(config, 'cash_synthetic_annual_rate', 0.020)) ** (_dt_days / 365.25)
        daily_nav_series = compute_daily_nav_curve(
            nav_df_result, w_index, _daily_df, etf_names=etf_names
        )
        if not daily_nav_series.empty:
            d_maxdd = float(daily_nav_series['drawdown'].max())
            d_maxdd_dt = str(daily_nav_series['drawdown'].idxmax().date())
            d_curdd = float(daily_nav_series['drawdown'].iloc[-1])
            metrics['daily_max_drawdown'] = d_maxdd
            metrics['daily_max_drawdown_date'] = d_maxdd_dt
            metrics['daily_current_drawdown'] = d_curdd
            metrics['daily_calmar_ratio'] = (
                metrics['annual_return'] / d_maxdd if d_maxdd > 0 else 0.0
            )

    return BacktestResult(
        nav_series=nav_df_result,
        metrics=metrics,
        config=config,
        weekly_records=weekly_records,
        daily_nav_series=daily_nav_series,
    )


def compute_metrics(
    nav_series: pd.DataFrame,
    risk_free_rate: float = 0.025,
    def_baseline: float = 0.25,
) -> dict:
    """
    从净值序列计算核心指标。

    Args:
        nav_series: 回测结果 DataFrame（含 nav, weekly_return 等列）
        risk_free_rate: 年化无风险利率
        def_baseline: 防御周口径基准 (def_ratio > 此值 记为防御周)。
                      run_backtest 会自动传 config.def_alloc; 直接调用者若不传保持 0.25 兼容。
                      v4.1 之前生产 def_alloc=0.25 恰等于此默认; v4.2 起改为跟随 config。

    Returns:
        {
            "total_return": 4.40,
            "annual_return": 0.1406,
            "max_drawdown": 0.0821,
            "sharpe_ratio": 1.102,
            "calmar_ratio": 1.71,
            "win_rate": 0.583,
            "avg_weekly_return": 0.0027,
            "std_weekly_return": 0.018,
            "annual_volatility": 0.13,
            "total_weeks": 674,
            "defensive_weeks": 135,
            "rebalance_count": 455,
        }
    """
    n_weeks = len(nav_series)
    final_nav = nav_series['nav'].iloc[-1]
    total_return = final_nav - 1.0

    weekly_returns = nav_series['weekly_return']

    annual_ret = annualize_return(total_return, n_weeks)
    max_dd = nav_series['drawdown'].max()
    sharpe = compute_sharpe(weekly_returns, risk_free_rate)
    calmar = compute_calmar(annual_ret, max_dd) if max_dd > 0 else float('inf')
    annual_vol = compute_annual_volatility(weekly_returns)
    win_rate = (weekly_returns > 0).mean()
    avg_wret = weekly_returns.mean()
    std_wret = weekly_returns.std()

    # 防御周数: def_ratio 严格大于 def_baseline (默认 0.25 兼容旧调用; 主路径由 run_backtest 传 config.def_alloc)
    def_weeks = int(nav_series['def_ratio'].gt(def_baseline).sum())

    # 调仓次数
    if 'turnover' in nav_series.columns:
        rebalance_count = int((nav_series['turnover'] > 0).sum())
    else:
        rebalance_count = 0

    return {
        'total_return': total_return,
        'annual_return': annual_ret,
        'max_drawdown': max_dd,
        'sharpe_ratio': sharpe,
        'calmar_ratio': calmar,
        'win_rate': win_rate,
        'avg_weekly_return': avg_wret,
        'std_weekly_return': std_wret,
        'annual_volatility': annual_vol,
        'total_weeks': n_weeks,
        'defensive_weeks': def_weeks,
        'rebalance_count': rebalance_count,
        'final_nav': final_nav,
    }
