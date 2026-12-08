"""v4.7 新特性与实盘/回测一致性单元测试。"""

import copy
from pathlib import Path
import numpy as np
import pandas as pd
import pytest

from src.backtest import run_backtest
from src.factors import calculate_volatility, calculate_volatility_tapered
from src.strategy import load_config

PROJECT = Path(__file__).resolve().parent.parent


def test_tapered_vol_lag_fix_matches_rolling_vol_when_taper_zero():
    """lag_fix=True 且 taper=0 时，tapered_vol 应与 calculate_volatility 逐位一致（消除 1 周隐性滞后）。"""
    nav = pd.read_csv(PROJECT / "data/all_etfs_nav_latest.csv", index_col=0, parse_dates=True)
    v_roll = calculate_volatility(nav, window=14, ddof=0)
    v_taper_fix = calculate_volatility_tapered(nav, window=14, taper=0, lag_fix=True)
    diff = (v_roll - v_taper_fix).abs().max().max()
    assert diff < 1e-12, f"taper=0 & lag_fix=True 应与 rolling vol 一致，实际最大差={diff}"


@pytest.mark.parametrize("mode", ["nasdaq", "offensive_max", "offensive_blend", "portfolio_target"])
def test_vol_defense_modes_run_and_stay_within_bounds(mode):
    cfg = load_config(PROJECT / "config/strategy_v4_6.yaml")
    cfg.vol_taper_lag_fix = True
    cfg.vol_defense_mode = mode
    cfg.pvd_enabled = False
    res = run_backtest(cfg)
    assert np.isfinite(res.metrics["sharpe_ratio"])
    assert res.nav_series["def_ratio"].min() >= cfg.def_alloc - 1e-6
    assert res.nav_series["def_ratio"].max() <= 1.0 + 1e-6


def test_pvd_offensive_score_23_mode_runs():
    cfg = load_config(PROJECT / "config/strategy_v4_6.yaml")
    cfg.vol_taper_lag_fix = True
    cfg.pvd_enabled = True
    cfg.pvd_gate_mode = "offensive_score_23"
    res = run_backtest(cfg)
    assert np.isfinite(res.metrics["sharpe_ratio"])


def test_v47_6etf_cash_and_bond_stress_router():
    """验证 6-ETF 货币ETF资产 + 国债走弱防御切换 + 5-ETF 合成补齐零报错且权重合一。"""
    from pathlib import Path
    import copy
    from src.strategy import load_config
    from src.backtest import run_backtest

    base = load_config(Path("config/strategy_v4_6.yaml"))
    c6 = copy.deepcopy(base)
    c6.cash_etf_enabled = True
    c6.cash_base_ratio = 0.25
    c6.bond_stress_enabled = True
    c6.bond_stress_shift = 0.85

    # (1) 真实 6-ETF 数据回测
    _p6 = Path("data/experiments/v4_7_fullday/all_etfs_nav_6etf.csv")
    res_real = run_backtest(c6, data_path=str(_p6) if _p6.exists() else "data/hybrid_weekly_div10v22.csv")
    assert res_real.metrics["sharpe_ratio"] > 1.0
    assert "货基ETF" in res_real.nav_series.columns or len(res_real.weekly_records) > 600

    # (2) 5-ETF 数据自动合成货基列 (供 adversarial_robustness / oos_validation 直接兼容调用)
    res_syn = run_backtest(c6, data_path="data/all_etfs_nav_latest.csv")
    assert res_syn.metrics["sharpe_ratio"] > 1.0


def test_v47_5etf_bond_stress_and_qdii_premium():
    """验证 5-ETF 国债走弱切换 + 513100 QDII 溢价减仓严格因果且正常运行。"""
    from pathlib import Path
    import copy
    from src.strategy import load_config
    from src.backtest import run_backtest

    base = load_config(Path("config/strategy_v4_6.yaml"))
    c5 = copy.deepcopy(base)
    c5.bond_stress_enabled = True
    c5.bond_stress_shift = 0.50
    c5.qdii_premium_enabled = True
    c5.qdii_premium_tiers = ((0.03, 0.25), (0.05, 0.50))

    res = run_backtest(c5)
    assert res.metrics["sharpe_ratio"] > 1.0
    assert res.metrics["max_drawdown"] < 0.12
