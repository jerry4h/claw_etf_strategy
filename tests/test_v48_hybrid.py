"""v4.8 生产版（6-ETF 短融债压路由 + Div10 v2.1 三档阶梯 + 513100 溢价路由）单元测试与一致性验证。"""

from __future__ import annotations

import copy
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

PROJECT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT))
sys.path.insert(0, str(PROJECT / "scripts"))

from src.backtest import run_backtest
from src.strategy import (
    StrategyConfig,
    apply_hongli_gear,
    apply_hongli_gear_dict,
    load_config,
)


def test_v48_config_loads_all_fields():
    cfg = load_config(PROJECT / "config/strategy_v4_8.yaml")
    assert cfg.version == "4.8"
    assert cfg.cash_etf_enabled is True
    assert cfg.cash_base_ratio == pytest.approx(0.0)
    assert cfg.cash_synthetic_annual_rate == pytest.approx(0.022)
    assert cfg.bond_stress_enabled is True
    assert cfg.bond_stress_shift == pytest.approx(0.60)
    assert cfg.hongli_gear_enabled is True
    assert cfg.hongli_gear_levels == (0.32, 0.16, 0.0)
    assert cfg.hongli_gear_deadband == pytest.approx(0.11)
    assert cfg.hongli_gear_emergency_exit == pytest.approx(0.05)
    assert cfg.hongli_gear_extra_fee == pytest.approx(0.0015)
    assert cfg.qdii_premium_enabled is True
    assert cfg.qdii_premium_lag_days == 2
    assert cfg.nav_path == "data/hybrid_weekly_div10v22.csv"
    assert cfg.daily_nav_path == "data/hybrid_daily_div10v22.csv"


def test_apply_hongli_gear_deadband_emergency_exit_and_conservation():
    cfg = StrategyConfig(
        hongli_gear_enabled=True,
        hongli_gear_levels=(0.32, 0.16, 0.0),
        hongli_gear_deadband=0.11,
        hongli_gear_emergency_exit=0.05,
    )
    # 0=纳指, 1=红利, 2=500, 3=黄金, 4=国债, 5=货基
    # 1. Within deadband (|0.25 - 0.32| = 0.07 < 0.11): stays at 0.32, funded from cash then bond
    a0 = np.array([0.20, 0.25, 0.0, 0.15, 0.30, 0.10], dtype=float)
    a1, g1 = apply_hongli_gear(a0, 0.32, hl_idx=1, bond_idx=4, cash_idx=5, config=cfg)
    assert g1 == pytest.approx(0.32)
    assert a1[1] == pytest.approx(0.32)
    assert a1[5] == pytest.approx(0.03)  # took 0.07 from cash
    assert a1[4] == pytest.approx(0.30)  # bond untouched
    assert a1.sum() == pytest.approx(1.0)

    # 2. Exceeds deadband downward (|0.18 - 0.32| = 0.14 >= 0.11, 0.18 in [0.08, 0.24)): drops to 0.16
    # Surplus 0.02 is routed proportionally to existing cash/(cash+bond) = 0.10 / 0.50 = 0.20
    a2_in = np.array([0.20, 0.18, 0.0, 0.12, 0.40, 0.10], dtype=float)
    a2, g2 = apply_hongli_gear(a2_in, 0.32, hl_idx=1, bond_idx=4, cash_idx=5, config=cfg)
    assert g2 == pytest.approx(0.16)
    assert a2[1] == pytest.approx(0.16)
    assert a2[5] == pytest.approx(0.10 + 0.02 * 0.20)
    assert a2[4] == pytest.approx(0.40 + 0.02 * 0.80)
    assert a2.sum() == pytest.approx(1.0)

    # 3. Emergency exit bypasses deadband (raw=0.04 <= 0.05 even from 0.16); normal bond market (cash=0) -> 100% bond
    a3_in = np.array([0.10, 0.04, 0.0, 0.10, 0.76, 0.00], dtype=float)
    a3, g3 = apply_hongli_gear(a3_in, 0.16, hl_idx=1, bond_idx=4, cash_idx=5, config=cfg)
    assert g3 == pytest.approx(0.0)
    assert a3[1] == pytest.approx(0.0)
    assert a3[4] == pytest.approx(0.80)
    assert a3[5] == pytest.approx(0.00)
    assert a3.sum() == pytest.approx(1.0)

    # 4. Dict helper matches ndarray helper bit-for-bit
    names = ["纳指ETF", "红利低波ETF", "中证500ETF", "黄金ETF", "国债ETF", "货基ETF"]
    d_in = dict(zip(names, a0))
    d_out, gd = apply_hongli_gear_dict(d_in, 0.32, "红利低波ETF", "国债ETF", "货基ETF", cfg)
    assert gd == pytest.approx(g1)
    for k, v in zip(names, a1):
        assert d_out[k] == pytest.approx(v, abs=1e-12)


def test_v48_backtest_metrics_gears_and_daily_mdd():
    cfg = load_config(PROJECT / "config/strategy_v4_8.yaml")
    res = run_backtest(cfg)
    m = res.metrics
    assert m["annual_return"] > 0.12
    assert m["sharpe_ratio"] > 1.50
    assert m["max_drawdown"] < 0.07
    assert "daily_max_drawdown" in m and m["daily_max_drawdown"] < 0.08
    ns = res.nav_series
    assert "weight_货基ETF" in ns.columns
    # Verify total weights conserve to 1.0 every week
    wcols = [c for c in ns.columns if c.startswith("weight_")]
    wsum = ns[wcols].sum(axis=1)
    assert (wsum - 1.0).abs().max() < 1e-9
    # Verify quantized Hongli sleeve never exceeds 32%
    assert ns["weight_红利低波ETF"].max() <= 0.32 + 1e-9


def test_v48_gate2_zero_lookahead_mutation(tmp_path):
    cfg = load_config(PROJECT / "config/strategy_v4_8.yaml")
    res_orig = run_backtest(cfg)
    cutoff = pd.Timestamp("2023-12-31")

    raw = pd.read_csv(PROJECT / cfg.nav_path, parse_dates=["日期"]).set_index("日期")
    mut = raw.copy()
    mut.loc[mut.index > cutoff] *= 1.77
    mut_path = tmp_path / "mut_v48_weekly.csv"
    mut.reset_index().to_csv(mut_path, index=False)

    # Note: disable QDII premium path skip mismatch by keeping same behavior via copy under data? No:
    # run_backtest skips qdii when "/tmp/" is in path, so compare both with qdii_premium_enabled=False
    # AND test qdii causality separately.
    cfg_no_qdii = copy.deepcopy(cfg)
    cfg_no_qdii.qdii_premium_enabled = False
    r0 = run_backtest(cfg_no_qdii)
    r1 = run_backtest(cfg_no_qdii, data_path=mut_path)

    mask = r0.nav_series.index <= cutoff
    max_diff = float(np.max(np.abs(r0.nav_series.loc[mask, "nav"].values - r1.nav_series.loc[mask, "nav"].values)))
    assert max_diff < 1e-12, f"Gate 2 lookahead leak detected: max|ΔNAV|={max_diff}"


def test_v48_rebalance_live_parity():
    import rebalance_live as rl

    cfg = load_config(PROJECT / "config/strategy_v4_8.yaml")
    res = run_backtest(cfg)
    rl._apply_cfg(cfg)
    df = rl.load(PROJECT / cfg.nav_path)
    # Engine last decision week is len(df) - 2
    idx = len(df) - 2
    sl = rl.replay_stop_loss_state(df, idx)
    lookback = max(rl.TREND_CONFIRM + 2, 3)
    rf = max(rl._START_IDX, idx - lookback)
    _sel = _pend = None
    _pc = 0
    gh = []
    for ri in range(rf, idx):
        r = rl.compute(df, ri, prev_sel=_sel, prev_pending=_pend,
                       prev_pending_count=_pc, gap_history=gh)
        _sel, _pend, _pc, gh = r.selected, r.pending, r.pending_count, r.gap_history
    live_res = rl.compute(df, idx, prev_sel=_sel, prev_pending=_pend,
                          prev_pending_count=_pc, gap_history=gh,
                          prev_hl_gear=sl.get("hl_gear"))
    live_alloc = live_res.alloc
    assert abs(sum(live_alloc.values()) - 1.0) < 1e-9
    assert "货基ETF" in live_alloc
    # Compare with backtest final week (within rebalance threshold tolerance)
    bt_last = res.nav_series.iloc[-1]
    assert abs(live_alloc["红利低波ETF"] - float(bt_last["weight_红利低波ETF"])) <= cfg.rebalance_threshold + 1e-6


def test_v47_backwards_compatibility():
    cfg7 = load_config(PROJECT / "config/strategy_v4_7.yaml")
    assert cfg7.hongli_gear_enabled is False
    assert cfg7.cash_etf_enabled is False
    res7 = run_backtest(cfg7)
    assert res7.metrics["sharpe_ratio"] > 1.50
    assert res7.metrics["max_drawdown"] < 0.08
    assert "weight_货基ETF" not in res7.nav_series.columns


def test_v48_v22_metrics_and_true_daily_mdd():
    cfg = load_config(PROJECT / "config/strategy_v4_8.yaml")
    res = run_backtest(cfg)
    assert res.metrics["sharpe_ratio"] >= 1.60
    assert res.metrics["daily_max_drawdown"] <= 0.065


def test_v48_weekly_refresh_anti_flatline(tmp_path, monkeypatch, capsys):
    import weekly_refresh as wr
    # Build a synthetic stale/flatlined HYBRID_WEEKLY_FILE while live JSON holds >0 stocks
    nav = pd.read_csv(PROJECT / "data/hybrid_weekly_div10v22.csv")
    flat = nav.copy()
    flat.loc[flat.index[-5:], "红利低波ETF"] = float(flat.loc[flat.index[-5], "红利低波ETF"])
    fp = tmp_path / "flat_hybrid.csv"
    flat.to_csv(fp, index=False)
    monkeypatch.setattr(wr, "HYBRID_WEEKLY_FILE", fp)
    with pytest.raises(wr.StepError) as exc:
        wr.step3_validate(pd.Timestamp(nav["日期"].iloc[-2]), {})
    assert exc.value.exit_code == wr.EXIT_VALIDATE
    assert "零波动" in capsys.readouterr().out
