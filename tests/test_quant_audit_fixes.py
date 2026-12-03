"""量化审计修复回归测试：
1. update_etf_data_tushare.fetch_adj_daily 复权因子接入（防分红/拆分虚假暴跌）
2. backtest.py 不再将 -np.inf 当作有效评分选入进攻层（消除实盘/回测 Δ=0.0064 漂移）
3. backtest.py track_weight_drift=True 自然仓位漂移模式
4. 2026-09-18 国债ETF 分红缺口修复校验
"""

from pathlib import Path
from unittest.mock import MagicMock

import numpy as np
import pandas as pd
import pytest

from src.backtest import run_backtest
from src.strategy import load_config

PROJECT = Path(__file__).resolve().parent.parent


def _load_fetch_adj_daily():
    """不触发 update_etf_data_tushare 顶层脚本执行，仅加载 fetch_adj_daily 函数。"""
    src = (PROJECT / "scripts/update_etf_data_tushare.py").read_text(encoding="utf-8")
    marker = "# ---------- 初始化 ----------"
    head = src.split(marker, 1)[0]
    ns = {"pd": pd}
    # 仅提取 def fetch_adj_daily(...) 定义块
    fn_start = head.index("def fetch_adj_daily(")
    exec(head[fn_start:], ns)
    return ns["fetch_adj_daily"]


class TestDividendAdjustment:
    def test_fetch_adj_daily_eliminates_ex_dividend_drop(self):
        fetch_adj_daily = _load_fetch_adj_daily()
        pro = MagicMock()
        # 模拟次日除息 2%：close 从 100 跌到 98，adj_factor 从 1.0000 升到 1.020408
        pro.fund_daily.return_value = pd.DataFrame({
            "trade_date": ["20260918", "20260911"],
            "close": [98.0, 100.0],
        })
        pro.fund_adj.return_value = pd.DataFrame({
            "trade_date": ["20260918", "20260911"],
            "adj_factor": [100.0 / 98.0, 1.0],
        })
        df = fetch_adj_daily(pro, "511010.SH", "20260911", "20260918")
        assert len(df) == 2
        assert np.isclose(df.iloc[0]["adj_close"], 100.0, atol=1e-6)
        assert np.isclose(df.iloc[1]["adj_close"], 100.0, atol=1e-6)

    def test_fetch_adj_daily_raises_when_adj_missing(self):
        fetch_adj_daily = _load_fetch_adj_daily()
        pro = MagicMock()
        pro.fund_daily.return_value = pd.DataFrame({
            "trade_date": ["20260918"],
            "close": [98.0],
        })
        pro.fund_adj.return_value = pd.DataFrame()
        with pytest.raises(RuntimeError, match="fund_adj"):
            fetch_adj_daily(pro, "511010.SH", "20260918", "20260918")

    def test_2026_09_18_treasury_dividend_repaired(self):
        nav = pd.read_csv(PROJECT / "data/all_etfs_nav_latest.csv", index_col=0, parse_dates=True)
        r = nav.loc["2026-09-18", "国债ETF"] / nav.loc["2026-09-11", "国债ETF"] - 1.0
        # 修复前为 -0.337%（未复权除息），修复后应约 +0.105%
        assert r > 0.0, f"国债ETF 2026-09-18 周收益应为正，实际 {r*100:.3f}%"


class TestBacktestEngineAuditFixes:
    def test_weight_drift_mode_runs_and_differs_in_rebalance_count(self):
        cfg = load_config(PROJECT / "config/strategy_v4_6.yaml")
        r_static = run_backtest(cfg, track_weight_drift=False)
        r_drift = run_backtest(cfg, track_weight_drift=True)
        assert np.isfinite(r_drift.metrics["sharpe_ratio"])
        assert r_drift.metrics["rebalance_count"] != r_static.metrics["rebalance_count"]
        assert abs(r_drift.metrics["sharpe_ratio"] - r_static.metrics["sharpe_ratio"]) < 0.05

    def test_first_taper_week_does_not_select_minus_inf_scores(self):
        cfg = load_config(PROJECT / "config/strategy_v4_6.yaml")
        res = run_backtest(cfg)
        first = res.nav_series.iloc[0]
        # i=14 时 tapered_vol 为 NaN，进攻评分均为 -inf，不应选入任何进攻 ETF
        off_w = first["weight_纳指ETF"] + first["weight_中证500ETF"] + first["weight_黄金ETF"]
        assert np.isclose(off_w, 0.0, atol=1e-9), f"首周不应选中 -inf 进攻资产，实际进攻权重={off_w}"


class TestDailyMaxDrawdown:
    def test_run_backtest_populates_daily_maxdd_gte_weekly(self):
        cfg = load_config(PROJECT / "config/strategy_v4_6.yaml")
        res = run_backtest(cfg)
        assert res.daily_nav_series is not None and len(res.daily_nav_series) > 3000
        assert "daily_max_drawdown" in res.metrics
        assert "weekly_max_drawdown" in res.metrics
        # 日粒度回撤捕捉周内急跌，必然 >= 周粒度回撤
        assert res.metrics["daily_max_drawdown"] >= res.metrics["weekly_max_drawdown"]
        assert res.metrics["daily_max_drawdown"] > 0.07  # 2026-03-23 ~8.17%

    def test_dashboard_drawdown_axis_aligned_with_nav_and_matches_daily_maxdd(self):
        import json
        d = json.loads((PROJECT / "dashboard/data.json").read_text(encoding="utf-8"))
        assert d["nav"]["dates"] == d["drawdown"]["dates"] == d["defense"]["dates"]
        assert max(d["drawdown"]["ratios"]) == pytest.approx(d["metrics"]["max_drawdown"], abs=0.01)
