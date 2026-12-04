#!/usr/bin/env python3
"""
实盘执行真实性 & 因子口径审计脚本。

一次性评估任意策略配置在以下维度上的表现差异：
  1. 基线回测（周五收盘 T+0、无仓位漂移、0.5bp）
  2. 自然权重漂移 + 多档单边滑点/手续费敏感性（0.5 / 5 / 10 / 20 bp）
  3. 实盘执行延迟（2019-02 起全 5 ETF 日线齐全区间）：
     周五收盘 T+0 vs 下周一开盘成交 vs 下周一收盘成交
  4. PVD 门控消融（当前全池原始动量 #1-#2 vs 禁用 PVD）
  5. Tapered Vol 1 周滞后核查

用法:
    .venv/bin/python scripts/realistic_execution_eval.py
    .venv/bin/python scripts/realistic_execution_eval.py --config config/strategy_v4_7.yaml
"""

from __future__ import annotations

import argparse
import copy
import sys
from pathlib import Path

import numpy as np
import pandas as pd

PROJECT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT))

import src.factors as factors_mod
from src.backtest import compute_metrics, run_backtest
from src.data_loader import ETFS, _ETF_CACHE_CODE_MAP, load_nav_data, resample_weekly
from src.strategy import load_config


def _fmt(name: str, m: dict, extra: str = "") -> str:
    return (
        f"{name:<44s} | Ann={m['annual_return']*100:6.2f}% "
        f"| MaxDD={m['max_drawdown']*100:5.2f}% "
        f"| Sharpe={m['sharpe_ratio']:5.3f} "
        f"| Calmar={m['calmar_ratio']:5.2f} "
        f"| Rebal={m['rebalance_count']:3d}{extra}"
    )


def eval_monday_execution(cfg, base_ns: pd.DataFrame, weekly_nav: pd.DataFrame) -> None:
    cache_dir = PROJECT / "data/experiments/tushare_cache"
    daily_map = {}
    for e, code in _ETF_CACHE_CODE_MAP.items():
        p = cache_dir / f"fund_daily_{code}.csv"
        if not p.exists():
            print(f"  [SKIP] 缺少日线缓存 {p}")
            return
        d = pd.read_csv(p)
        d["trade_date"] = pd.to_datetime(d["trade_date"], format="%Y%m%d")
        daily_map[e] = d.sort_values("trade_date").set_index("trade_date")

    w_rets_df = weekly_nav.pct_change()
    sub_dates = base_ns.loc["2019-02-01":].index
    all_w_idx = list(weekly_nav.index)
    pos_map = {dt: idx for idx, dt in enumerate(all_w_idx)}

    for mode in ["fri_close (backtest)", "mon_open (live AM)", "mon_close (live PM)"]:
        nav_m = 1.0
        peak_m = 1.0
        recs = []
        for dt in sub_dates:
            idx = pos_map[dt]
            sig_dt = all_w_idx[idx - 1]
            row = base_ns.loc[dt]
            w = np.array([row[f"weight_{e}"] for e in ETFS], dtype=float)
            if mode.startswith("fri_close"):
                r_vec = np.nan_to_num(w_rets_df.loc[dt, ETFS].values, nan=0.0)
            else:
                col = "open" if "mon_open" in mode else "close"
                r_vec = np.zeros(len(ETFS))
                for j, e in enumerate(ETFS):
                    d = daily_map[e]
                    after_sig = d.loc[d.index > sig_dt]
                    after_next = d.loc[d.index > dt]
                    if len(after_sig) == 0 or len(after_next) == 0:
                        r_vec[j] = w_rets_df.loc[dt, e]
                    else:
                        p_exec0 = after_sig.iloc[0][col]
                        p_exec1 = after_next.iloc[0][col]
                        c0 = d.loc[:sig_dt].iloc[-1]["close"]
                        c1 = d.loc[:dt].iloc[-1]["close"]
                        adj_ratio = (1.0 + w_rets_df.loc[dt, e]) / (c1 / c0)
                        r_vec[j] = (p_exec1 / p_exec0) * adj_ratio - 1.0
            wret = float(np.dot(w, r_vec))
            cost = row["turnover"] * cfg.fee_rate
            nav_m *= 1.0 + wret - cost
            peak_m = max(peak_m, nav_m)
            recs.append(
                {
                    "date": dt,
                    "nav": nav_m,
                    "peak": peak_m,
                    "drawdown": (peak_m - nav_m) / peak_m,
                    "weekly_return": wret - cost,
                    "def_ratio": row["def_ratio"],
                    "turnover": row["turnover"],
                }
            )
        rdf = pd.DataFrame(recs).set_index("date")
        m = compute_metrics(rdf, cfg.risk_free_rate, def_baseline=cfg.def_alloc)
        print(_fmt(f"2019-2026 {mode}", m))


def main() -> None:
    parser = argparse.ArgumentParser(description="实盘执行真实性 & 因子口径审计")
    parser.add_argument("--config", default="config/strategy_v4_7.yaml")
    args = parser.parse_args()

    cfg = load_config(PROJECT / args.config)
    res_base = run_backtest(cfg, track_weight_drift=False)
    nav_df = load_nav_data(PROJECT / cfg.nav_path)
    weekly_nav = resample_weekly(nav_df, cfg.anchor)

    print(f"=== Config: {args.config} ({cfg.name}) ===")
    print("\n[1] 基准回测 vs 自然仓位漂移 + 交易成本敏感性")
    print(_fmt("Baseline (0.5bp, no drift)", res_base.metrics))
    for bp in [0.5, 5, 10, 20]:
        c = copy.deepcopy(cfg)
        c.fee_rate = bp * 1e-4
        r = run_backtest(c, track_weight_drift=True)
        ann_to = r.nav_series["turnover"].sum() / (len(r.nav_series) / 52.0)
        print(_fmt(f"Drift + {bp:g}bp one-way", r.metrics, f" | AnnTO={ann_to:.2f}x"))

    print("\n[2] 实盘执行延迟（周五信号 → 周一开盘 / 收盘成交，2019-02 起）")
    eval_monday_execution(cfg, res_base.nav_series, weekly_nav)

    print("\n[3] 因子与门控核查")
    c_nopvd = copy.deepcopy(cfg)
    c_nopvd.pvd_enabled = False
    print(_fmt("PVD disabled", run_backtest(c_nopvd).metrics))

    orig_taper = factors_mod.calculate_volatility_tapered

    def _taper_no_lag(wnav, window=14, taper=5):
        w_rets = np.diff(wnav.values, axis=0) / wnav.values[:-1]
        n, k = wnav.shape
        weights = np.ones(window)
        for t in range(taper):
            weights[t] = (t + 1.0) / (taper + 1.0)
        w_norm = weights / weights.sum()
        vol = np.full((n, k), np.nan)
        for i in range(window, n):
            rets_w = w_rets[i - window : i]
            wmean = np.average(rets_w, weights=w_norm, axis=0)
            wvar = np.average((rets_w - wmean) ** 2, weights=w_norm, axis=0)
            vol[i] = np.sqrt(wvar) * np.sqrt(52)
        return pd.DataFrame(vol, index=wnav.index, columns=wnav.columns)

    factors_mod.calculate_volatility_tapered = _taper_no_lag
    try:
        r_fix = run_backtest(cfg)
        print(_fmt("Tapered vol 1-week lag removed", r_fix.metrics))
    finally:
        factors_mod.calculate_volatility_tapered = orig_taper


if __name__ == "__main__":
    main()
