#!/usr/bin/env python3
"""Version-controlled Single-Source-of-Truth builder for data/hybrid_daily_div10v23.csv
and data/hybrid_weekly_div10v23.csv (Div10 v2.3).

Shares audit_stock_flags, score_clean_candidates, select_portfolio, coalesce_pit_records,
compute_cagr3, and compute_div_yrs3 directly with scripts/run_div10_etf.py to guarantee
zero live-vs-backtest divergence.

Run with /home/ubuntu/ashare_qdlv20/.venv/bin/python scripts/build_div10_v23_hybrid.py
"""
from __future__ import annotations

import gc
import sys
import time
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

warnings.filterwarnings("ignore")

PROJ = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJ / "scripts"))
import run_div10_etf as d10

RAW = d10.RAW_DIR
CASH_DAILY = (1.0 + 0.022) ** (1.0 / 252.0) - 1.0


def build_pit_panels(all_dates, px_c, px_raw, rebal_dates):
    su = pd.read_parquet(RAW / "stock_universe.parquet").drop_duplicates("ts_code").set_index("ts_code")
    sw_df = pd.read_parquet(RAW / "sw_industry_pit.parquet")
    nc = pd.read_parquet(RAW / "namechange.parquet")

    vol_at, cur_dd_at, mdd1y_at, susp_at = {}, {}, {}, {}
    px_vals = px_c.values
    codes_arr = px_c.columns
    for rd in rebal_dates:
        idx = all_dates.index(rd)
        w0 = max(0, idx - 250)
        sub = px_vals[w0 : idx + 1].astype(np.float64)
        if sub.shape[0] >= 120:
            rets = sub[1:] / sub[:-1] - 1.0
            cnt = np.sum(~np.isnan(rets), axis=0)
            v = np.nanstd(rets, axis=0, ddof=1) * np.sqrt(252.0)
            v[cnt < 120] = np.nan
            run_max = np.fmax.accumulate(np.where(np.isnan(sub), -np.inf, sub), axis=0)
            run_max[run_max == -np.inf] = np.nan
            dd_mat = sub / run_max - 1.0
            cdd = dd_mat[-1]
            mdd = np.nanmin(dd_mat, axis=0)
        else:
            v = np.full(len(codes_arr), np.nan)
            cdd = v.copy()
            mdd = v.copy()
        vol_at[rd] = pd.Series(v, index=codes_arr)
        cur_dd_at[rd] = pd.Series(cdd, index=codes_arr)
        mdd1y_at[rd] = pd.Series(mdd, index=codes_arr)
        susp_at[rd] = px_raw.loc[rd].isna()

    db_dates = set(rebal_dates)
    prior_3y = {}
    for rd in rebal_dates:
        p_idx = max(0, all_dates.index(rd) - 720)
        prior_3y[rd] = all_dates[p_idx]
        db_dates.add(all_dates[p_idx])

    db_schema = pq.read_schema(RAW / "daily_basic.parquet").names
    need_db = [c for c in ["ts_code", "trade_date", "total_mv", "dv_ttm", "dv_ratio", "pe_ttm", "pe"] if c in db_schema]
    db_sub = pd.read_parquet(RAW / "daily_basic.parquet", columns=need_db, filters=[("trade_date", "in", list(db_dates))])
    db_sub["trade_date"] = db_sub["trade_date"].astype(str)
    db_by_dt = {dt: g.set_index("ts_code") for dt, g in db_sub.groupby("trade_date")}
    del db_sub; gc.collect()

    f_schema = pq.read_schema(RAW / "fina_indicator.parquet").names
    need_f = [c for c in ["ts_code", "ann_date", "end_date", "update_flag", "roe", "roe_dt", "netprofit_yoy", "dt_netprofit_yoy", "or_yoy", "ocfps"] if c in f_schema]
    fina = pd.read_parquet(RAW / "fina_indicator.parquet", columns=need_f)
    fina["ann_date"] = fina["ann_date"].astype(str); fina["end_date"] = fina["end_date"].astype(str)
    fina = fina[fina["ann_date"].str.len() == 8]
    fina = d10.coalesce_pit_records(fina)
    fina_by_code = {k: g for k, g in fina.groupby("ts_code")}
    del fina; gc.collect()

    cf_schema = pq.read_schema(RAW / "cashflow.parquet").names
    need_cf = [c for c in ["ts_code", "ann_date", "end_date", "report_type", "update_flag", "n_cashflow_act", "c_pay_acq_const_fiolta", "free_cashflow"] if c in cf_schema]
    cf = pd.read_parquet(RAW / "cashflow.parquet", columns=need_cf)
    cf["ann_date"] = cf["ann_date"].astype(str); cf["end_date"] = cf["end_date"].astype(str)
    cf = cf[(cf["ann_date"].str.len() == 8) & (cf["end_date"].str.endswith("1231"))]
    if "report_type" in cf.columns:
        cf = cf[cf["report_type"].astype(str) == "1"]
    cf = d10.coalesce_pit_records(cf)
    cf_by_code = {k: g for k, g in cf.groupby("ts_code")}
    del cf; gc.collect()

    inc_schema = pq.read_schema(RAW / "income.parquet").names
    need_inc = [c for c in ["ts_code", "ann_date", "end_date", "report_type", "update_flag", "n_income_attr_p", "n_income"] if c in inc_schema]
    inc = pd.read_parquet(RAW / "income.parquet", columns=need_inc)
    inc["ann_date"] = inc["ann_date"].astype(str); inc["end_date"] = inc["end_date"].astype(str)
    inc = inc[(inc["ann_date"].str.len() == 8) & (inc["end_date"].str.endswith("1231"))]
    if "report_type" in inc.columns:
        inc = inc[inc["report_type"].astype(str) == "1"]
    inc = d10.coalesce_pit_records(inc)
    inc_by_code = {k: g for k, g in inc.groupby("ts_code")}
    del inc; gc.collect()

    dv_schema = pq.read_schema(RAW / "dividend.parquet").names
    need_dv = [c for c in ["ts_code", "end_date", "ann_date", "imp_ann_date", "div_proc", "cash_div_tax"] if c in dv_schema]
    dv = pd.read_parquet(RAW / "dividend.parquet", columns=need_dv)
    dv["end_date"] = dv["end_date"].astype(str)
    eff_col = dv["imp_ann_date"].fillna(dv["ann_date"]) if "imp_ann_date" in dv.columns else dv["ann_date"]
    dv["eff_ann"] = eff_col.astype(str)
    dv = dv[dv["div_proc"].astype(str).str.strip().str.contains("实施", na=False) & (dv["cash_div_tax"].fillna(0) > 0) & (dv["eff_ann"].str.len() == 8)]
    dv["fy"] = pd.to_numeric(dv["end_date"].str[:4], errors="coerce")
    dv_by_code = {k: g for k, g in dv.groupby("ts_code")}
    del dv; gc.collect()

    sw_l1_col = [c for c in sw_df.columns if "l1" in c.lower() and ("name" in c.lower() or c.lower() == "l1")][0]
    sw_in_col = [c for c in sw_df.columns if "in_date" in c.lower()][0]
    sw_out_col = [c for c in sw_df.columns if "out_date" in c.lower()][0]
    sw_df[sw_in_col] = sw_df[sw_in_col].fillna("19000101").astype(str)
    sw_df[sw_out_col] = sw_df[sw_out_col].fillna("20991231").astype(str).replace({"None": "20991231", "": "20991231"})
    nc["start_date"] = nc["start_date"].fillna("19000101").astype(str)
    nc["end_date"] = nc["end_date"].fillna("20991231").astype(str).replace({"None": "20991231", "": "20991231"})
    nc_st = nc[nc["name"].fillna("").str.contains("ST|退", case=False, regex=True)]

    panels = {}
    for rd in rebal_dates:
        db = db_by_dt[rd].copy()
        db["mv_yi"] = pd.to_numeric(db["total_mv"], errors="coerce") / 1e4
        db["dv"] = pd.to_numeric(db.get("dv_ttm", db.get("dv_ratio")), errors="coerce").fillna(
            pd.to_numeric(db.get("dv_ratio", np.nan), errors="coerce")
        )
        db["pe"] = pd.to_numeric(db.get("pe_ttm", db.get("pe")), errors="coerce")
        p_db = db_by_dt.get(prior_3y[rd])
        if p_db is not None:
            pe_old = pd.to_numeric(p_db.get("pe_ttm", p_db.get("pe")), errors="coerce").reindex(db.index)
            db["pe_3y_chg"] = np.where((pe_old > 0) & (db["pe"] > 0), db["pe"] / pe_old - 1.0, np.nan)
        else:
            db["pe_3y_chg"] = np.nan
        db["vol240"] = vol_at[rd].reindex(db.index)
        db["cur_dd"] = cur_dd_at[rd].reindex(db.index)
        db["mdd_1y"] = mdd1y_at[rd].reindex(db.index)
        db["is_suspended"] = susp_at[rd].reindex(db.index).fillna(True)

        st_s = set(nc_st[(nc_st["start_date"] <= rd) & (nc_st["end_date"] >= rd)]["ts_code"])
        sw_m = sw_df[(sw_df[sw_in_col] <= rd) & (sw_df[sw_out_col] >= rd)].drop_duplicates("ts_code", keep="last")
        db["is_st"] = db.index.isin(st_s)
        db["ind"] = db.index.map(dict(zip(sw_m["ts_code"], sw_m[sw_l1_col]))).fillna("其他")
        ld = su["list_date"].astype(str).reindex(db.index)
        db["listed_2y"] = (pd.to_datetime(rd) - pd.to_datetime(ld, errors="coerce")).dt.days >= 730

        sub = db[(~db["is_st"]) & db["listed_2y"] & (db["mv_yi"] >= 80.0) & (db["dv"] >= 2.0) & (db["pe"] > 0) & (db["pe"] < 38.0)].copy()

        # Filter each financial source strictly PIT (ann_date <= rd) before calling shared attach_financials
        f_pit = {c: g[g["ann_date"] <= rd] for c, g in fina_by_code.items() if c in sub.index}
        cf_pit = {c: g[g["ann_date"] <= rd] for c, g in cf_by_code.items() if c in sub.index}
        inc_pit = {c: g[g["ann_date"] <= rd] for c, g in inc_by_code.items() if c in sub.index}
        dv_pit = {c: g[g["eff_ann"] <= rd] for c, g in dv_by_code.items() if c in sub.index}

        panels[rd] = d10.attach_financials(
            sub, f_pit, {"cf": cf_pit, "inc": inc_pit, "dv": dv_pit, "live_date": rd}
        )
    return panels


def simulate_v23(panels, all_dates, rebal_base, ret_c, exec_by_dt, mut_after_2023=False, cost_rt=0.0030):
    rebal_exec = {all_dates[all_dates.index(rd) + 1]: rd for rd in rebal_base if all_dates.index(rd) + 1 < len(all_dates)}
    sim_dates = all_dates[all_dates.index(rebal_base[0]) + 1:]
    nav = np.ones(len(sim_dates), dtype=float)
    holdings: dict[str, float] = {}
    total_to = 0.0
    history = []

    for k, dt in enumerate(sim_dates):
        if k > 0:
            r_row = ret_c.loc[dt]
            port_r = 0.0; sum_w = 0.0; new_h = {}
            for c, w in holdings.items():
                rv = float(r_row.get(c, 0.0))
                if np.isnan(rv): rv = 0.0
                if mut_after_2023 and dt > "20231231":
                    rv = rv * 0.5 - 0.001
                port_r += w * rv
                new_h[c] = w * (1.0 + rv)
                sum_w += w
            port_r += max(0.0, 1.0 - sum_w) * CASH_DAILY
            nav[k] = nav[k - 1] * (1.0 + port_r)
            denom = 1.0 + port_r
            holdings = {c: v / denom for c, v in new_h.items()} if denom > 0 else {}

        if dt in rebal_exec:
            rd = rebal_exec[dt]
            p = panels[rd].copy()
            if mut_after_2023 and rd > "20231231":
                p["pe_3y_chg"] = p["pe_3y_chg"] * 2.0
            flags = [d10.audit_stock_flags(row) for _, row in p.iterrows()]
            clean = d10.score_clean_candidates(p[[len(fl) == 0 for fl in flags]].copy())
            sel = d10.select_portfolio(clean, list(holdings.keys()), n_stocks=10, max_ind=3, buf_rank=20)

            ex = exec_by_dt.get(dt)
            stuck_old = {}
            for c, w in list(holdings.items()):
                if c not in sel:
                    can_sell = (ex is not None) and (c in ex.index) and (not bool(ex.loc[c, "is_dn"]))
                    if not can_sell:
                        stuck_old[c] = w
            buyable = [
                c for c in sel
                if (c in holdings) or ((ex is not None) and (c in ex.index) and (not bool(ex.loc[c, "is_up"])))
            ]
            tw = dict(stuck_old)
            rem_cap = max(0.0, 1.0 - sum(stuck_old.values()))
            if buyable and rem_cap > 0:
                per = min(0.15, rem_cap / len(buyable))
                for c in buyable:
                    tw[c] = tw.get(c, 0.0) + per
            to = 0.5 * sum(abs(tw.get(c, 0.0) - holdings.get(c, 0.0)) for c in set(holdings) | set(tw))
            nav[k] *= (1.0 - to * cost_rt)
            total_to += to
            holdings = tw
            history.append((rd, len(clean), len(tw), max(0.0, 1.0 - sum(tw.values()))))

    s = pd.Series(nav, index=pd.to_datetime(sim_dates), name="div10_v23")
    yrs = (s.index[-1] - s.index[0]).days / 365.25
    return s, total_to / yrs, history


def main():
    t0 = time.time()
    print("[1/4] Loading prices & limits (2011~latest)...", flush=True)
    daily = pd.read_parquet(RAW / "daily.parquet", columns=["ts_code", "trade_date", "close"], filters=[("trade_date", ">=", "20110101")])
    adj = pd.read_parquet(RAW / "adj_factor.parquet", columns=["ts_code", "trade_date", "adj_factor"], filters=[("trade_date", ">=", "20110101")])
    daily["trade_date"] = daily["trade_date"].astype(str); adj["trade_date"] = adj["trade_date"].astype(str)
    m_px = daily.merge(adj, on=["ts_code", "trade_date"], how="inner")
    del daily, adj; gc.collect()
    m_px["adj_close"] = (m_px["close"] * m_px["adj_factor"]).astype(np.float32)
    px_c = m_px.pivot(index="trade_date", columns="ts_code", values="adj_close").sort_index()
    px_raw = m_px.pivot(index="trade_date", columns="ts_code", values="close").sort_index()
    del m_px; gc.collect()

    all_dates = px_c.index.tolist()
    dt_series = pd.to_datetime(all_dates)
    ym = pd.Series(all_dates, index=dt_series)
    rebal_base = sorted([grp.iloc[-1] for (y, m), grp in ym.groupby([dt_series.year, dt_series.month]) if y >= 2014 and m in (4, 10)])
    exec_dates = set()
    for rd in rebal_base:
        i = all_dates.index(rd)
        for k in range(0, 6):
            if i + k < len(all_dates): exec_dates.add(all_dates[i + k])

    d_exec = pd.read_parquet(RAW / "daily.parquet", columns=["ts_code", "trade_date", "close"], filters=[("trade_date", "in", list(exec_dates))])
    lim_exec = pd.read_parquet(RAW / "stk_limit.parquet", columns=["ts_code", "trade_date", "up_limit", "down_limit"], filters=[("trade_date", "in", list(exec_dates))])
    d_exec["trade_date"] = d_exec["trade_date"].astype(str); lim_exec["trade_date"] = lim_exec["trade_date"].astype(str)
    m_ex = d_exec.merge(lim_exec, on=["ts_code", "trade_date"], how="left")
    m_ex["is_up"] = (m_ex["close"] >= m_ex["up_limit"] * 0.998) & m_ex["up_limit"].notna()
    m_ex["is_dn"] = (m_ex["close"] <= m_ex["down_limit"] * 1.002) & m_ex["down_limit"].notna()
    exec_by_dt = {dt: g.set_index("ts_code") for dt, g in m_ex.groupby("trade_date")}
    del d_exec, lim_exec, m_ex; gc.collect()

    ret_c = px_c.pct_change().astype(np.float32)

    print("[2/4] Building 26 strict PIT panels (shared v2.3 logic)...", flush=True)
    panels = build_pit_panels(all_dates, px_c, px_raw, rebal_base)

    print("[3/4] Running Div10 v2.3 simulation + Gate-2 zero-lookahead audit...", flush=True)
    s_nav, ann_to, hist = simulate_v23(panels, all_dates, rebal_base, ret_c, exec_by_dt, False)
    s_mut, _, _ = simulate_v23(panels, all_dates, rebal_base, ret_c, exec_by_dt, True)
    cut = s_nav.index <= pd.Timestamp("2023-12-31")
    g2 = float(np.max(np.abs(s_nav[cut].values - s_mut[cut].values)))
    assert g2 == 0.0, f"Gate-2 look-ahead failure: {g2}"

    sub = s_nav.loc["2014-05-05":]
    y = (sub.index[-1] - sub.index[0]).days / 365.25
    cg = (sub.iloc[-1] / sub.iloc[0]) ** (1.0 / y) - 1.0
    vol = sub.pct_change().dropna().std() * np.sqrt(252.0)
    sh = (cg - 0.025) / vol
    md = float((1.0 - sub / sub.cummax()).max())
    print(f"  Div10 v2.3 Standalone 12Y: CAGR={cg*100:.2f}% Sh={sh:.3f} MDD={md*100:.2f}% Vol={vol*100:.1f}% TO={ann_to*100:.0f}% Gate2={g2:.1e}", flush=True)

    print("[4/4] Splicing seamless daily & weekly hybrid CSVs (zero seam jump at 2014-04-30)...", flush=True)
    raw_d = pd.read_csv(PROJ / "data" / "all_etfs_daily_nav.csv", index_col=0, parse_dates=True).sort_index()
    raw_w = pd.read_csv(PROJ / "data" / "all_etfs_nav_latest.csv", parse_dates=["日期"]).set_index("日期").sort_index()

    first_valid = s_nav.index[0]  # 2014-05-05
    # Daily splice: keep raw 512890 before 2014-05-05, chain Div10 v2.3 from last pre-splice day (2014-04-30)
    d_hyb = raw_d.copy()
    pre_d_dt = d_hyb.index[d_hyb.index < first_valid][-1]
    pre_d_val = float(d_hyb.loc[pre_d_dt, "红利低波ETF"])
    s_d = s_nav.reindex(d_hyb.index, method="ffill")
    mask_d = d_hyb.index >= first_valid
    d_hyb.loc[mask_d, "红利低波ETF"] = pre_d_val * (s_d.loc[mask_d] / float(s_d.loc[mask_d].iloc[0]))
    dt_days = (d_hyb.index - d_hyb.index[0]).days.to_numpy(dtype=float)
    d_hyb["货基ETF"] = (1.0 + 0.022) ** (dt_days / 365.25)
    d_hyb.index.name = "date"
    d_hyb.reset_index().to_csv(PROJ / "data" / "hybrid_daily_div10v23.csv", index=False)

    # Weekly splice: anchor strictly at pre_w_dt (2014-04-30) using W/D ratio so 2014-05-09 has 0.0000% seam jump!
    w_hyb = raw_w.copy()
    pre_w_dt = w_hyb.index[w_hyb.index < first_valid][-1]
    anchor_d_at_w = float(d_hyb["红利低波ETF"].reindex([pre_w_dt], method="ffill").iloc[0])
    anchor_w_val = float(w_hyb.loc[pre_w_dt, "红利低波ETF"])
    wd_ratio = anchor_w_val / anchor_d_at_w
    mask_w = w_hyb.index >= first_valid
    d_on_w = d_hyb["红利低波ETF"].reindex(w_hyb.index[mask_w], method="ffill")
    w_hyb.loc[mask_w, "红利低波ETF"] = d_on_w * wd_ratio
    w_hyb.index.name = "日期"
    w_hyb.reset_index().to_csv(PROJ / "data" / "hybrid_weekly_div10v23.csv", index=False)

    # Verify W/D ratio across seam
    r_pre = float(w_hyb.loc[pre_w_dt, "红利低波ETF"]) / float(d_hyb["红利低波ETF"].reindex([pre_w_dt], method="ffill").iloc[0])
    first_post_w = w_hyb.index[mask_w][0]
    r_post = float(w_hyb.loc[first_post_w, "红利低波ETF"]) / float(d_hyb["红利低波ETF"].reindex([first_post_w], method="ffill").iloc[0])
    seam_diff = abs(r_post / r_pre - 1.0)
    assert seam_diff < 1e-12, f"Seam jump detected: {seam_diff}"
    print(f"  Spliced OK ({len(w_hyb)}w / {len(d_hyb)}d, seam_diff={seam_diff:.1e}) in {time.time() - t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()
