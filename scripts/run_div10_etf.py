#!/usr/bin/env python3
"""
Personal-DivLowVol-10 v2.3 (严格筛选 · 无放宽回退 · 单股上限15% · 剩余预算配置短融/货基)
================================================================================
统一实盘与回测唯一真源 (Single Source of Truth)：
  1. 严格门槛（无放宽回退）：
     - 非 ST/退市、上市 ≥ 730 天、总市值 ≥ 100 亿、股息率 (dv_ttm.fillna(dv_ratio)) ≥ 2.8%、0 < PE < 35
     - 连续分红：近 3 个完整财年连续实施现金分红（div_yrs3 ≥ 3）
     - 真实增长：最新 PIT 财报 营收同比 > 0%、归母净利同比 > 0%、扣非净利同比 > 0%、近 3 年利润复合增速 > 0%，上期完整年报净利同比 ≥ -10%
     - 基本面质量：3 年平均 ROE ≥ 10%；非金融企业近 3 年经营现金流为负的年数 < 2 且近 3 年平均自由现金流（OCF − CapEx）> 0
     - 估值与周期过滤：剔除强周期申万一级行业、剔除 (3Y ΔPE > +70% 且 DV < 3.8%) 泡沫股
     - 低波动与低回撤（250 交易日窗口）：Vol250 ≤ 26%、近 1 年最大回撤 > -28%、距 1 年高点回撤 > -20%
  2. 综合打分（含 20% 抗 PE 膨胀因子）：
     0.38*(-vol) + 0.28*(dv) + 0.14*(roe3) + 0.20*(-pe_3y_chg)
  3. 组合构建与仓位上限规则（V2 · 单股≤15%）：
     - 至多选 10 只、单申万一级行业 ≤ 3 只、Top-20 持仓缓冲防无谓换手
     - 单股权重上限 = min(15%, 1 / k)（对应 32% 宏观档位下占总资金 ≤ 4.8%）：
       * k >= 7 只：红利组合满仓股票（如 8 只各 12.5%，10 只各 10%）
       * 1 <= k <= 6 只：股票仓位为 k × 15%，余下 (1 - k × 15%) 自动配置短融/货基 ETF
       * k == 0 只：红利组合全部配置短融/货基 ETF（不放宽标准凑数）
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import numpy as np
import pandas as pd

RAW_DIR = Path("/home/ubuntu/ashare_qdlv20/data/raw")
CYCLICAL_L1 = {
    "煤炭", "石油石化", "有色金属", "钢铁", "房地产",
    "基础化工", "建筑材料", "建筑装饰", "化工", "采掘", "综合",
}


def build_live_panel(raw_dir: Path = RAW_DIR, as_of: str | None = None):
    import pyarrow.parquet as pq
    su = pd.read_parquet(raw_dir / "stock_universe.parquet").drop_duplicates("ts_code").set_index("ts_code")
    sw_df = pd.read_parquet(raw_dir / "sw_industry_pit.parquet")
    nc = pd.read_parquet(raw_dir / "namechange.parquet")
    tc = pd.read_parquet(raw_dir / "trade_cal.parquet")
    open_days = sorted(tc.loc[tc["is_open"].astype(int) == 1, "cal_date"].astype(str).tolist())

    d_dates = pd.read_parquet(raw_dir / "daily.parquet", columns=["trade_date"])["trade_date"].astype(str)
    latest_data_date = d_dates.max()
    live_date = min(as_of, latest_data_date) if as_of else latest_data_date

    open_upto = [d for d in open_days if d <= live_date]
    win_start = open_upto[-251] if len(open_upto) >= 251 else open_upto[0]

    daily = pd.read_parquet(
        raw_dir / "daily.parquet",
        columns=["ts_code", "trade_date", "close"],
        filters=[("trade_date", ">=", win_start), ("trade_date", "<=", live_date)],
    )
    adj = pd.read_parquet(
        raw_dir / "adj_factor.parquet",
        columns=["ts_code", "trade_date", "adj_factor"],
        filters=[("trade_date", ">=", win_start), ("trade_date", "<=", live_date)],
    )
    daily["trade_date"] = daily["trade_date"].astype(str)
    adj["trade_date"] = adj["trade_date"].astype(str)
    m = daily.merge(adj, on=["ts_code", "trade_date"], how="inner")
    m["adj_close"] = m["close"].astype(np.float64) * m["adj_factor"].astype(np.float64)
    px_adj = m.pivot(index="trade_date", columns="ts_code", values="adj_close").sort_index().ffill()
    px_raw = m.pivot(index="trade_date", columns="ts_code", values="close").sort_index().ffill()

    sub = px_adj.values.astype(np.float64)
    codes_arr = px_adj.columns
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

    vol240_live = pd.Series(v, index=codes_arr)
    cur_dd_live = pd.Series(cdd, index=codes_arr)
    mdd1y_live = pd.Series(mdd, index=codes_arr)
    close_live = px_raw.iloc[-1]

    prior_3y_dt = open_upto[-721] if len(open_upto) > 720 else open_upto[0]

    db_schema = pq.read_schema(raw_dir / "daily_basic.parquet").names
    need_db = [c for c in ["ts_code", "trade_date", "total_mv", "circ_mv", "dv_ttm", "dv_ratio", "pe_ttm", "pe", "pb"] if c in db_schema]
    db_sub = pd.read_parquet(
        raw_dir / "daily_basic.parquet",
        columns=need_db,
        filters=[("trade_date", "in", [live_date, prior_3y_dt])],
    )
    db_sub["trade_date"] = db_sub["trade_date"].astype(str)
    d0 = db_sub[db_sub["trade_date"] == live_date].set_index("ts_code")
    d3 = db_sub[db_sub["trade_date"] == prior_3y_dt].set_index("ts_code")

    sw_l1_col = [c for c in sw_df.columns if "l1" in c.lower() and ("name" in c.lower() or c.lower() == "l1")][0]
    sw_in_col = [c for c in sw_df.columns if "in_date" in c.lower()][0]
    sw_out_col = [c for c in sw_df.columns if "out_date" in c.lower()][0]
    sw_df[sw_in_col] = sw_df[sw_in_col].fillna("19000101").astype(str)
    sw_df[sw_out_col] = sw_df[sw_out_col].fillna("20991231").astype(str).replace({"None": "20991231", "": "20991231"})
    sw_live = sw_df[(sw_df[sw_in_col] <= live_date) & (sw_df[sw_out_col] >= live_date)].drop_duplicates("ts_code", keep="last").set_index("ts_code")[sw_l1_col]

    nc_s = [c for c in nc.columns if "start" in c.lower()][0]
    nc_e = [c for c in nc.columns if "end" in c.lower()][0]
    nc_n = [c for c in nc.columns if "name" in c.lower()][0]
    nc[nc_s] = nc[nc_s].fillna("19000101").astype(str)
    nc[nc_e] = nc[nc_e].fillna("20991231").astype(str).replace({"None": "20991231", "": "20991231"})
    st_sub = nc[(nc[nc_s] <= live_date) & (nc[nc_e] >= live_date)]
    st_set = set(st_sub.loc[st_sub[nc_n].astype(str).str.contains("ST|退", case=False, na=False), "ts_code"].tolist())

    mv_col = "total_mv" if "total_mv" in d0.columns else "circ_mv"
    pe_col = "pe_ttm" if "pe_ttm" in d0.columns else "pe"

    df = pd.DataFrame(index=d0.index)
    df["mv_wan"] = pd.to_numeric(d0[mv_col], errors="coerce")
    df["mv_yi"] = df["mv_wan"] / 1e4
    dv_main = pd.to_numeric(d0["dv_ttm"], errors="coerce") if "dv_ttm" in d0.columns else pd.Series(np.nan, index=d0.index)
    dv_fb = pd.to_numeric(d0["dv_ratio"], errors="coerce") if "dv_ratio" in d0.columns else pd.Series(np.nan, index=d0.index)
    df["dv"] = dv_main.fillna(dv_fb)
    df["pe"] = pd.to_numeric(d0[pe_col], errors="coerce")
    df["pb"] = pd.to_numeric(d0["pb"], errors="coerce") if "pb" in d0.columns else np.nan
    df["close"] = close_live.reindex(df.index)
    df["vol240"] = vol240_live.reindex(df.index)
    df["cur_dd"] = cur_dd_live.reindex(df.index)
    df["mdd_1y"] = mdd1y_live.reindex(df.index)
    df["name"] = su["name"].reindex(df.index).fillna("")
    df["ind"] = sw_live.reindex(df.index).fillna("其他")
    ld = su["list_date"].reindex(df.index).astype(str)
    df["listed_2y"] = (pd.to_datetime(live_date) - pd.to_datetime(ld, errors="coerce")).dt.days >= 730
    df["is_st"] = df.index.isin(st_set)
    pe_3y = pd.to_numeric(d3[pe_col], errors="coerce").reindex(df.index) if pe_col in d3.columns else pd.Series(np.nan, index=df.index)
    df["pe_3y_chg"] = np.where((pe_3y > 0) & (df["pe"] > 0), df["pe"] / pe_3y - 1.0, np.nan)

    # 1. fina_indicator (strict PIT: ann_date <= live_date)
    f_schema = pq.read_schema(raw_dir / "fina_indicator.parquet").names
    need_f = [c for c in ["ts_code", "ann_date", "end_date", "roe", "roe_dt", "netprofit_yoy", "dt_netprofit_yoy", "or_yoy", "ocfps"] if c in f_schema]
    fina = pd.read_parquet(raw_dir / "fina_indicator.parquet", columns=need_f)
    fina["ann_date"] = fina["ann_date"].astype(str)
    fina["end_date"] = fina["end_date"].astype(str)
    fina = fina[(fina["ann_date"].str.len() == 8) & (fina["ann_date"] <= live_date)].sort_values(["ts_code", "ann_date", "end_date"])
    fina_by_code = {k: g for k, g in fina.groupby("ts_code")}

    # 2. annual cashflow (strict PIT: report_type=='1', end_date ending 1231, ann_date <= live_date)
    cf_schema = pq.read_schema(raw_dir / "cashflow.parquet").names
    need_cf = [c for c in ["ts_code", "ann_date", "end_date", "report_type", "n_cashflow_act", "c_pay_acq_const_fiolta", "free_cashflow"] if c in cf_schema]
    cf = pd.read_parquet(raw_dir / "cashflow.parquet", columns=need_cf)
    cf["ann_date"] = cf["ann_date"].astype(str)
    cf["end_date"] = cf["end_date"].astype(str)
    cf = cf[(cf["ann_date"].str.len() == 8) & (cf["ann_date"] <= live_date) & (cf["end_date"].str.endswith("1231"))]
    if "report_type" in cf.columns:
        cf = cf[cf["report_type"].astype(str) == "1"]
    cf = cf.sort_values(["ts_code", "end_date", "ann_date"])
    cf_by_code = {k: g for k, g in cf.groupby("ts_code")}

    # 3. annual income (strict PIT: report_type=='1', end_date ending 1231, ann_date <= live_date)
    inc_schema = pq.read_schema(raw_dir / "income.parquet").names
    need_inc = [c for c in ["ts_code", "ann_date", "end_date", "report_type", "n_income_attr_p", "n_income"] if c in inc_schema]
    inc = pd.read_parquet(raw_dir / "income.parquet", columns=need_inc)
    inc["ann_date"] = inc["ann_date"].astype(str)
    inc["end_date"] = inc["end_date"].astype(str)
    inc = inc[(inc["ann_date"].str.len() == 8) & (inc["ann_date"] <= live_date) & (inc["end_date"].str.endswith("1231"))]
    if "report_type" in inc.columns:
        inc = inc[inc["report_type"].astype(str) == "1"]
    inc = inc.sort_values(["ts_code", "end_date", "ann_date"])
    inc_by_code = {k: g for k, g in inc.groupby("ts_code")}

    # 4. dividend continuity (strict PIT: implemented cash dividend, eff_ann <= live_date)
    dv_schema = pq.read_schema(raw_dir / "dividend.parquet").names
    need_dv = [c for c in ["ts_code", "end_date", "ann_date", "imp_ann_date", "div_proc", "cash_div_tax"] if c in dv_schema]
    dv = pd.read_parquet(raw_dir / "dividend.parquet", columns=need_dv)
    dv["end_date"] = dv["end_date"].astype(str)
    eff_col = dv["imp_ann_date"].fillna(dv["ann_date"]) if "imp_ann_date" in dv.columns else dv["ann_date"]
    dv["eff_ann"] = eff_col.astype(str)
    dv = dv[(dv["div_proc"].astype(str) == "实施") & (dv["cash_div_tax"].fillna(0) > 0) & (dv["eff_ann"].str.len() == 8) & (dv["eff_ann"] <= live_date)]
    dv["fy"] = pd.to_numeric(dv["end_date"].str[:4], errors="coerce")
    dv_by_code = {k: g for k, g in dv.groupby("ts_code")}

    aux_by_code = {
        "cf": cf_by_code,
        "inc": inc_by_code,
        "dv": dv_by_code,
        "live_yr": int(live_date[:4]),
    }
    return live_date, df, fina_by_code, aux_by_code


def attach_financials(df: pd.DataFrame, fina_by_code: dict, aux_by_code: dict | None = None) -> pd.DataFrame:
    df = df.copy()
    aux = aux_by_code or {}
    cf_by_code = aux.get("cf", {})
    inc_by_code = aux.get("inc", {})
    dv_by_code = aux.get("dv", {})
    live_yr = int(aux.get("live_yr", 2026))

    roe3_l, np_l, dt_np_l, rev_l, ocf_l, ann_np_l, rpt_l = [], [], [], [], [], [], []
    fcf_y3_l, cagr3_l, div_yrs3_l = [], [], []

    for code in df.index:
        fg = fina_by_code.get(code)
        if fg is None or len(fg) == 0:
            roe3_l.append(np.nan); np_l.append(np.nan); dt_np_l.append(np.nan)
            rev_l.append(np.nan); ocf_l.append(0); ann_np_l.append(np.nan); rpt_l.append("")
        else:
            latest = fg.sort_values(["end_date", "ann_date"]).iloc[-1]
            np_yoy = float(latest["netprofit_yoy"]) if ("netprofit_yoy" in latest and pd.notna(latest["netprofit_yoy"])) else np.nan
            dt_np_yoy = float(latest["dt_netprofit_yoy"]) if ("dt_netprofit_yoy" in latest and pd.notna(latest["dt_netprofit_yoy"])) else np_yoy
            rev_yoy = float(latest["or_yoy"]) if ("or_yoy" in latest and pd.notna(latest["or_yoy"])) else np.nan
            rpt_l.append(str(latest["end_date"]))
            ann = fg[fg["end_date"].str.endswith("1231")].drop_duplicates("end_date", keep="last").sort_values("end_date").tail(3)
            if len(ann) >= 2:
                r_col = "roe_dt" if ("roe_dt" in ann.columns and ann["roe_dt"].notna().sum() >= 2) else "roe"
                roe3 = float(ann[r_col].mean())
                ocf_neg = int((ann["ocfps"] < 0).sum()) if "ocfps" in ann.columns else 0
                ann_np = float(ann["netprofit_yoy"].iloc[-1]) if pd.notna(ann["netprofit_yoy"].iloc[-1]) else np.nan
            else:
                roe3 = float(latest["roe"]) if pd.notna(latest["roe"]) else np.nan
                ocf_neg = 0
                ann_np = np.nan
            roe3_l.append(roe3); np_l.append(np_yoy); dt_np_l.append(dt_np_yoy)
            rev_l.append(rev_yoy); ocf_l.append(ocf_neg); ann_np_l.append(ann_np)

        # Free Cash Flow 3Y yield (non-financial true FCF = OCF - CapEx)
        mv_yi = df.loc[code, "mv_yi"] if "mv_yi" in df.columns else np.nan
        mv_yuan = float(mv_yi) * 1e8 if pd.notna(mv_yi) else np.nan
        cg = cf_by_code.get(code)
        fcf_vals = []
        if cg is not None and len(cg) > 0:
            csub = cg.drop_duplicates("end_date", keep="last").sort_values("end_date").tail(3)
            for _, cr in csub.iterrows():
                o = cr.get("n_cashflow_act", np.nan)
                capex = cr.get("c_pay_acq_const_fiolta", np.nan)
                f_raw = cr.get("free_cashflow", np.nan)
                if pd.notna(o):
                    if pd.notna(capex):
                        fcf_vals.append(float(o) - float(capex))
                    elif pd.notna(f_raw):
                        fcf_vals.append(float(f_raw))
        fcf_y3 = (np.mean(fcf_vals) / mv_yuan * 100.0) if (len(fcf_vals) >= 2 and pd.notna(mv_yuan) and mv_yuan > 0) else np.nan
        fcf_y3_l.append(fcf_y3)

        # 3Y annual net profit CAGR
        ig = inc_by_code.get(code)
        cagr3 = np.nan
        if ig is not None and len(ig) > 0:
            isub = ig.drop_duplicates("end_date", keep="last").sort_values("end_date").tail(4)
            np_col = "n_income_attr_p" if ("n_income_attr_p" in isub.columns and isub["n_income_attr_p"].notna().sum() >= 3) else "n_income"
            np_all = isub[np_col].dropna().astype(float).tolist()
            if len(np_all) >= 4 and np_all[-4] > 0 and np_all[-1] > 0:
                cagr3 = ((np_all[-1] / np_all[-4]) ** (1.0 / 3.0) - 1.0) * 100.0
            elif len(np_all) >= 3 and np_all[-3] > 0 and np_all[-1] > 0:
                cagr3 = ((np_all[-1] / np_all[-3]) ** (1.0 / 2.0) - 1.0) * 100.0
        cagr3_l.append(cagr3)

        # Continuous cash dividend years in past 3+ completed fiscal years
        dg = dv_by_code.get(code)
        if dg is not None and len(dg) > 0:
            dsub = dg[(dg["fy"] >= live_yr - 4) & (dg["fy"] <= live_yr - 1)]
            div_y3 = int(dsub["fy"].nunique())
        else:
            div_y3 = 0
        div_yrs3_l.append(div_y3)

    df["roe3"] = roe3_l
    df["np_yoy"] = np_l
    df["dt_np_yoy"] = dt_np_l
    df["rev_yoy"] = rev_l
    df["ocf_neg"] = ocf_l
    df["ann_np_yoy"] = ann_np_l
    df["latest_rpt"] = rpt_l
    df["fcf_yield3"] = fcf_y3_l
    df["cagr3"] = cagr3_l
    df["div_yrs3"] = div_yrs3_l
    return df


def audit_stock_flags(row: pd.Series, mv_min: float = 100.0, dv_min: float = 2.8) -> list[str]:
    flags = []
    if row["is_st"]: flags.append("ST/退市风险")
    if not row["listed_2y"]: flags.append("上市不足2年")
    if pd.isna(row["mv_yi"]) or row["mv_yi"] < mv_min: flags.append(f"市值<{mv_min:.0f}亿")
    if pd.isna(row["dv"]) or row["dv"] < dv_min: flags.append(f"股息率<{dv_min:.1f}%")
    if int(row.get("div_yrs3", 0) or 0) < 3: flags.append("连续分红不足3年")
    if pd.isna(row["pe"]) or row["pe"] <= 0 or row["pe"] >= 35: flags.append("PE异常/偏贵")
    if pd.isna(row["np_yoy"]) or row["np_yoy"] <= 0.0: flags.append(f"净利未正增({row['np_yoy']:.1f}%)" if pd.notna(row["np_yoy"]) else "净利缺失")
    dt_np = row.get("dt_np_yoy", row["np_yoy"])
    if pd.isna(dt_np) or dt_np <= 0.0: flags.append(f"扣非未正增({dt_np:.1f}%)" if pd.notna(dt_np) else "扣非缺失")
    if pd.isna(row["rev_yoy"]) or row["rev_yoy"] <= 0.0: flags.append(f"营收未正增({row['rev_yoy']:.1f}%)" if pd.notna(row["rev_yoy"]) else "营收缺失")
    cagr3 = row.get("cagr3", np.nan)
    if pd.isna(cagr3) or cagr3 <= 0.0: flags.append(f"3年利润未正增({cagr3:.1f}%)" if pd.notna(cagr3) else "3年利润增速缺失")
    if pd.notna(row["ann_np_yoy"]) and row["ann_np_yoy"] < -10.0: flags.append(f"上年报下滑({row['ann_np_yoy']:.1f}%)")
    if pd.isna(row["roe3"]) or row["roe3"] < 10.0: flags.append("3Y_ROE<10%")
    is_fin = any(k in str(row["ind"]) for k in ("银行", "非银", "保险", "证券"))
    if not is_fin:
        if row["ocf_neg"] >= 2: flags.append("经营现金流连续为负")
        fcf_y3 = row.get("fcf_yield3", np.nan)
        if pd.isna(fcf_y3) or fcf_y3 <= 0.0:
            flags.append(f"3年自由现金流为负({fcf_y3:.1f}%)" if pd.notna(fcf_y3) else "自由现金流缺失")
    if pd.notna(row["pe_3y_chg"]) and row["pe_3y_chg"] > 0.70 and row["dv"] < 3.8: flags.append("估值透支")
    if str(row["ind"]) in CYCLICAL_L1: flags.append(f"强周期({row['ind']})")
    if pd.isna(row["vol240"]) or row["vol240"] > 0.26: flags.append("波动率>26%")
    if pd.isna(row["mdd_1y"]) or row["mdd_1y"] <= -0.28: flags.append(f"近1年深跌({row['mdd_1y']*100:.0f}%)" if pd.notna(row["mdd_1y"]) else "回撤缺失")
    if pd.isna(row["cur_dd"]) or row["cur_dd"] <= -0.20: flags.append(f"距高点深跌({row['cur_dd']*100:.0f}%)" if pd.notna(row["cur_dd"]) else "回撤缺失")
    return flags


def est_buy_fee(amt: float) -> float:
    """Conservative A-share buy-side commission + transfer fee buffer (0.05%, min ¥5/order)."""
    return max(5.0, float(amt) * 0.0005) if amt > 0 else 0.0


def allocate_budget_safe_lots(
    picked: list[str],
    clean: pd.DataFrame,
    capital: float,
    max_single: float = 0.15,
) -> tuple[dict[str, int], float, float]:
    """Budget-safe & fee-reserved 100-share lot allocator enforcing V2 max_single cap & cash parking."""
    if not picked or capital <= 0:
        return {}, 0.0, 0.0
    n = len(picked)
    per_slot = min(float(max_single), 1.0 / n) * float(capital)
    equity_budget = min(float(capital), per_slot * n)
    single_cap = float(capital) * float(max_single)
    lot_costs = {c: float(clean.loc[c, "close"]) * 100.0 for c in picked}
    lot_map = {c: (int(per_slot // lot_costs[c]) if lot_costs[c] > 0 else 0) for c in picked}

    def calc_totals() -> tuple[float, float]:
        b = sum(lot_map[c] * lot_costs[c] for c in picked)
        f = sum(est_buy_fee(lot_map[c] * lot_costs[c]) for c in picked)
        return b, f

    built, total_fee = calc_totals()
    while built + total_fee > equity_budget + 1e-6:
        drop_c = max((c for c in picked if lot_map[c] > 0), key=lambda c: lot_map[c] * lot_costs[c], default=None)
        if drop_c is None:
            break
        lot_map[drop_c] -= 1
        built, total_fee = calc_totals()

    while True:
        has_zero = any(lot_map[c] == 0 and lot_costs[c] > 0 for c in picked)
        best_c, best_score = None, -1e18
        for c in picked:
            lc = lot_costs[c]
            if lc <= 0:
                continue
            cur_amt = lot_map[c] * lc
            next_amt = cur_amt + lc
            if next_amt > single_cap + 1e-6:
                continue
            next_built = built + lc
            next_fee = total_fee - est_buy_fee(cur_amt) + est_buy_fee(next_amt)
            if next_built + next_fee > equity_budget + 1e-6:
                continue
            if not has_zero and abs(next_amt - per_slot) >= abs(cur_amt - per_slot):
                continue
            score = (1e9 if lot_map[c] == 0 else 0.0) + (per_slot - cur_amt)
            if score > best_score:
                best_score, best_c = score, c
        if best_c is None:
            break
        lot_map[best_c] += 1
        built, total_fee = calc_totals()
    return lot_map, equity_budget, per_slot


def main():
    ap = argparse.ArgumentParser(description="Personal-DivLowVol-10 v2.3 (严格筛选 · 无放宽回退 · 单股上限15%)")
    ap.add_argument("--capital", type=float, default=320000.0, help="红利组合预算 (元), 如100万总资金按32%%满配填 320000")
    ap.add_argument("--holdings", type=str, default="", help="当前已持有股票代码, 逗号分隔, 如 002807.SZ")
    ap.add_argument("--n-stocks", type=int, default=10, help="目标持股数量上限, 默认 10")
    ap.add_argument("--max-ind", type=int, default=3, help="单申万一级行业持股上限, 默认 3")
    ap.add_argument("--max-single", type=float, default=0.15, help="单股占红利组合权重上限, 默认 0.15 (15%%, 7股即可满配)")
    ap.add_argument("--buf-rank", type=int, default=20, help="已有持仓保留缓冲排名, 默认 Top-20")
    ap.add_argument("--mv-min", type=float, default=100.0, help="最低市值(亿元), 默认 100")
    ap.add_argument("--dv-min", type=float, default=2.8, help="最低股息率(%%), 默认 2.8")
    ap.add_argument("--as-of", type=str, default=None, help="可选基准日 YYYYMMDD, 默认最新")
    ap.add_argument("--export-json", type=str, default="", help="导出 JSON 清单路径")
    args = ap.parse_args()

    holdings = [x.strip().upper() for x in args.holdings.split(",") if x.strip()]
    live_date, df_all, fina_by_code, aux_by_code = build_live_panel(RAW_DIR, as_of=args.as_of)

    pre_mask = (
        (~df_all["is_st"]) & df_all["listed_2y"] &
        (df_all["mv_yi"] >= max(50.0, args.mv_min - 20.0)) &
        (df_all["dv"] >= max(1.5, args.dv_min - 1.0)) &
        (df_all["pe"] > 0) & (df_all["pe"] < 40.0)
    )
    inspect_idx = df_all.index[pre_mask].union(pd.Index([c for c in holdings if c in df_all.index]))
    panel = attach_financials(df_all.loc[inspect_idx], fina_by_code, aux_by_code)

    panel["flags"] = [audit_stock_flags(row, mv_min=args.mv_min, dv_min=args.dv_min) for _, row in panel.iterrows()]
    clean = panel[panel["flags"].map(len) == 0].copy()
    if len(clean) > 0:
        clean["score"] = (
            0.38 * (-clean["vol240"].rank(pct=True)) +
            0.28 * (clean["dv"].rank(pct=True)) +
            0.14 * (clean["roe3"].rank(pct=True)) +
            0.20 * (-clean["pe_3y_chg"].fillna(0.0).rank(pct=True))
        )
        clean = clean.sort_values("score", ascending=False)
        clean["rank"] = np.arange(1, len(clean) + 1)

    top_buf = set(clean.index[:args.buf_rank]) if len(clean) > 0 else set()
    picked, ind_cnt = [], {}

    def can_pick(code: str) -> bool:
        ind = clean.loc[code, "ind"]
        return ind_cnt.get(ind, 0) < args.max_ind

    for c in clean.index:
        if c in holdings and c in top_buf and can_pick(c):
            picked.append(c); ind_cnt[clean.loc[c, "ind"]] = ind_cnt.get(clean.loc[c, "ind"], 0) + 1
            if len(picked) >= args.n_stocks:
                break
    for c in clean.index:
        if len(picked) >= args.n_stocks:
            break
        if c in picked:
            continue
        if can_pick(c):
            picked.append(c); ind_cnt[clean.loc[c, "ind"]] = ind_cnt.get(clean.loc[c, "ind"], 0) + 1

    n_pick = len(picked)
    target_eq_frac = min(1.0, n_pick * args.max_single) if n_pick > 0 else 0.0
    cash_park_frac = max(0.0, 1.0 - target_eq_frac)

    print("=" * 136)
    print(
        f" Personal-DivLowVol-10 v2.3 (严格筛选 · 4条财务底线 · 单股≤{args.max_single*100:.0f}%) | 基准日: {live_date} "
        f"| 红利组合预算: ¥{args.capital:,.0f} | 达标池: {len(clean)}只 -> 入选: {n_pick}只 "
        f"(股票 {target_eq_frac*100:.0f}% / 短融停泊 {cash_park_frac*100:.0f}%)"
    )
    print("=" * 136)

    if holdings:
        print("\n[1] 当前持仓检查:")
        for c in holdings:
            if c not in panel.index:
                print(f"  - {c}: 未在行情库中找到")
                continue
            r = panel.loc[c]
            fl = r["flags"]
            rk = int(clean.loc[c, "rank"]) if c in clean.index else -1
            status = "PASS -> 保留持有" if c in picked else ("PASS(池内候补)" if len(fl) == 0 else f"触发淘汰 -> 建议剔除 ({', '.join(fl)})")
            p3 = f"{r['pe_3y_chg']*100:+.0f}%" if pd.notna(r["pe_3y_chg"]) else "N/A"
            fcf_s = f"{r['fcf_yield3']:+.1f}%" if pd.notna(r["fcf_yield3"]) else "N/A"
            cg_s = f"{r['cagr3']:+.1f}%" if pd.notna(r["cagr3"]) else "N/A"
            print(f"  - {c} {r['name']:8s} ({r['ind']:4s}) | 价={r['close']:6.2f} PE={r['pe']:5.2f}({p3}) DV={r['dv']:4.2f}% FCF={fcf_s} ROE3={r['roe3']:4.1f}% DtNP={r['dt_np_yoy']:+5.1f}% 3Y={cg_s} Vol={r['vol240']*100:4.1f}% | 排名={rk if rk>0 else '淘汰'} | {status}")

    lot_map, eq_budget, per_slot = allocate_budget_safe_lots(picked, clean, args.capital, max_single=args.max_single)
    rows_out = []
    total_used = 0.0

    if n_pick == 0:
        print("\n[2] 本期达标候选为 0 只（不放宽标准凑数）:")
        print(f"    → 红利组合全部资金 (¥{args.capital:,.0f}) 配置短融/货基 ETF (511360.SH / 511880.SH)。")
    else:
        print(f"\n[2] 本期入选 {n_pick} 只严格达标股 (单只目标 ¥{per_slot:,.0f} ≤ {args.max_single*100:.0f}%, 股票预算 ¥{eq_budget:,.0f}, 空位停泊短融 ¥{args.capital - eq_budget:,.0f}):")
        print(f'{"#":>2s} {"代码":9s} {"名称":8s} {"行业":6s} | {"现价":6s} {"建议股数":7s} {"实际金额":9s} {"占比":5s} | {"PE":5s} {"3YΔPE":6s} {"DV%":5s} {"FCF%":6s} {"ROE3%":5s} {"DtNP%":6s} {"3Y%":6s} {"Vol%":5s} | {"操作"}')
        for i, c in enumerate(picked, 1):
            r = clean.loc[c]
            px_c = float(r["close"])
            shares = lot_map[c] * 100
            amt = shares * px_c
            total_used += amt
            act = "保留持有" if c in holdings else "新进买入"
            p3 = f"{r['pe_3y_chg']*100:+5.0f}%" if pd.notna(r["pe_3y_chg"]) else "  N/A"
            is_fin = any(k in str(r["ind"]) for k in ("银行", "非银", "保险", "证券"))
            fcf_val = None if (is_fin or pd.isna(r["fcf_yield3"])) else round(float(r["fcf_yield3"]), 1)
            fcf_s = f"{fcf_val:+5.1f}%" if fcf_val is not None else "   —  "
            cg_val = round(float(r["cagr3"]), 1) if pd.notna(r["cagr3"]) else None
            cg_s = f"{cg_val:+5.1f}%" if cg_val is not None else "  N/A "
            w_leg = (amt / args.capital * 100.0) if args.capital > 0 else 0.0
            print(f"{i:2d} {c:9s} {r['name']:8s} {r['ind']:6s} | {px_c:6.2f} {shares:6d}股 ¥{amt:8,.0f} {w_leg:4.1f}% | {r['pe']:5.2f} {p3:>6s} {r['dv']:5.2f} {fcf_s:>6s} {r['roe3']:5.1f} {r['dt_np_yoy']:+6.1f} {cg_s:>6s} {r['vol240']*100:5.1f} | {act}")
            rows_out.append({
                "rank": i, "ts_code": c, "name": r["name"], "industry": r["ind"],
                "close": round(px_c, 2), "shares": shares, "amount": round(amt, 2),
                "target_weight_pct": round(min(args.max_single, 1.0 / n_pick) * 100.0, 2),
                "pe": round(float(r["pe"]), 2),
                "pe_3y_chg_pct": round(float(r["pe_3y_chg"]) * 100.0, 1) if pd.notna(r["pe_3y_chg"]) else None,
                "dv": round(float(r["dv"]), 2),
                "fcf_yield3": fcf_val,
                "roe3": round(float(r["roe3"]), 2),
                "rev_yoy": round(float(r["rev_yoy"]), 2),
                "np_yoy": round(float(r["np_yoy"]), 2),
                "dt_np_yoy": round(float(r["dt_np_yoy"]), 2),
                "cagr3": cg_val,
                "div_yrs3": int(r["div_yrs3"]),
                "vol240": round(float(r["vol240"]) * 100.0, 2),
                "mdd_1y": round(float(r["mdd_1y"]) * 100.0, 1),
                "action": act,
            })

        sub = clean.loc[picked]
        print("-" * 136)
        print(
            f"组合统计 | 合计建仓: ¥{total_used:,.0f} (股票 {total_used/args.capital*100:.1f}%, "
            f"停泊短融/余留现金 ¥{args.capital - total_used:,.0f}) | 行业数: {sub['ind'].nunique()} ({sub['ind'].value_counts().to_dict()})"
        )
        print(
            f"组合指标 | 等权PE={sub['pe'].mean():.2f}x | 等权股息率={sub['dv'].mean():.2f}% | "
            f"3Y_ROE={sub['roe3'].mean():.1f}% | 3Y复合增速={sub['cagr3'].mean():+.1f}% | Vol240={sub['vol240'].mean()*100:.1f}% | 1Y最大回撤均值={sub['mdd_1y'].mean()*100:.1f}%"
        )

    backups = [c for c in clean.index if c not in picked][:5]
    if backups:
        print("\n[3] 备选标的 Top-5 (全部符合筛选条件):")
        for j, c in enumerate(backups, 1):
            r = clean.loc[c]
            p3 = f"{r['pe_3y_chg']*100:+5.0f}%" if pd.notna(r["pe_3y_chg"]) else "  N/A"
            print(f"  B{j}. {c} {r['name']:8s} ({r['ind']:6s}) | 价={r['close']:6.2f} PE={r['pe']:5.2f}({p3}) DV={r['dv']:4.2f}% ROE3={r['roe3']:4.1f}% DtNP={r['dt_np_yoy']:+5.1f}% 3Y={r['cagr3']:+5.1f}% Vol={r['vol240']*100:4.1f}%")

    if args.export_json:
        payload = {
            "version": "2.3",
            "mode": "V2_strict_no_fallback_4clean",
            "as_of": live_date,
            "capital": float(args.capital),
            "max_single_pct": round(args.max_single * 100.0, 2),
            "pool_count": int(len(clean)),
            "picked_count": int(n_pick),
            "target_equity_pct": round(target_eq_frac * 100.0, 2),
            "cash_park_pct": round(cash_park_frac * 100.0, 2),
            "est_buy_fee": round(sum(est_buy_fee(r["amount"]) for r in rows_out), 2),
            "inception_note": "实盘建仓基准日 2026-12-04（Div10 v2.3：保留已有持仓 002807.SZ，严格执行非金融FCF>0、扣非>0、3年利润复合>0、连续3年分红，之后按4月底/10月底半年复筛换股）",
            "picks": rows_out,
        }
        Path(args.export_json).write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
