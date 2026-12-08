#!/usr/bin/env python3
"""
Personal-DivLowVol-10 v2.2 (宁缺毋滥 · 严格无回退 · 单股上限15% · 空位停泊短融/货基)
================================================================================
统一实盘与回测唯一真源 (Single Source of Truth)：
  1. 严格门槛（无 FB1/FB2 放宽回退）：
     - 非 ST/退市、上市 ≥ 730 天、总市值 ≥ 100 亿、股息率 (dv_ttm.fillna(dv_ratio)) ≥ 2.8%、0 < PE < 35
     - 双正增长：最新 PIT 财报 营收同比 > 0% 且 归母净利同比 > 0%，上期完整年报净利同比 ≥ -10%
     - 质量底座：3Y 平均 ROE ≥ 10%，非金融近 3 年经营现金流负值年数 < 2
     - 估值与周期过滤：剔除强周期申万一级行业、剔除 (3Y ΔPE > +70% 且 DV < 3.8%) 泡沫股
     - 防大坑低波（严格 250 交易日窗口）：Vol250 ≤ 26%、近 1 年最大回撤 > -28%、距 1 年高点回撤 > -20%
  2. 综合打分（含 20% 抗 PE 膨胀因子）：
     0.38*(-vol) + 0.28*(dv) + 0.14*(roe3) + 0.20*(-pe_3y_chg)
  3. 组合构建与宁缺毋滥规则（V2 · max_single=15%）：
     - 至多选 10 只、单申万一级行业 ≤ 3 只、Top-20 持仓缓冲防无谓换手
     - 单股权重上限 = min(15%, 1 / k)（对应 32% 宏观档位下占总资金 ≤ 4.8%）：
       * k >= 7 只：股票腿 100% 满配（如 10 只各 10%，7 只各 14.3%）
       * 1 <= k <= 6 只：仅投 k × 15% 于股票，余下 (1 - k × 15%) 自动停泊短融/货基 ETF
       * k == 0 只：股票腿 100% 停泊短融/货基 ETF（零崩溃、零硬凑烂股）
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import numpy as np
import pandas as pd
import pyarrow.parquet as pq

RAW_DIR = Path("/home/ubuntu/ashare_qdlv20/data/raw")
CYCLICAL_L1 = {
    "煤炭", "石油石化", "有色金属", "钢铁", "房地产",
    "基础化工", "建筑材料", "建筑装饰", "化工", "采掘", "综合",
}


def load_live_panel(raw_dir: Path, as_of: str | None = None):
    su = pd.read_parquet(raw_dir / "stock_universe.parquet").drop_duplicates("ts_code").set_index("ts_code")
    sw_df = pd.read_parquet(raw_dir / "sw_industry_pit.parquet")
    nc = pd.read_parquet(raw_dir / "namechange.parquet")
    cal = pd.read_parquet(raw_dir / "trade_cal.parquet")
    cal["cal_date"] = cal["cal_date"].astype(str)
    open_dts = sorted(cal[cal["is_open"] == 1]["cal_date"].tolist())

    d_probe = pd.read_parquet(raw_dir / "daily.parquet", columns=["trade_date"])
    max_dt = str(d_probe["trade_date"].astype(str).max())
    live_date = as_of if (as_of and as_of <= max_dt) else max_dt
    open_upto = [d for d in open_dts if d <= live_date]
    # Exact 251 trading bars for 250-return trailing window (bit-for-bit identical to backtest)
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
    # Strict PIT SW industry (matches backtest bit-for-bit, zero post-hoc leakage)
    df["ind"] = sw_live.reindex(df.index).fillna("其他")
    ld = su["list_date"].reindex(df.index).astype(str)
    df["listed_2y"] = (pd.to_datetime(live_date) - pd.to_datetime(ld, errors="coerce")).dt.days >= 730
    df["is_st"] = df.index.isin(st_set)
    pe_3y = pd.to_numeric(d3[pe_col], errors="coerce").reindex(df.index) if pe_col in d3.columns else pd.Series(np.nan, index=df.index)
    df["pe_3y_chg"] = np.where((pe_3y > 0) & (df["pe"] > 0), df["pe"] / pe_3y - 1.0, np.nan)

    f_schema = pq.read_schema(raw_dir / "fina_indicator.parquet").names
    need_f = [c for c in ["ts_code", "ann_date", "end_date", "roe", "roe_dt", "netprofit_yoy", "or_yoy", "ocfps"] if c in f_schema]
    fina = pd.read_parquet(raw_dir / "fina_indicator.parquet", columns=need_f)
    fina["ann_date"] = fina["ann_date"].astype(str)
    fina["end_date"] = fina["end_date"].astype(str)
    fina = fina[(fina["ann_date"].str.len() == 8) & (fina["ann_date"] <= live_date)].sort_values(["ts_code", "ann_date", "end_date"])
    fina_by_code = {k: g for k, g in fina.groupby("ts_code")}

    return live_date, df, fina_by_code


def attach_financials(df: pd.DataFrame, fina_by_code: dict) -> pd.DataFrame:
    df = df.copy()
    roe3_l, np_l, rev_l, ocf_l, ann_np_l, rpt_l = [], [], [], [], [], []
    for code in df.index:
        fg = fina_by_code.get(code)
        if fg is None or len(fg) == 0:
            roe3_l.append(np.nan); np_l.append(np.nan); rev_l.append(np.nan); ocf_l.append(0); ann_np_l.append(np.nan); rpt_l.append("")
            continue
        latest = fg.sort_values(["end_date", "ann_date"]).iloc[-1]
        np_yoy = latest["netprofit_yoy"] if "netprofit_yoy" in latest else np.nan
        rev_yoy = latest["or_yoy"] if "or_yoy" in latest else np.nan
        rpt_l.append(str(latest["end_date"]))
        ann = fg[fg["end_date"].str.endswith("1231")].drop_duplicates("end_date", keep="last").sort_values("end_date").tail(3)
        if len(ann) >= 2:
            r_col = "roe_dt" if ("roe_dt" in ann.columns and ann["roe_dt"].notna().sum() >= 2) else "roe"
            roe3 = ann[r_col].mean()
            ocf_neg = int((ann["ocfps"] < 0).sum()) if "ocfps" in ann.columns else 0
            ann_np = ann["netprofit_yoy"].iloc[-1]
        else:
            roe3 = latest["roe"]
            ocf_neg = 0
            ann_np = np.nan
        roe3_l.append(roe3); np_l.append(np_yoy); rev_l.append(rev_yoy); ocf_l.append(ocf_neg); ann_np_l.append(ann_np)
    df["roe3"] = roe3_l
    df["np_yoy"] = np_l
    df["rev_yoy"] = rev_l
    df["ocf_neg"] = ocf_l
    df["ann_np_yoy"] = ann_np_l
    df["latest_rpt"] = rpt_l
    return df


def audit_stock_flags(row: pd.Series, mv_min: float = 100.0, dv_min: float = 2.8) -> list[str]:
    flags = []
    if row["is_st"]: flags.append("ST/退市风险")
    if not row["listed_2y"]: flags.append("上市不足2年")
    if pd.isna(row["mv_yi"]) or row["mv_yi"] < mv_min: flags.append(f"市值<{mv_min:.0f}亿")
    if pd.isna(row["dv"]) or row["dv"] < dv_min: flags.append(f"股息率<{dv_min:.1f}%")
    if pd.isna(row["pe"]) or row["pe"] <= 0 or row["pe"] >= 35: flags.append("PE异常/偏贵")
    if pd.isna(row["np_yoy"]) or row["np_yoy"] <= 0.0: flags.append(f"净利未正增({row['np_yoy']:.1f}%)" if pd.notna(row["np_yoy"]) else "净利缺失")
    if pd.isna(row["rev_yoy"]) or row["rev_yoy"] <= 0.0: flags.append(f"营收未正增({row['rev_yoy']:.1f}%)" if pd.notna(row["rev_yoy"]) else "营收缺失")
    if pd.notna(row["ann_np_yoy"]) and row["ann_np_yoy"] < -10.0: flags.append(f"上年报暴雷({row['ann_np_yoy']:.1f}%)")
    if pd.isna(row["roe3"]) or row["roe3"] < 10.0: flags.append("3Y_ROE<10%")
    is_fin = any(k in str(row["ind"]) for k in ("银行", "非银", "保险", "证券"))
    if (not is_fin) and row["ocf_neg"] >= 2: flags.append("现金流连续为负")
    if pd.notna(row["pe_3y_chg"]) and row["pe_3y_chg"] > 0.70 and row["dv"] < 3.8: flags.append("估值透支泡沫")
    if str(row["ind"]) in CYCLICAL_L1: flags.append(f"强周期({row['ind']})")
    if pd.isna(row["vol240"]) or row["vol240"] > 0.26: flags.append("波动率>26%")
    if pd.isna(row["mdd_1y"]) or row["mdd_1y"] <= -0.28: flags.append(f"近1年大坑({row['mdd_1y']*100:.0f}%)" if pd.notna(row["mdd_1y"]) else "回撤缺失")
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
    ap = argparse.ArgumentParser(description="Personal-DivLowVol-10 v2.2 (宁缺毋滥 · 无回退 · 单股上限15%)")
    ap.add_argument("--capital", type=float, default=320000.0, help="股票腿预算 (元), 如100万总资金按32%%满配填 320000")
    ap.add_argument("--holdings", type=str, default="002807.SZ", help="当前持仓股票代码(逗号分隔)")
    ap.add_argument("--n-stocks", type=int, default=10, help="目标最多持股数, 默认 10")
    ap.add_argument("--max-ind", type=int, default=3, help="单申万一级行业最大持股数, 默认 3")
    ap.add_argument("--max-single", type=float, default=0.15, help="单股占股票腿权重上限, 默认 0.15 (15%%, 7股即满配)")
    ap.add_argument("--mv-min", type=float, default=100.0, help="最小总市值(亿元), 默认 100")
    ap.add_argument("--dv-min", type=float, default=2.8, help="最小股息率(%%), 默认 2.8")
    ap.add_argument("--buf-rank", type=int, default=20, help="已有持仓保留缓冲排名, 默认 20")
    ap.add_argument("--as-of", type=str, default=None, help="历史回放日期 YYYYMMDD")
    ap.add_argument("--export-json", type=str, default=None, help="导出JSON路径")
    args = ap.parse_args()

    holdings = [c.strip().upper() for c in args.holdings.split(",") if c.strip()]
    live_date, df_all, fina_by_code = load_live_panel(RAW_DIR, as_of=args.as_of)

    # Exact pre-filter matching build_v22_strict.py (NO .head(500) truncation!)
    pre_mask = (
        (~df_all["is_st"]) & df_all["listed_2y"] &
        (df_all["mv_yi"] >= min(80.0, args.mv_min)) &
        (df_all["dv"] >= min(2.0, args.dv_min)) &
        (df_all["pe"] > 0) & (df_all["pe"] < 38.0)
    )
    cand_idx = df_all[pre_mask].index.tolist()
    inspect_idx = list(dict.fromkeys(cand_idx + [c for c in holdings if c in df_all.index]))
    panel = attach_financials(df_all.loc[inspect_idx], fina_by_code)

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

    print("=" * 124)
    print(
        f" Personal-DivLowVol-10 v2.2 (宁缺毋滥 · 无回退 · 单股≤{args.max_single*100:.0f}%) | 基准日: {live_date} "
        f"| 股票腿预算: ¥{args.capital:,.0f} | 严格池: {len(clean)}只 -> 入选: {n_pick}只 "
        f"(股票 {target_eq_frac*100:.0f}% / 短融停泊 {cash_park_frac*100:.0f}%)"
    )
    print("=" * 124)

    if holdings:
        print("\n[1] 当前持仓排雷体检:")
        for c in holdings:
            if c not in panel.index:
                print(f"  - {c}: 未在行情库中找到")
                continue
            r = panel.loc[c]
            fl = r["flags"]
            rk = int(clean.loc[c, "rank"]) if c in clean.index else -1
            status = "PASS -> 保留持有" if c in picked else ("PASS(池内候补)" if len(fl) == 0 else f"触发红线 -> 建议剔除 ({', '.join(fl)})")
            p3 = f"{r['pe_3y_chg']*100:+.0f}%" if pd.notna(r["pe_3y_chg"]) else "N/A"
            print(f"  - {c} {r['name']:8s} ({r['ind']:4s}) | 价={r['close']:6.2f} PE={r['pe']:5.2f}({p3}) DV={r['dv']:4.2f}% ROE3={r['roe3']:4.1f}% Rev={r['rev_yoy']:+5.1f}% NP={r['np_yoy']:+5.1f}% Vol={r['vol240']*100:4.1f}% 1YDD={r['mdd_1y']*100:5.1f}% | 排名={rk if rk>0 else '淘汰'} | {status}")

    lot_map, eq_budget, per_slot = allocate_budget_safe_lots(picked, clean, args.capital, max_single=args.max_single)
    rows_out = []
    total_used = 0.0

    if n_pick == 0:
        print("\n[2] 本期严格达标池为 0 只（宁缺毋滥，绝不放宽凑数）:")
        print(f"    → 股票腿 100% 资金 (¥{args.capital:,.0f}) 全部停泊短融/货基 ETF (511360.SH / 511880.SH)！")
    else:
        print(f"\n[2] 本期入选 {n_pick} 只严格达标股 (单只目标 ¥{per_slot:,.0f} ≤ {args.max_single*100:.0f}%, 股票预算 ¥{eq_budget:,.0f}, 空位停泊短融 ¥{args.capital - eq_budget:,.0f}):")
        print(f'{"#":>2s} {"代码":9s} {"名称":8s} {"行业":6s} | {"现价":6s} {"建议股数":7s} {"实际金额":9s} {"占腿":5s} | {"PE":5s} {"3YΔPE":6s} {"DV%":5s} {"ROE3%":5s} {"Rev%":6s} {"NP%":6s} {"Vol%":5s} {"1YDD":6s} | {"操作"}')
        for i, c in enumerate(picked, 1):
            r = clean.loc[c]
            px_c = float(r["close"])
            shares = lot_map[c] * 100
            amt = shares * px_c
            total_used += amt
            act = "保留持有" if c in holdings else "新进买入"
            p3 = f"{r['pe_3y_chg']*100:+5.0f}%" if pd.notna(r["pe_3y_chg"]) else "  N/A"
            w_leg = (amt / args.capital * 100.0) if args.capital > 0 else 0.0
            print(f"{i:2d} {c:9s} {r['name']:8s} {r['ind']:6s} | {px_c:6.2f} {shares:6d}股 ¥{amt:8,.0f} {w_leg:4.1f}% | {r['pe']:5.2f} {p3:>6s} {r['dv']:5.2f} {r['roe3']:5.1f} {r['rev_yoy']:+6.1f} {r['np_yoy']:+6.1f} {r['vol240']*100:5.1f} {r['mdd_1y']*100:5.1f}% | {act}")
            rows_out.append({
                "rank": i, "ts_code": c, "name": r["name"], "industry": r["ind"],
                "close": round(px_c, 2), "shares": shares, "amount": round(amt, 2),
                "target_weight_pct": round(min(args.max_single, 1.0 / n_pick) * 100.0, 2),
                "pe": round(float(r["pe"]), 2),
                "pe_3y_chg_pct": round(float(r["pe_3y_chg"]) * 100.0, 1) if pd.notna(r["pe_3y_chg"]) else None,
                "dv": round(float(r["dv"]), 2),
                "roe3": round(float(r["roe3"]), 2), "rev_yoy": round(float(r["rev_yoy"]), 2),
                "np_yoy": round(float(r["np_yoy"]), 2), "vol240": round(float(r["vol240"]) * 100.0, 2),
                "mdd_1y": round(float(r["mdd_1y"]) * 100.0, 1), "action": act,
            })

        sub = clean.loc[picked]
        print("-" * 124)
        print(
            f"组合统计 | 合计建仓: ¥{total_used:,.0f} (股票 {total_used/args.capital*100:.1f}%, "
            f"停泊短融/余留现金 ¥{args.capital - total_used:,.0f}) | 行业数: {sub['ind'].nunique()} ({sub['ind'].value_counts().to_dict()})"
        )
        print(
            f"因子画像 | 等权PE={sub['pe'].mean():.2f}x | 等权股息率={sub['dv'].mean():.2f}% | "
            f"3Y_ROE={sub['roe3'].mean():.1f}% | Vol240={sub['vol240'].mean()*100:.1f}% | 1Y最大回撤均值={sub['mdd_1y'].mean()*100:.1f}%"
        )

    backups = [c for c in clean.index if c not in picked][:5]
    if backups:
        print("\n[3] 候补替补席 Top-5 (全部严格双正增长+无大坑):")
        for j, c in enumerate(backups, 1):
            r = clean.loc[c]
            p3 = f"{r['pe_3y_chg']*100:+5.0f}%" if pd.notna(r["pe_3y_chg"]) else "  N/A"
            print(f"  B{j}. {c} {r['name']:8s} ({r['ind']:6s}) | 价={r['close']:6.2f} PE={r['pe']:5.2f}({p3}) DV={r['dv']:4.2f}% ROE3={r['roe3']:4.1f}% Rev={r['rev_yoy']:+5.1f}% NP={r['np_yoy']:+5.1f}% Vol={r['vol240']*100:4.1f}% 1YDD={r['mdd_1y']*100:5.1f}%")

    if args.export_json:
        payload = {
            "version": "2.2",
            "mode": "V2_strict_no_fallback",
            "as_of": live_date,
            "capital": float(args.capital),
            "max_single_pct": round(args.max_single * 100.0, 2),
            "pool_count": int(len(clean)),
            "picked_count": int(n_pick),
            "target_equity_pct": round(target_eq_frac * 100.0, 2),
            "cash_park_pct": round(cash_park_frac * 100.0, 2),
            "est_buy_fee": round(sum(est_buy_fee(r["amount"]) for r in rows_out), 2),
            "inception_note": "实盘建仓基准日 2026-12-04（保留已有持仓 002807.SZ，之后按 4 月底/10 月底半年复筛换股）",
            "picks": rows_out,
        }
        Path(args.export_json).write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
