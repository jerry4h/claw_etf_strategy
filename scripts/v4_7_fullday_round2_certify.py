#!/usr/bin/env python3
"""v4.7 全天决战 Round 2：修复合成路径 QDII 溢价日历泄漏后，对双线全部 Adv3-PASS 种子跑 7-seed 终极认证 + 200-path OOS3."""
from __future__ import annotations

import datetime as dt
import json
import subprocess
import sys
import time
import warnings
from pathlib import Path

warnings.filterwarnings("ignore")

PROJ = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJ))

from src.strategy import load_config
import scripts.v4_7_fullday_showdown as sd

OUT_DIR = PROJ / "output" / "experiments" / "v4_7_fullday"
LOG_PATH = OUT_DIR / "round2.log"


def log(msg: str) -> None:
    ts = dt.datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    line = f"[{ts}] {msg}"
    print(line, flush=True)
    with open(LOG_PATH, "a", encoding="utf-8") as f:
        f.write(line + "\n")


def main() -> None:
    t0 = time.time()
    log("============================================================")
    log("启动 Round 2: 修复合成路径 QDII 守卫后的 7-seed 终极认证与双线决战")
    log("============================================================")
    base = load_config(PROJ / "config" / "strategy_v4_6.yaml")
    base_yaml = PROJ / "config" / "strategy_v4_6.yaml"
    dc6, do6 = sd.load_daily_ohlc_6etf()
    ev_mod = sd._load_mod("evaluate", "scripts/evaluate.py")

    p1 = json.loads((OUT_DIR / "phase1_search.json").read_text(encoding="utf-8"))
    v46 = p1["v46_baseline"]
    sh_gate = round(v46["daily_sharpe"] - 0.02, 4)

    # 汇总 Phase 1 全部 DD<=7.00% 且 Adv3 PASS 的种子 + 1 组 6-ETF 国债走弱切换显式对照
    qdii_tiers = [[0.03, 0.25], [0.05, 0.50], [0.08, 0.75]]
    finalists = {"A_6etf": [], "B_5etf": []}
    for tr in ("A_6etf", "B_5etf"):
        for it in p1["tracks"][tr]["top_adv3"]:
            if it["sim"]["daily_max_drawdown"] <= 0.0700 and it["adv3"]["verdict"] == "PASS":
                p = dict(it["params"])
                p["qdii_premium_enabled"] = True
                p["qdii_premium_tiers"] = qdii_tiers
                finalists[tr].append({"name": f"{it['id']}_qdii358", "params": p})

    # 额外加入 1 组 6-ETF 基础方案 + 国债走弱切换 (测试国债走弱切换在 7-seed 中的真实增益)
    finalists["A_6etf"].append({
        "name": "A_6etf_054_bs80_qdii358",
        "params": {
            "cash_etf_enabled": True,
            "cash_base_ratio": 0.0,
            "vol_defense_mode": "offensive_blend",
            "vol_blend_alpha": 0.65,
            "bond_stress_enabled": True,
            "bond_stress_mom_window": 8,
            "bond_stress_mom_threshold": 0.0,
            "bond_stress_dd_window": 26,
            "bond_stress_dd_threshold": 0.015,
            "bond_stress_shift": 0.80,
            "pvd_gate_mode": "legacy",
            "def_alloc": 0.35,
            "step_low": 0.075,
            "step_high": 0.38,
            "max_def": 0.83,
            "qdii_premium_enabled": True,
            "qdii_premium_tiers": qdii_tiers,
        },
    })

    # Step 1: 7-seed Adv7 全量决战
    adv7_board = {"A_6etf": [], "B_5etf": []}
    for tr, dpath in [("A_6etf", sd.NAV_6ETF), ("B_5etf", sd.NAV_5ETF)]:
        log(f"--- Step 1 ({tr}): 7-seed Adv7 on {len(finalists[tr])} finalists ---")
        for item in finalists[tr]:
            cfg = sd.apply_params(base, item["params"])
            sim = sd.simulate_realistic_daily_v2(cfg, dc6, do6, dpath, fee_rate=0.0010)
            ev7 = ev_mod.evaluate_full(cfg, d_max=0.12, seeds=(11, 22, 33, 44, 55, 66, 77), include_corr_scenarios=True)
            rec = {
                "name": item["name"],
                "params": item["params"],
                "sim": sim,
                "adv7": {
                    "verdict": ev7["verdict"],
                    "worst_maxdd": round(float(ev7["adversarial"]["worst_maxdd"]), 5),
                    "failed": ev7["failed_constraints"],
                },
            }
            adv7_board[tr].append(rec)
            log(f"  {item['name']:28s} | Sh={sim['daily_sharpe']:.4f}, DD={sim['daily_max_drawdown']*100:.2f}%, Ann={sim['annual_return']*100:.2f}% | Adv7={rec['adv7']['verdict']} (wDD={rec['adv7']['worst_maxdd']*100:.2f}%, fail={rec['adv7']['failed']})")

    (OUT_DIR / "round2_adv7_board.json").write_text(json.dumps(adv7_board, indent=2, ensure_ascii=False), encoding="utf-8")

    # Step 2: 每条线选出 7-seed 冠军 (优先 Adv7 PASS & DD<=7.00% & Sh>=sh_gate, 按 T+1 10bp Sharpe 排序)
    champions = {}
    for tr in ("A_6etf", "B_5etf"):
        def _rk(x):
            a_ok = (x["adv7"]["verdict"] == "PASS" and x["adv7"]["worst_maxdd"] <= 0.1200)
            d_ok = (x["sim"]["daily_max_drawdown"] <= 0.0700)
            s_ok = (x["sim"]["daily_sharpe"] >= sh_gate)
            tier = 0 if (a_ok and d_ok and s_ok) else 1 if (a_ok and d_ok) else 2 if a_ok else 3
            return (tier, -x["sim"]["daily_sharpe"], x["sim"]["daily_max_drawdown"])
        best = sorted(adv7_board[tr], key=_rk)[0]
        champions[tr] = best
        log(f"==> {tr} 7-seed Champion: {best['name']} | Sh={best['sim']['daily_sharpe']:.4f}, DD={best['sim']['daily_max_drawdown']*100:.2f}%, Adv7={best['adv7']['verdict']} ({best['adv7']['worst_maxdd']*100:.2f}%)")

    # Step 3: 深度压力审计 (滑点 5/10/20/30bp + Walk-Forward + 511880 vs 511360)
    log("--- Step 3: Deep Stress Audit (Slippage + Walk-Forward + 511360) ---")
    p2_mock = {"tracks": {"A_6etf": {"champion": champions["A_6etf"]}, "B_5etf": {"champion": champions["B_5etf"]}}}
    # 清除旧 p3 checkpoint 以用新冠军重跑
    p3_file = OUT_DIR / "phase3_stress_audit.json"
    if p3_file.exists():
        p3_file.unlink()
    p3 = sd.run_phase3(base, dc6, do6, p2_mock)

    # Step 4: 对双线 7-seed 冠军跑 200-path 三通道 OOS + rebalance_live --verify + pytest
    log("--- Step 4: 200-path 3-channel OOS + Verify + Pytest ---")
    cert = {}
    for tr, nav_rel in [
        ("A_6etf", "data/experiments/v4_7_fullday/all_etfs_nav_6etf.csv"),
        ("B_5etf", "data/all_etfs_nav_latest.csv"),
    ]:
        ch = champions[tr]
        cfg = sd.apply_params(base, ch["params"])
        cand_yaml = OUT_DIR / f"champion_{tr}_r2.yaml"
        sd.save_cfg_yaml(base_yaml, cfg, cand_yaml, f"4.7-{tr}", f"Round 2 certified champion: {ch['name']}", nav_rel)

        oos_out = OUT_DIR / f"oos_{tr}_r2_vs_v46.json"
        log(f"  Running 200-path OOS3 for {tr} ({ch['name']})...")
        r_oos = subprocess.run(
            [
                sys.executable, str(PROJ / "scripts" / "oos_validation.py"),
                "--cfg-baseline", str(base_yaml),
                "--cfg-candidate", str(cand_yaml),
                "--corr-variants", "--n-paths", "200",
                "--out", str(oos_out),
            ],
            cwd=str(PROJ), capture_output=True, text=True,
        )
        oos_data = json.loads(oos_out.read_text(encoding="utf-8")) if oos_out.exists() else {}
        oos_conc = oos_data.get("conclusion", "ERROR")
        log(f"  [{tr} OOS3] exit={r_oos.returncode}, conclusion={oos_conc}")
        for ck, cv in oos_data.get("channels", {}).items():
            log(f"    [{ck}] core_pass={cv.get('core_pass')} | v4.6={cv.get('baseline')} | cand={cv.get('candidate')}")

        r_ver = subprocess.run(
            [sys.executable, str(PROJ / "scripts" / "rebalance_live.py"), "--verify", "--config", str(cand_yaml)],
            cwd=str(PROJ), capture_output=True, text=True,
        )
        ver_ok = (r_ver.returncode == 0 and "通过" in r_ver.stdout)
        log(f"  [{tr} Verify] exit={r_ver.returncode}, ok={ver_ok}\n{r_ver.stdout.strip()}")

        cert[tr] = {
            "champion_name": ch["name"],
            "yaml_path": str(cand_yaml),
            "adv7": ch["adv7"],
            "oos3_conclusion": oos_conc,
            "oos3_channels": oos_data.get("channels", {}),
            "verify_ok": ver_ok,
            "verify_stdout": r_ver.stdout.strip(),
        }

    r_pt = subprocess.run(
        [str(PROJ / ".venv" / "bin" / "pytest"), "-q", "tests/test_v47_features.py", "tests/test_quant_audit_fixes.py"],
        cwd=str(PROJ), capture_output=True, text=True,
    )
    cert["pytest"] = {"exit_code": r_pt.returncode, "output": r_pt.stdout.strip()}
    log(f"[Pytest] exit={r_pt.returncode}: {r_pt.stdout.strip()}")
    (OUT_DIR / "phase4_final_certify.json").write_text(json.dumps(cert, indent=2, ensure_ascii=False), encoding="utf-8")

    # Step 5: 生成最终决战报告与交互式看板 + 若 GO 写入 strategy_v4_7_candidate.yaml
    verdict_str, any_go, winner = sd.build_report_and_dashboard(p1, p2_mock, p3, cert)
    if any_go and winner is not None:
        win_ch = champions[winner]
        win_nav = "data/experiments/v4_7_fullday/all_etfs_nav_6etf.csv" if winner == "A_6etf" else "data/all_etfs_nav_latest.csv"
        win_cfg = sd.apply_params(base, win_ch["params"])
        cand_final = PROJ / "config" / "experiments" / "strategy_v4_7_candidate.yaml"
        sd.save_cfg_yaml(
            base_yaml, win_cfg, cand_final, "4.7-go",
            f"GO 终极冠军 ({winner}: {win_ch['name']}) — T+1 10bp Sh={win_ch['sim']['daily_sharpe']:.4f}, 日频 MaxDD={win_ch['sim']['daily_max_drawdown']*100:.2f}%, 7-seed Adv PASS ({win_ch['adv7']['worst_maxdd']*100:.2f}%), 200-path OOS3 TRUE_ROBUST",
            win_nav,
        )
        log(f"已写入 GO 终极冠军配置至 {cand_final}")

    elapsed = (time.time() - t0) / 60.0
    log(f"=== Round 2 全部完成！耗时 {elapsed:.1f} min | 最终裁决: {verdict_str} ===")


if __name__ == "__main__":
    main()
