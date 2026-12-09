#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
统一入口周度刷新脚本（任务 #72）：数据更新 → 校验 → 看板生成 → git 提交推送，全链路无人值守。

供 hermes 定期外部触发（推荐周六，A股周五收盘数据已就绪）。

用法（hermes 调用）:
    /home/ubuntu/claw_etf_strategy/.venv/bin/python \\
        /home/ubuntu/claw_etf_strategy/scripts/weekly_refresh.py
    # 演练模式：全链路执行（含数据更新与看板生成），但最后只打印将提交的文件，
    # 不执行 git add/commit/push：
    ... scripts/weekly_refresh.py --dry-run

步骤链:
    1. 周频 NAV 更新（子进程调用 update_etf_data_tushare.py；增量截止日截断到最近
       完整 ISO 周，本周数据已最新则幂等跳过；更新后把软链接实体化为普通文件并
       清理临时产物，保持 git 干净）
    2. tushare_cache 日频 OHLC+amount 增量补齐（PVD 因子依赖 amount；追加写入，
       不重写既有行）
    3. 数据质量校验（NaN / 新增行收益率跳变 >20% / 日期合法性），失败即中止，
       不进入看板生成与提交
    4. 看板生成（gen_dashboard.py → 覆写 index.html + dashboard/data.json）
    5. git add 精确文件集（含 NAV / 日频缓存 / 看板 / national_team 两个产物）
       + commit + push（无实际变化跳过 commit；push 失败重试 1 次）
    6. 执行摘要（stdout）

退出码语义:
    0 = 成功（含"数据已最新、无变化"的幂等无操作）
    1 = 未预期异常
    2 = 数据更新失败（含 tushare token 失效 —— 明确报错退出，绝不静默用旧数据）
    3 = 已有实例在运行（锁 /tmp/claw_refresh.lock 存在且 < 2 小时）
    4 = 数据质量校验失败
    5 = 看板生成失败
    6 = git 失败（commit 成功但 push 失败时，提交保留在本地，下次运行自动补推）

日志: stdout 带时间戳（hermes 直接捕获），同时追加写 output/refresh_log_YYYYMMDD.log
（*.log 已被 .gitignore 覆盖）。
安全: TUSHARE_TOKEN 只从环境变量 / .env 读取，所有日志输出统一掩码，绝不打印明文。
失败容错: git add 只在全链路成功后进行，任何一步失败均不产生部分提交；数据文件如已
被修改，可手动 `git checkout -- data/ index.html dashboard/` 恢复。
调试钩子: CLAW_REFRESH_FORCE_UPDATE=1 跳过步骤 1 的幂等预检，强制运行更新子进程。
         CLAW_REFRESH_END_DATE=YYYYMMDD 显式指定增量截止日（步骤 1/2 共用），用于
         周五收盘后手动刷新——此时本 ISO 周交易日已全部结束，可安全纳入本周。
"""

import argparse
import os
import subprocess
import sys
import time
from datetime import datetime, timedelta
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from src.data_loader import _ETF_CACHE_CODE_MAP  # noqa: E402  ETF名 -> '513100SH'

DATA_DIR = ROOT / 'data'
NAV_FILE = DATA_DIR / 'all_etfs_nav_latest.csv'
CACHE_DIR = DATA_DIR / 'experiments' / 'tushare_cache'
DASHBOARD_CFG = ROOT / 'config' / 'strategy_v4_8.yaml'
LOCK_FILE = Path('/tmp/claw_refresh.lock')
LOCK_MAX_AGE_SEC = 2 * 3600
LOG_FILE = ROOT / 'output' / f"refresh_log_{datetime.now().strftime('%Y%m%d')}.log"

# 步骤 5 的精确提交文件集（目录路径覆盖其下 *.csv）
# national_team 两个产物由 gen_dashboard 每次重写, 不列入则每次刷新后都留脏。
# 刻意用显式文件而非目录 output/national_team: data/national_team/ 已被 .gitignore
# 整体忽略(份额明细敏感), 目录通配会在将来新增产物时静默提交未预期的文件。
DAILY_NAV_FILE = DATA_DIR / 'all_etfs_daily_nav.csv'
PREMIUM_513100_FILE = ROOT / 'data' / 'premium_513100SH.csv'

HYBRID_WEEKLY_FILE = DATA_DIR / 'hybrid_weekly_div10v23.csv'
HYBRID_DAILY_FILE = DATA_DIR / 'hybrid_daily_div10v23.csv'
DIV10_LIVE_JSON = DATA_DIR / 'div10_v23_live.json'

GIT_PATHS = [
    'data/all_etfs_nav_latest.csv',
    'data/all_etfs_daily_nav.csv',
    'data/hybrid_weekly_div10v23.csv',
    'data/hybrid_daily_div10v23.csv',
    'data/div10_v23_live.json',
    'data/premium_513100SH.csv',
    'data/experiments/tushare_cache',
    'index.html',
    'dashboard/data.json',
    'output/national_team/position_model.json',
    'output/national_team/weekly_report.md',
]

EXIT_OK = 0
EXIT_UNEXPECTED = 1
EXIT_DATA = 2
EXIT_LOCK = 3
EXIT_VALIDATE = 4
EXIT_DASHBOARD = 5
EXIT_GIT = 6

JUMP_THRESHOLD = 0.20   # 收益率异常跳变阈值（新增行/尾部行）
_TOKEN = ''             # 加载 .env 后填充，仅用于日志掩码


class StepError(Exception):
    """步骤失败：携带退出码与明确错误信息，中止后续步骤。"""

    def __init__(self, exit_code: int, msg: str):
        super().__init__(msg)
        self.exit_code = exit_code


# ---------- 日志（stdout + 文件，统一掩码 token） ----------
def _mask(text: str) -> str:
    if _TOKEN and _TOKEN in text:
        text = text.replace(_TOKEN, '***TOKEN***')
    return text


def log(msg: str):
    line = f"[{datetime.now().strftime('%Y-%m-%d %H:%M:%S')}] {_mask(str(msg))}"
    print(line, flush=True)
    try:
        LOG_FILE.parent.mkdir(parents=True, exist_ok=True)
        with open(LOG_FILE, 'a', encoding='utf-8') as f:
            f.write(line + '\n')
    except OSError:
        pass  # 日志文件写不进不影响主流程


def run_cmd(args, extra_env=None, echo=True, timeout=None):
    """运行子进程，合并 stdout/stderr，逐行掩码后转发到日志。"""
    env = dict(os.environ)
    if extra_env:
        env.update(extra_env)
    cp = subprocess.run(args, cwd=str(ROOT), env=env, timeout=timeout,
                        stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
    if echo and cp.stdout:
        for line in cp.stdout.rstrip('\n').split('\n'):
            log(f"    | {line}")
    return cp


# ---------- .env 与 tushare ----------
def load_env():
    """读取项目 .env（与 update_etf_data_tushare.py 同口径），环境变量优先。"""
    global _TOKEN
    env_file = ROOT / '.env'
    if env_file.exists():
        for line in env_file.read_text().splitlines():
            line = line.strip()
            if line and not line.startswith('#') and '=' in line:
                k, v = line.split('=', 1)
                os.environ.setdefault(k.strip(), v.strip())
    _TOKEN = os.environ.get('TUSHARE_TOKEN', '')


def init_tushare():
    if not os.environ.get('TUSHARE_TOKEN'):
        raise StepError(EXIT_DATA, '未在环境变量 / .env 中找到 TUSHARE_TOKEN，中止（不静默用旧数据）')
    import tushare as ts
    ts.set_token(os.environ['TUSHARE_TOKEN'])
    return ts.pro_api()


def fetch_fund_daily(pro, ts_code: str, start: str, end: str):
    """带 1 次重试的 fund_daily 增量拉取；频率超限等满窗口再试。"""
    last_err = None
    for attempt in (1, 2):
        try:
            df = pro.fund_daily(ts_code=ts_code, start_date=start, end_date=end)
            time.sleep(0.35)  # 频控间隔
            return df
        except Exception as e:  # noqa: BLE001
            last_err = e
            wait = 61.0 if '频率超限' in str(e) else 3.0
            log(f"    ⚠️ fund_daily({ts_code}) 第{attempt}次失败: {_mask(str(e))[:120]}，{wait:.0f}s 后重试")
            time.sleep(wait)
    raise StepError(EXIT_DATA, f'fund_daily({ts_code}) 拉取失败（已重试）: {_mask(str(last_err))[:160]}')


# ---------- 锁 ----------
def acquire_lock() -> bool:
    for _ in range(2):
        try:
            fd = os.open(LOCK_FILE, os.O_CREAT | os.O_EXCL | os.O_WRONLY)
            os.write(fd, f"{os.getpid()} {datetime.now().isoformat()}\n".encode())
            os.close(fd)
            return True
        except FileExistsError:
            try:
                age = time.time() - LOCK_FILE.stat().st_mtime
            except FileNotFoundError:
                continue  # 对方刚释放，重试创建
            if age < LOCK_MAX_AGE_SEC:
                return False
            log(f"⚠️ 发现陈旧锁（{age / 60:.0f} 分钟前），清除后接管")
            LOCK_FILE.unlink(missing_ok=True)
    return False


def release_lock():
    LOCK_FILE.unlink(missing_ok=True)


# ---------- 步骤实现 ----------
def end_cap() -> datetime:
    """增量截止日：周六/周日运行取当天（本周五数据已完结）；周一~周五运行
    截断到上个周日，只纳入已完整结束的 ISO 周，避免写入本周未完结快照。
    CLAW_REFRESH_END_DATE=YYYYMMDD 可显式覆盖（用于周五收盘后手动刷新，
    此时本 ISO 周交易日已全部结束）。"""
    override = os.environ.get('CLAW_REFRESH_END_DATE')
    if override:
        return datetime.strptime(override, '%Y%m%d')
    now = datetime.now()
    if now.weekday() >= 5:
        return now
    return now - timedelta(days=now.weekday() + 1)


def _same_or_newer_iso_week(d1: pd.Timestamp, d2: datetime) -> bool:
    a, b = d1.isocalendar(), d2.isocalendar()
    return (a[0], a[1]) >= (b[0], b[1])


def materialize_nav_symlink():
    """update 脚本会把 all_etfs_nav_latest.csv 换成指向带日期新文件的软链接。
    仓库里它是普通文件（带日期文件被 .gitignore 忽略），这里实体化并清理临时产物。"""
    if not NAV_FILE.is_symlink():
        return
    target = (DATA_DIR / os.readlink(NAV_FILE)).resolve()
    content = target.read_bytes()
    NAV_FILE.unlink()
    NAV_FILE.write_bytes(content)
    target.unlink(missing_ok=True)
    (DATA_DIR / '.last_backup_target').unlink(missing_ok=True)
    log(f"  软链接已实体化为普通文件（并清理 {target.name}）")


def step1_update_nav(force: bool):
    """返回 (prev_last_date, n_new_rows, detail)。"""
    if not NAV_FILE.exists():
        raise StepError(EXIT_DATA, f'生产 NAV 文件不存在: {NAV_FILE}')
    prev = pd.read_csv(NAV_FILE)
    prev_last = pd.to_datetime(prev['日期']).max()
    cap = end_cap()
    if _same_or_newer_iso_week(prev_last, cap) and not force:
        return prev_last, 0, f"幂等跳过: NAV 最新行 {prev_last:%Y-%m-%d} 已覆盖截止周（cap={cap:%Y-%m-%d}）"

    cp = run_cmd([sys.executable, str(ROOT / 'scripts' / 'update_etf_data_tushare.py')],
                 extra_env={'ETF_UPDATE_END_DATE': cap.strftime('%Y%m%d')})
    if cp.returncode != 0:
        raise StepError(EXIT_DATA,
                        f'NAV 更新子进程失败 (exit={cp.returncode})。常见原因: tushare token 失效 / '
                        f'接口无权限 / 网络异常。已中止，未使用旧数据继续。')
    materialize_nav_symlink()
    cur = pd.read_csv(NAV_FILE)
    n_new = len(cur) - len(prev)
    last = pd.to_datetime(cur['日期']).max()
    return prev_last, n_new, f"更新完成: 新增 {n_new} 行，最新 {last:%Y-%m-%d}"


def step2_update_cache():
    """5 只资产池 ETF 的 fund_daily 日频缓存增量补齐（追加写，不重写既有行）。
    返回 (added_dict, detail)。"""
    cap_str = end_cap().strftime('%Y%m%d')
    added = {}
    pro = None
    for name, tag in _ETF_CACHE_CODE_MAP.items():
        path = CACHE_DIR / f'fund_daily_{tag}.csv'
        if not path.exists():
            raise StepError(EXIT_DATA, f'缓存文件缺失: {path}，请先跑 scripts/_exp_fetch_premium_data.py 全量重建')
        df = pd.read_csv(path, dtype={'trade_date': str})
        last = str(df['trade_date'].max())
        start = (datetime.strptime(last, '%Y%m%d') + timedelta(days=1)).strftime('%Y%m%d')
        if start > cap_str:
            log(f"  {name}({tag}): 已最新（{last}），跳过")
            added[path.name] = 0
            continue
        if pro is None:
            pro = init_tushare()
        new = fetch_fund_daily(pro, f'{tag[:6]}.{tag[6:]}', start, cap_str)
        if new is None or len(new) == 0:
            log(f"  {name}({tag}): 区间 {start}~{cap_str} 无新交易日数据")
            added[path.name] = 0
            continue
        new['trade_date'] = new['trade_date'].astype(str)
        new = new[new['trade_date'] > last].sort_values('trade_date')
        new = new.reindex(columns=list(df.columns))  # 与既有文件严格同列序
        if len(new) == 0:
            added[path.name] = 0
            continue
        with open(path, 'a', encoding='utf-8') as f:
            new.to_csv(f, header=False, index=False)
        added[path.name] = len(new)
        log(f"  {name}({tag}): 追加 {len(new)} 行 → {new['trade_date'].max()}")
    total = sum(added.values())
    return added, f"共追加 {total} 行（{sum(1 for v in added.values() if v > 0)}/{len(added)} 个文件有增量）"




def step2b_update_daily_nav():
    """增量补齐 data/all_etfs_daily_nav.csv（复权日频净值，供日粒度 MaxDD 计算）。"""
    if not DAILY_NAV_FILE.exists():
        return 0, '日频复权文件不存在，跳过'
    old = pd.read_csv(DAILY_NAV_FILE, index_col=0, parse_dates=True)
    last_dt = old.index.max()
    cap_dt = end_cap()
    if last_dt.date() >= cap_dt.date():
        return 0, f'日频复权净值已最新（{last_dt:%Y-%m-%d}），跳过'
    pro = init_tushare()
    start_str = (last_dt - timedelta(days=10)).strftime('%Y%m%d')
    cap_str = cap_dt.strftime('%Y%m%d')
    new_cols = {}
    for name, tag in _ETF_CACHE_CODE_MAP.items():
        ts_code = f'{tag[:6]}.{tag[6:]}'
        fd = pro.fund_daily(ts_code=ts_code, start_date=start_str, end_date=cap_str)
        fa = pro.fund_adj(ts_code=ts_code, start_date=start_str, end_date=cap_str)
        if fd is None or len(fd) == 0 or fa is None or len(fa) == 0:
            raise StepError(EXIT_DATA, f'日频复权更新失败: {name}({ts_code}) 缺少 fund_daily/fund_adj')
        m = pd.merge(fd[['trade_date', 'close']], fa[['trade_date', 'adj_factor']], on='trade_date', how='left')
        m = m.sort_values('trade_date')
        m['adj_factor'] = m['adj_factor'].ffill().bfill()
        m['date'] = pd.to_datetime(m['trade_date'], format='%Y%m%d')
        m = m.set_index('date')
        adj_s = m['close'] * m['adj_factor']
        anchor_adj = adj_s.loc[:last_dt].iloc[-1]
        ratio = float(old.loc[last_dt, name]) / float(anchor_adj)
        new_cols[name] = adj_s.loc[adj_s.index > last_dt] * ratio
    inc = pd.DataFrame(new_cols).sort_index()
    if inc.empty:
        return 0, '日频复权净值无新增交易日'
    combined = pd.concat([old, inc]).sort_index()
    combined = combined[~combined.index.duplicated(keep='last')].ffill()
    combined.to_csv(DAILY_NAV_FILE)
    return len(inc), f'日频复权净值追加 {len(inc)} 天 → {combined.index.max():%Y-%m-%d}'




def step2c_update_513100_premium():
    """增量补齐 data/premium_513100SH.csv（513100 QDII 溢价率，供 v4.7/v4.8 阶梯溢价减仓使用）。"""
    if not PREMIUM_513100_FILE.exists():
        return 0, '513100 溢价文件不存在，跳过'
    old = pd.read_csv(PREMIUM_513100_FILE)
    old['date'] = pd.to_datetime(old['date']).dt.strftime('%Y-%m-%d')
    last_dt = pd.to_datetime(old['date'].max())
    cap_dt = end_cap()
    if last_dt.date() >= cap_dt.date():
        return 0, f'513100 溢价已最新（{last_dt:%Y-%m-%d}），跳过'
    pro = init_tushare()
    start_str = (last_dt - timedelta(days=10)).strftime('%Y%m%d')
    cap_str = cap_dt.strftime('%Y%m%d')
    fd = pro.fund_daily(ts_code='513100.SH', start_date=start_str, end_date=cap_str, fields='trade_date,close')
    fn = pro.fund_nav(ts_code='513100.SH', start_date=start_str, end_date=cap_str)
    if fd is None or len(fd) == 0 or fn is None or len(fn) == 0:
        return 0, '513100 溢价增量拉取无新数据（可能最新官方净值尚未披露）'
    fn = fn.rename(columns={'nav_date': 'trade_date'})[['trade_date', 'unit_nav']].dropna()
    m = pd.merge(fd[['trade_date', 'close']], fn, on='trade_date', how='inner').sort_values('trade_date')
    if m.empty:
        return 0, '513100 溢价无新增对齐日'
    m['date'] = pd.to_datetime(m['trade_date'], format='%Y%m%d').dt.strftime('%Y-%m-%d')
    m['premium'] = m['close'] / m['unit_nav'] - 1.0
    m_new = m[['date', 'close', 'unit_nav', 'premium']]
    prev_len = len(old)
    comb = pd.concat([old, m_new], ignore_index=True).drop_duplicates('date', keep='last').sort_values('date')
    comb.to_csv(PREMIUM_513100_FILE, index=False)
    added = len(comb) - prev_len
    return added, f"513100 溢价追加 {added} 天 → {comb['date'].iloc[-1]} (最新溢价 {comb['premium'].iloc[-1]*100:+.2f}%)"


def _fetch_div10_basket_incremental(
    pro, live_info: dict, last_dt: pd.Timestamp, target_dates: pd.DatetimeIndex
) -> tuple[pd.Series, dict[str, float]]:
    """通过 Tushare daily + adj_factor 增量计算当前实盘持仓 Div10 v2.3 篮子日收益率（买持漂移权重）。
    P0-2 校验规则：
      1. 在完整回看窗口先 ffill 再切片 [>=last_dt]，彻底消除个股在 last_dt 当天停牌引发的 NaN 崩溃；
      2. 强制校检至少 80% 活跃持仓在 new_dates.max() 拥有最新 Tushare 行情，杜绝 Tushare 延迟时静默 ffill 0%；
      3. 直接返回最新收盘价供 live JSON 同步，消除二次重复拉取与静默异常吞没。"""
    new_dates = target_dates[target_dates > last_dt]
    if len(new_dates) == 0:
        return pd.Series(dtype=float), {}
    cash_daily = (1.0 + 0.022) ** (1.0 / 252.0) - 1.0
    picks = live_info.get('picks') or []
    cash_park_frac = float(live_info.get('cash_park_pct', 0.0)) / 100.0
    if not picks:
        return pd.Series(cash_daily, index=new_dates, dtype=float), {}

    start_str = (last_dt - timedelta(days=35)).strftime('%Y%m%d')
    end_str = new_dates.max().strftime('%Y%m%d')
    w_init = {}
    has_drifted = any(pk.get('drifted_weight_pct') is not None for pk in picks)
    eq_frac = max(0.0, 1.0 - cash_park_frac)
    for pk in picks:
        raw_w = pk.get('drifted_weight_pct') if has_drifted else pk.get('target_weight_pct')
        w_init[pk['ts_code']] = (float(raw_w) / 100.0) if raw_w is not None else (eq_frac / len(picks))

    stock_rets = {}
    latest_closes = {}
    fresh_hits = 0
    for code in w_init:
        last_err = None
        fd = fa = None
        for attempt in (1, 2):
            try:
                fd = pro.daily(ts_code=code, start_date=start_str, end_date=end_str, fields='trade_date,close')
                time.sleep(0.25)
                fa = pro.adj_factor(ts_code=code, start_date=start_str, end_date=end_str, fields='trade_date,adj_factor')
                time.sleep(0.25)
                break
            except Exception as e:  # noqa: BLE001
                last_err = e
                time.sleep(61.0 if '频率超限' in str(e) else 3.0)
        if fd is None or fd.empty or fa is None or fa.empty:
            raise StepError(EXIT_DATA, f'Div10 实盘篮子增量拉取失败({code}): {_mask(str(last_err))[:120]}')
        m = pd.merge(fd, fa, on='trade_date', how='left').sort_values('trade_date')
        m['adj_factor'] = m['adj_factor'].ffill().bfill()
        m['dt'] = pd.to_datetime(m['trade_date'], format='%Y%m%d')
        if m['dt'].max() >= new_dates.max():
            fresh_hits += 1
        latest_closes[code] = round(float(m.iloc[-1]['close']), 2)
        adj_px = (m.set_index('dt')['close'].astype(float) * m.set_index('dt')['adj_factor'].astype(float)).sort_index()
        # 先在完整并集索引上 ffill（覆盖 last_dt 停牌场景），再截取 >= last_dt
        full_idx = adj_px.index.union(target_dates[target_dates >= last_dt]).sort_values()
        aligned = adj_px.reindex(full_idx).ffill().reindex(target_dates[target_dates >= last_dt])
        if aligned.isna().any():
            raise StepError(EXIT_DATA, f'Div10 实盘篮子 {code} 在 {last_dt:%Y-%m-%d} 起无历史可衔接价格')
        stock_rets[code] = aligned.pct_change().reindex(new_dates).fillna(0.0)

    min_fresh = max(1, int(len(w_init) * 0.8))
    if fresh_hits < min_fresh:
        raise StepError(
            EXIT_DATA,
            f'Div10 实盘行情滞后：仅 {fresh_hits}/{len(w_init)} 只持仓更新至 {new_dates.max():%Y-%m-%d}，拒绝静默 ffill！'
        )

    # 买持漂移权重逐日计算组合收益率（与 scripts/build_div10_v23_hybrid.py 同口径，跨周持久化漂移权重）
    cur_w = dict(w_init)
    if has_drifted and live_info.get('drifted_cash_pct') is not None:
        cur_cash = max(0.0, float(live_info['drifted_cash_pct']) / 100.0)
    else:
        cur_cash = max(0.0, 1.0 - sum(cur_w.values()))
    w_tot = sum(cur_w.values()) + cur_cash
    if w_tot > 0 and abs(w_tot - 1.0) > 1e-6:
        cur_w = {c: v / w_tot for c, v in cur_w.items()}
        cur_cash = cur_cash / w_tot
    port_rets = []
    for dt_i in new_dates:
        r_day = cur_cash * cash_daily
        new_w = {}
        for code, w in cur_w.items():
            rv = float(stock_rets[code].loc[dt_i])
            r_day += w * rv
            new_w[code] = w * (1.0 + rv)
        new_cash = cur_cash * (1.0 + cash_daily)
        denom = 1.0 + r_day
        if denom > 0:
            cur_w = {c: v / denom for c, v in new_w.items()}
            cur_cash = new_cash / denom
        port_rets.append(r_day)
    # 回写漂移后权重至内存 live_info（由调用方落盘，保持跨周真实买持漂移）
    for pk in picks:
        if pk['ts_code'] in cur_w:
            pk['drifted_weight_pct'] = round(cur_w[pk['ts_code']] * 100.0, 4)
    live_info['drifted_cash_pct'] = round(cur_cash * 100.0, 4)
    return pd.Series(port_rets, index=new_dates, dtype=float), latest_closes


def _is_semiannual_rebal_due(latest_dt: pd.Timestamp, rebal_as_of: str) -> bool:
    """判断是否进入 4 月底 / 10 月底半年度换股窗口（含节假日提前收盘与 5/11 月补跑），且本期尚未完成换股。
    仅比对 rebal_as_of（上次实际换股日），绝不与每周行情更新日 price_as_of 混用。"""
    rebal_s = str(rebal_as_of or '').strip()
    if latest_dt.month in (4, 10) and latest_dt.day >= 24:
        cutoff = f'{latest_dt.year}{latest_dt.month:02d}24'
        return not (len(rebal_s) == 8 and rebal_s >= cutoff)
    if latest_dt.month in (5, 11):
        prev_m = latest_dt.month - 1
        cutoff = f'{latest_dt.year}{prev_m:02d}24'
        return not (len(rebal_s) == 8 and rebal_s >= cutoff)
    return False


def step2d_sync_hybrid_div10():
    """同步 v4.8 混合净值文件 (hybrid_weekly_div10v23.csv & hybrid_daily_div10v23.csv)。
    P0-1 / P0-2 校验规则：
      1. 先用旧持仓篮子通过 Tushare 实时前复权收益完成过去一周日/周净值续链（零前视、拒静默 ffill）；
      2. 周频续链前强制校验日频末行已覆盖周频新日期；
      3. 仅在完成本周净值计算后，若显式开启 CLAW_REFRESH_DIV10_REBAL=1 或命中 4/10 月末换股窗口，
         校验 raw parquet 新鲜度（≤10天）并传入当前 --holdings 保留 Top-20 缓冲后执行半年换股。"""
    import json as _json
    if not HYBRID_WEEKLY_FILE.exists() or not HYBRID_DAILY_FILE.exists() or not NAV_FILE.exists() or not DAILY_NAV_FILE.exists():
        raise StepError(EXIT_DATA, 'v4.8 混合净值或基础 NAV 文件缺失，中止同步')
    raw_w = pd.read_csv(NAV_FILE, parse_dates=['日期']).set_index('日期').sort_index()
    old_hw = pd.read_csv(HYBRID_WEEKLY_FILE, parse_dates=['日期']).set_index('日期').sort_index()
    raw_d = pd.read_csv(DAILY_NAV_FILE)
    dcol = raw_d.columns[0]
    raw_d[dcol] = pd.to_datetime(raw_d[dcol])
    raw_d = raw_d.set_index(dcol).sort_index()
    old_hd = pd.read_csv(HYBRID_DAILY_FILE)
    hd_col = old_hd.columns[0]
    old_hd[hd_col] = pd.to_datetime(old_hd[hd_col])
    old_hd = old_hd.set_index(hd_col).sort_index()

    last_hd = old_hd.index.max()
    last_hw = old_hw.index.max()
    need_daily_inc = raw_d.index.max() > last_hd
    need_weekly_inc = raw_w.index.max() > last_hw

    if not DIV10_LIVE_JSON.exists():
        raise StepError(EXIT_DATA, f'缺少实盘持仓清单 {DIV10_LIVE_JSON}，无法增量计算 Div10 篮子净值')
    live_info = _json.loads(DIV10_LIVE_JSON.read_text(encoding='utf-8'))

    added_w = 0
    if need_daily_inc or need_weekly_inc:
        d_hyb = raw_d.copy()
        common_d = old_hd.index.intersection(d_hyb.index)
        d_hyb.loc[common_d, '红利低波ETF'] = old_hd.loc[common_d, '红利低波ETF']
        if need_daily_inc:
            pro = init_tushare()
            inc_rets, latest_closes = _fetch_div10_basket_incremental(pro, live_info, last_hd, d_hyb.index)
            cur_val = float(old_hd.loc[last_hd, '红利低波ETF'])
            for dt_i, r_i in inc_rets.items():
                cur_val *= (1.0 + float(r_i))
                d_hyb.loc[dt_i, '红利低波ETF'] = cur_val
            for pk in (live_info.get('picks') or []):
                if pk['ts_code'] in latest_closes:
                    pk['close'] = latest_closes[pk['ts_code']]
            prev_rebal_as_of = str(live_info.get('rebal_as_of') or live_info.get('as_of') or '')
            if not live_info.get('rebal_as_of') and prev_rebal_as_of:
                live_info['rebal_as_of'] = prev_rebal_as_of
            new_px_dt = d_hyb.index.max().strftime('%Y%m%d')
            live_info['price_as_of'] = new_px_dt
            live_info['as_of'] = new_px_dt
            DIV10_LIVE_JSON.write_text(_json.dumps(live_info, ensure_ascii=False, indent=2), encoding='utf-8')

        dt_days = (d_hyb.index - d_hyb.index[0]).days.to_numpy(dtype=float)
        d_hyb['货基ETF'] = (1.0 + 0.022) ** (dt_days / 365.25)
        d_hyb.index.name = hd_col
        d_hyb.reset_index().to_csv(HYBRID_DAILY_FILE, index=False)

        w_hyb = raw_w.copy()
        common_w = old_hw.index.intersection(w_hyb.index)
        w_hyb.loc[common_w, '红利低波ETF'] = old_hw.loc[common_w, '红利低波ETF']
        new_w_idx = w_hyb.index[w_hyb.index > last_hw]
        if len(new_w_idx) > 0:
            if d_hyb.index.max() < new_w_idx.max():
                raise StepError(
                    EXIT_DATA,
                    f'v4.8 日频混合净值({d_hyb.index.max():%Y-%m-%d}) 落后于周频新日期({new_w_idx.max():%Y-%m-%d})，拒绝静默 ffill！'
                )
            anchor_d = float(d_hyb['红利低波ETF'].reindex([last_hw], method='ffill').iloc[0])
            anchor_w = float(old_hw.loc[last_hw, '红利低波ETF'])
            ratio = anchor_w / anchor_d
            for dt_w in new_w_idx:
                val_d = float(d_hyb['红利低波ETF'].reindex([dt_w], method='ffill').iloc[0])
                w_hyb.loc[dt_w, '红利低波ETF'] = val_d * ratio
        added_w = len(new_w_idx)
        w_hyb.reset_index().to_csv(HYBRID_WEEKLY_FILE, index=False)

    # 半年度换股（严格安排在本周旧篮子净值结算之后，杜绝前视！且只比对 rebal_as_of 防止被每周刷新误覆盖）
    rebal_as_of = str(live_info.get('rebal_as_of') or live_info.get('as_of') or '')
    want_rebal = (
        os.environ.get('CLAW_REFRESH_DIV10_REBAL') == '1'
        or _is_semiannual_rebal_due(raw_d.index.max(), rebal_as_of)
    )
    rebal_note = ''
    if want_rebal:
        _div10_cli = ROOT / 'scripts' / 'run_div10_etf.py'
        _div10_py = Path('/home/ubuntu/ashare_qdlv20/.venv/bin/python')
        _pit_dl = Path('/home/ubuntu/ashare_qdlv20/scripts/download_pit_data.py')
        _raw_daily_pq = Path('/home/ubuntu/ashare_qdlv20/data/raw/daily.parquet')
        if not (_div10_cli.exists() and _div10_py.exists() and _raw_daily_pq.exists()):
            raise StepError(EXIT_DATA, 'Div10 v2.3 半年换股依赖脚本或原始 parquet 缺失')

        def _get_pq_max() -> str:
            _c = run_cmd([
                str(_div10_py), '-c',
                'import pyarrow.parquet as pq; print(str(pq.read_table("/home/ubuntu/ashare_qdlv20/data/raw/daily.parquet", columns=["trade_date"]).to_pandas()["trade_date"].astype(str).max()))'
            ], echo=False, timeout=60)
            return (_c.stdout or '').strip().splitlines()[-1] if _c.returncode == 0 and _c.stdout else ''

        pq_max = _get_pq_max()
        is_stale = (len(pq_max) != 8) or ((raw_d.index.max() - pd.to_datetime(pq_max, format='%Y%m%d')).days > 10)
        if is_stale and _pit_dl.exists():
            log(f'  [Step 2d] 原始 PIT 库仅至 {pq_max}，自动触发 download_pit_data.py 补全后执行半年换股...')
            dl_cp = run_cmd([str(_div10_py), str(_pit_dl)], timeout=2400)
            if dl_cp.returncode != 0:
                raise StepError(EXIT_DATA, f'自动更新全市场 PIT 库失败 (exit={dl_cp.returncode})，拦截半年换股')
            pq_max = _get_pq_max()
            is_stale = (len(pq_max) != 8) or ((raw_d.index.max() - pd.to_datetime(pq_max, format='%Y%m%d')).days > 10)
        if is_stale:
            raise StepError(
                EXIT_DATA,
                f'Div10 半年换股拦截：ashare_qdlv20/data/raw/daily.parquet 仅更新至 {pq_max}，落后于 {raw_d.index.max():%Y-%m-%d} > 10 天！'
            )
        cur_codes = ','.join(pk['ts_code'] for pk in (live_info.get('picks') or []))
        cmd = [str(_div10_py), str(_div10_cli), '--capital', '320000', '--holdings', cur_codes, '--export-json', str(DIV10_LIVE_JSON)]
        cp = run_cmd(cmd, timeout=180)
        if cp.returncode != 0:
            raise StepError(EXIT_DATA, f'Div10 v2.3 半年换股脚本失败 (exit={cp.returncode})')
        rebal_note = ' + 已完成半年度换股(保留Top-20缓冲)'

    if not need_daily_inc and not need_weekly_inc and not want_rebal:
        return 0, f'v4.8 混合净值已最新（周={last_hw:%Y-%m-%d}, 日={last_hd:%Y-%m-%d}），跳过'
    return added_w, f'v4.8 混合净值实时续链至 {raw_w.index.max():%Y-%m-%d} (新增 {added_w} 周, 日频至 {raw_d.index.max():%Y-%m-%d}){rebal_note}'


def _step2_5_national_team_share() -> str:
    """Soft failure 调用份额追踪采集脚本（增量模式）。失败仅警告，不阻塞主管线。"""
    script = ROOT / 'scripts' / 'fetch_national_team_share.py'
    if not script.exists():
        return '份额追踪脚本不存在，跳过'
    try:
        cp = run_cmd([sys.executable, str(script)], timeout=1800)
        if cp.returncode != 0:
            return f'份额追踪脚本返回非零 (exit={cp.returncode})，已跳过（soft failure）'
        # 提取统计行
        for line in (cp.stdout or '').splitlines():
            if '采集统计' in line:
                return line.strip()
        return '份额追踪完成'
    except Exception as e:
        return f'份额追踪失败: {str(e)[:80]}（soft failure，不阻塞）'


def step3_validate(prev_nav_last: pd.Timestamp, cache_added: dict):
    """新数据基本合理性：NaN / 日期合法性 / 新增+尾部行收益率跳变。失败列出全部问题后中止。"""
    problems = []
    today = pd.Timestamp.now().normalize()

    # --- NAV 周频文件 ---
    nav = pd.read_csv(NAV_FILE)
    dates = pd.to_datetime(nav['日期'], errors='coerce')
    if dates.isna().any():
        problems.append('NAV: 存在无法解析的日期')
    else:
        if not dates.is_monotonic_increasing:
            problems.append('NAV: 日期非单调递增')
        if dates.duplicated().any():
            problems.append(f'NAV: 日期重复 {dates[dates.duplicated()].dt.strftime("%Y-%m-%d").tolist()}')
        if dates.max() > today:
            problems.append(f'NAV: 末行日期在未来 {dates.max():%Y-%m-%d}')
    if nav.isnull().any().any():
        bad = nav.columns[nav.isnull().any()].tolist()
        problems.append(f'NAV: 存在 NaN，列 {bad}')
    etf_cols = [c for c in nav.columns if c != '日期']
    n_new = int((dates > prev_nav_last).sum()) if not dates.isna().any() else 0
    tail_n = max(n_new + 1, 6)  # 新增行 + 至少覆盖尾部 5 个周收益
    rets = nav[etf_cols].tail(tail_n).pct_change().abs()
    jumps = rets[rets > JUMP_THRESHOLD].stack()
    for (idx, col), v in jumps.items():
        problems.append(f'NAV: {col} 在 {nav["日期"].iloc[idx]} 周收益跳变 {v * 100:.1f}% > {JUMP_THRESHOLD * 100:.0f}%')

    # --- 日频缓存 ---
    for name, tag in _ETF_CACHE_CODE_MAP.items():
        fname = f'fund_daily_{tag}.csv'
        df = pd.read_csv(CACHE_DIR / fname, dtype={'trade_date': str})
        d = pd.to_datetime(df['trade_date'], format='%Y%m%d', errors='coerce')
        if d.isna().any():
            problems.append(f'{fname}: 存在无法解析的 trade_date')
            continue
        if not d.is_monotonic_increasing or d.duplicated().any():
            problems.append(f'{fname}: trade_date 非单调递增或重复')
        if d.max() > today:
            problems.append(f'{fname}: 末行日期在未来 {d.max():%Y-%m-%d}')
        tail_k = max(cache_added.get(fname, 0) + 1, 6)
        tail = df.tail(tail_k)
        if tail[['close', 'amount']].isnull().any().any():
            problems.append(f'{fname}: 尾部 {tail_k} 行 close/amount 存在 NaN')
        if (tail['close'] <= 0).any() or (tail['amount'] < 0).any():
            problems.append(f'{fname}: 尾部行 close<=0 或 amount<0')
        cjump = tail['close'].pct_change().abs()
        if (cjump > JUMP_THRESHOLD).any():
            bad_dt = tail.loc[cjump.idxmax(), 'trade_date']
            problems.append(f'{fname}: {bad_dt} 日收益跳变 {cjump.max() * 100:.1f}% > {JUMP_THRESHOLD * 100:.0f}%')

    # --- v4.8 混合周频文件校验 + 防静默平线检测 (P0-1) ---
    if HYBRID_WEEKLY_FILE.exists():
        import json as _json
        hnav = pd.read_csv(HYBRID_WEEKLY_FILE)
        hdates = pd.to_datetime(hnav['日期'], errors='coerce')
        if hdates.isna().any() or not hdates.is_monotonic_increasing or hdates.duplicated().any():
            problems.append('HYBRID_WEEKLY: 日期非法/非递增/重复')
        if hnav.isnull().any().any():
            problems.append(f'HYBRID_WEEKLY: 存在 NaN 列 {hnav.columns[hnav.isnull().any()].tolist()}')
        if not dates.isna().any() and not hdates.isna().any() and hdates.max() < dates.max():
            problems.append(f'HYBRID_WEEKLY: 末行日期 {hdates.max():%Y-%m-%d} 落后于 NAV {dates.max():%Y-%m-%d}')
        if '红利低波ETF' in hnav.columns and len(hnav) >= 5:
            h_tail_r = hnav['红利低波ETF'].tail(tail_n).pct_change().dropna()
            if (h_tail_r.abs() > JUMP_THRESHOLD).any():
                problems.append(f'HYBRID_WEEKLY: 红利低波ETF 尾部出现 >{JUMP_THRESHOLD*100:.0f}% 异常跳变')
            # 防静默 ffill 平线：当实盘持有 >0 只股票时，连续 4 周收益不得全部为 0
            picked_cnt = 1
            if DIV10_LIVE_JSON.exists():
                try:
                    picked_cnt = int(_json.loads(DIV10_LIVE_JSON.read_text(encoding='utf-8')).get('picked_count', 1))
                except Exception:
                    picked_cnt = 1
            recent_2w = hnav['红利低波ETF'].tail(3).pct_change().dropna().abs()
            if picked_cnt > 0 and len(recent_2w) >= 2 and recent_2w.max() < 1e-8:
                problems.append('HYBRID_WEEKLY: 红利低波ETF 连续 2 周零波动（疑似 Div10 行情断更静默 ffill！）')
            if picked_cnt > 0 and n_new > 0 and abs(float(hnav['红利低波ETF'].iloc[-1] / hnav['红利低波ETF'].iloc[-2] - 1.0)) < 1e-8:
                problems.append('HYBRID_WEEKLY: 新增周 红利低波ETF 收益严格为 0.00%（疑似静默 ffill！）')

    if problems:
        for p in problems:
            log(f"  ❌ {p}")
        raise StepError(EXIT_VALIDATE, f'数据质量校验失败（{len(problems)} 项），已中止，不进入看板生成与提交')
    return f"通过（NAV {len(nav)} 行含新增 {n_new} 行；5 个日频缓存 + v4.8 混合净值防平线检查通过）"


def step4_dashboard():
    if not DASHBOARD_CFG.exists():
        raise StepError(EXIT_DASHBOARD, f'看板依赖的配置不存在: {DASHBOARD_CFG}')
    cp = run_cmd([sys.executable, str(ROOT / 'scripts' / 'gen_dashboard.py')])
    if cp.returncode != 0:
        raise StepError(EXIT_DASHBOARD, f'gen_dashboard.py 失败 (exit={cp.returncode})')
    return '看板已生成（index.html + dashboard/data.json）'


def step4_5_check_dashboard():
    """看板门禁校验（17 项自动检查），不通过则中止提交。"""
    cp = run_cmd([sys.executable, str(ROOT / 'scripts' / 'check_dashboard.py')])
    if cp.returncode != 0:
        raise StepError(EXIT_DASHBOARD, '看板门禁校验未通过，中止提交（详见上方 [FAIL] 输出）')
    return '看板门禁 17 项全部通过'


def step5_git(dry_run: bool):
    cp = run_cmd(['git', 'status', '--porcelain', '--'] + GIT_PATHS, echo=False)
    if cp.returncode != 0:
        raise StepError(EXIT_GIT, 'git status 失败')
    changes = [l for l in cp.stdout.splitlines() if l.strip()]
    if not changes:
        return '目标文件集无实际变化，跳过 commit/push（幂等）'

    msg = f"chore: weekly refresh {datetime.now().strftime('%Y-%m-%d')}"
    log(f"  变更文件 {len(changes)} 个:")
    for line in changes:
        log(f"    {line}")
    if dry_run:
        return f'[dry-run] 将 add 上述 {len(changes)} 个文件并 commit "{msg}" + push，本次未执行'

    if run_cmd(['git', 'add', '--'] + GIT_PATHS).returncode != 0:
        raise StepError(EXIT_GIT, 'git add 失败')
    if run_cmd(['git', 'commit', '-m', msg]).returncode != 0:
        raise StepError(EXIT_GIT, 'git commit 失败')
    for attempt in (1, 2):
        if run_cmd(['git', 'push', 'origin', 'HEAD']).returncode == 0:
            return f'已 commit + push："{msg}"（{len(changes)} 个文件）'
        if attempt == 1:
            log('  ⚠️ push 失败，15s 后重试 1 次')
            time.sleep(15)
    raise StepError(EXIT_GIT, f'push 失败（已重试 1 次）。commit "{msg}" 已保留在本地，'
                              f'网络恢复后手动 push 或等待下次运行自动补推')


# ---------- 主流程 ----------
def main() -> int:
    ap = argparse.ArgumentParser(description='周度全链路刷新（数据→校验→看板→git）')
    ap.add_argument('--dry-run', action='store_true',
                    help='全链路执行但不 git add/commit/push，只打印将提交的文件')
    args = ap.parse_args()

    load_env()

    if not acquire_lock():
        log(f'❌ 另一实例正在运行（{LOCK_FILE} 存在且未过期），退出。exit={EXIT_LOCK}')
        return EXIT_LOCK

    results = []  # (步骤名, 结果描述)
    code = EXIT_OK
    try:
        log('=' * 62)
        log(f"周度刷新开始 {'[dry-run]' if args.dry_run else ''} （项目: {ROOT}）")
        log('=' * 62)

        force = os.environ.get('CLAW_REFRESH_FORCE_UPDATE') == '1'
        log('Step 1/6: 周频 NAV 数据更新')
        prev_last, n_new, detail = step1_update_nav(force)
        results.append(('1 NAV更新', detail)); log(f"  ✅ {detail}")

        log('Step 2/6: tushare_cache 日频增量补齐')
        cache_added, detail = step2_update_cache()
        results.append(('2 缓存增量', detail)); log(f"  ✅ {detail}")

        _, _msg2b = step2b_update_daily_nav()
        log(f'  [Step 2b] {_msg2b}')
        _, _msg2c = step2c_update_513100_premium()
        log(f'  [Step 2c] {_msg2c}')
        _, _msg2d = step2d_sync_hybrid_div10()
        log(f'  [Step 2d] {_msg2d}')

        log('Step 2.5/6: 主力ETF份额追踪增量更新 (soft)')
        detail = _step2_5_national_team_share()
        results.append(('2.5 份额追踪', detail)); log(f"  {'✅' if '失败' not in detail else '⚠️'} {detail}")

        log('Step 3/6: 数据质量校验')
        detail = step3_validate(prev_last, cache_added)
        results.append(('3 数据校验', detail)); log(f"  ✅ {detail}")

        log('Step 4/6: 看板生成')
        detail = step4_dashboard()
        results.append(('4 看板生成', detail)); log(f"  ✅ {detail}")

        log('Step 5/6: 看板门禁校验')
        detail = step4_5_check_dashboard()
        results.append(('5 看板门禁', detail)); log(f"  ✅ {detail}")

        log('Step 6/6: git 提交与推送')
        detail = step5_git(args.dry_run)
        results.append(('5 git提交', detail)); log(f"  ✅ {detail}")

    except StepError as e:
        code = e.exit_code
        results.append(('中止', str(e)))
        log(f"❌ {e}")
    except Exception as e:  # noqa: BLE001
        code = EXIT_UNEXPECTED
        results.append(('中止', f'未预期异常: {e}'))
        import traceback
        log(f"❌ 未预期异常: {_mask(traceback.format_exc())}")
    finally:
        release_lock()

    log('-' * 62)
    log('执行摘要:')
    for step, detail in results:
        log(f"  [{step}] {detail}")
    log(f"{'✅ 全链路成功' if code == EXIT_OK else f'❌ 刷新失败'}，退出码 {code}")
    return code


if __name__ == '__main__':
    sys.exit(main())
