#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
静态交互看板生成器（零外部 CDN 依赖，毫秒级加载）
读取 data/*.csv，计算「1 主灯 + 3 副灯 + 五层配额总览 + 波动减速阀」实时信号与 12.5 年全收益因果回测，
生成：
  - public/index.html   : 手机/桌面自适应单文件看板（内嵌原生 HTML5 Canvas 交互图表，零外部依赖）
  - public/signals.json : 结构化最新信号快照（便于扩展飞书/微信推送）
"""
import json
import pathlib
from datetime import datetime, timedelta
import numpy as np
import pandas as pd

ROOT = pathlib.Path(__file__).resolve().parent.parent
DATA_DIR = ROOT / "data"
PUBLIC_DIR = ROOT / "public"
PUBLIC_DIR.mkdir(parents=True, exist_ok=True)
LIGHT_HISTORY_DAYS = 30  # signals.json 里逐日灯色的天数（飞书变灯提醒据此判断“上次提醒之后”的切换）


def _read_csv(code: str) -> pd.DataFrame:
    p = DATA_DIR / f"{code}.csv"
    if not p.exists():
        raise FileNotFoundError(f"缺少数据文件: {p}")
    df = pd.read_csv(p)
    df["date"] = pd.to_datetime(df["date"])
    df["close"] = pd.to_numeric(df["close"], errors="coerce")
    df = df.dropna(subset=["date", "close"]).drop_duplicates("date").sort_values("date").reset_index(drop=True)
    return df


def _round_list(series: pd.Series, digits: int = 2):
    out = []
    for v in series:
        if pd.isna(v) or not np.isfinite(v):
            out.append(None)
        else:
            out.append(round(float(v), digits))
    return out


def _calc_metrics(nav: pd.Series, dates: pd.Series, rf: float = 0.025, cash_ratio=None):
    arr = nav.values.astype(float)
    years = (dates.iloc[-1] - dates.iloc[0]).days / 365.25
    total_ret = (arr[-1] / arr[0] - 1.0) * 100.0
    cagr = ((arr[-1] / arr[0]) ** (1.0 / max(years, 0.1)) - 1.0) * 100.0
    peak = np.maximum.accumulate(arr)
    dd = (arr / peak - 1.0) * 100.0
    mdd = float(dd.min())
    rets = pd.Series(arr).pct_change().dropna()
    ann_vol = float(rets.std() * np.sqrt(244.0) * 100.0)
    sharpe = (cagr - rf * 100.0) / ann_vol if ann_vol > 1e-6 else 0.0
    calmar = cagr / abs(mdd) if abs(mdd) > 1e-6 else 0.0
    return {
        "total_ret": round(total_ret, 1),
        "cagr": round(cagr, 2),
        "mdd": round(mdd, 1),
        "ann_vol": round(ann_vol, 1),
        "sharpe": round(sharpe, 2),
        "calmar": round(calmar, 2),
        "cash_pct": None if cash_ratio is None else round(float(cash_ratio) * 100.0, 1),
    }


def run_backtest(df: pd.DataFrame) -> dict:
    """
    严格因果回测（2014-07-01 至最新收盘，五层资产全部实盘同台，T日收盘信号 -> T+1日生效，单边交易成本 0.15%）：
    对比 6 条净值曲线：
      1. 五层稳健组合：30% 红利两档 + 30% 双创空仓狙击 + 15% 纳指100 + 10% 黄金518880 + 15% 国债安全垫（年再平衡）
      2. 单引擎·双创空仓狙击：纯去漂移 B1250 主灯驱动，绿灯12周分批入场、红灯12周分批离场、空仓全额买中证国债全收益(H11006)
      3. 纯红利低波全收益长持 (H20269)
      4. 纯华安黄金ETF人民币净值 (518880)
      5. 旧四层双引擎：50% 红利低波全收益 + 50% 双创/国债空仓狙击（年再平衡，默认折叠）
      6. 纯创业板全收益长持 (399606)
    """
    bt = df[df["date"] >= "2014-07-01"].copy().reset_index(drop=True)
    bt["h11006"] = bt["h11006"].ffill().bfill()
    bt["ndx"] = bt["ndx"].ffill().bfill()
    bt["gold"] = bt["gold"].ffill().bfill()

    ret_cyb = bt["cyb_tr"].pct_change().fillna(0.0).values
    ret_hldb = bt["hldb_tr"].pct_change().fillna(0.0).values
    ret_bond = bt["h11006"].pct_change().fillna(0.0).values
    ret_ndx = bt["ndx"].pct_change().fillna(0.0).values
    ret_gold = bt["gold"].pct_change().fillna(0.0).values
    ret_kc = bt["kc50"].pct_change().fillna(0.0).values
    b1250 = bt["b1250"].values
    hb250 = bt["hldb_tr_b250"].values
    mb60 = bt["cyb_m_b60_daily"].values
    dates = bt["date"]

    n = len(bt)
    w_cyb = np.zeros(n, dtype=float)  # 狙击仓内双创权重（剩余 1-w 在国债全收益）
    nav_sniper = np.ones(n, dtype=float)
    nav_cyb = np.ones(n, dtype=float)
    nav_hldb = np.ones(n, dtype=float)
    nav_gold = np.ones(n, dtype=float)
    sniper_rets = np.zeros(n, dtype=float)
    div_two_rets = np.zeros(n, dtype=float)

    fee = 0.0015  # 单边 0.15%（含申赎/冲击）
    cur_w = 0.0   # 初始在国债空仓区等待买点
    state_in_buy = False
    state_in_sell = False
    cur_wd = 1.0  # 红利两档阶梯止盈仓位

    for i in range(1, n):
        # T-1 收盘信号决定 T 日目标权重（每周逢 5 个交易日执行 1/12 份，模拟真实周定投节奏）
        sig_b = b1250[i - 1]
        sig_mb = mb60[i - 1]

        new_w = cur_w
        is_rebal_day = (i % 5 == 0)

        # 红灯止盈（纯去漂移 B1250 > +30%）：进入 12 周分批卖出回空仓
        if np.isfinite(sig_b) and sig_b > 30.0:
            state_in_sell = True
            state_in_buy = False
        elif np.isfinite(sig_b) and sig_b < -30.0:
            state_in_buy = True
            state_in_sell = False
        elif np.isfinite(sig_b) and sig_b > 0.0:
            # 中途反弹至中枢上方后暂停继续加仓（已建仓位继续持有，等待红灯止盈）
            state_in_buy = False

        if is_rebal_day:
            if state_in_sell and cur_w > 0.0:
                new_w = max(0.0, cur_w - 1.0 / 12.0)
                if new_w < 1e-4:
                    new_w = 0.0
                    state_in_sell = False
            elif state_in_buy and cur_w < 1.0:
                step = 2.0 / 12.0 if ((np.isfinite(sig_b) and sig_b < -40.0) or (np.isfinite(sig_mb) and sig_mb < -20.0)) else 1.0 / 12.0
                new_w = min(1.0, cur_w + step)
                if new_w > 1.0 - 1e-4:
                    new_w = 1.0

        turnover = abs(new_w - cur_w)
        cur_w = new_w
        w_cyb[i] = cur_w

        # 2020-02 后科创50 有实盘数据时，双创桶按 50% 创业板 + 50% 科创50 等权计入
        eq_ret = (0.5 * ret_cyb[i] + 0.5 * ret_kc[i]) if (dates.iloc[i] >= pd.Timestamp("2020-02-01") and pd.notna(bt["kc50"].iloc[i])) else ret_cyb[i]
        day_ret = cur_w * eq_ret + (1.0 - cur_w) * ret_bond[i] - turnover * fee
        sniper_rets[i] = day_ret
        nav_sniper[i] = nav_sniper[i - 1] * (1.0 + day_ret)
        nav_cyb[i] = nav_cyb[i - 1] * (1.0 + ret_cyb[i])
        nav_hldb[i] = nav_hldb[i - 1] * (1.0 + ret_hldb[i])
        nav_gold[i] = nav_gold[i - 1] * (1.0 + ret_gold[i])

        # 红利低波两档阶梯止盈：>+10% 留 75% / >+15% 留 50% | <+2% 接回 75% / <-3% 接回 100%
        hb = hb250[i - 1]
        if np.isfinite(hb):
            new_wd = 0.50 if hb > 15.0 else (min(cur_wd, 0.75) if hb > 10.0 else (1.0 if hb < -3.0 else (max(cur_wd, 0.75) if hb < 2.0 else cur_wd)))
        else:
            new_wd = cur_wd
        div_two_rets[i] = new_wd * ret_hldb[i] + (1.0 - new_wd) * ret_bond[i] - abs(new_wd - cur_wd) * fee
        cur_wd = new_wd

    # 黄金趋势 + 对称两步清仓/宽阶梯接回策略（B2：MA200 ±3% 滞回通道 + B250>+25% 留50% / >+30% 清0%，<+15% 接半 / <+5% 接满，空仓买国债 H11006）
    g_prices = bt["gold"].values
    g_ma200 = bt["gold_ma200"].values
    g_b250 = bt["gold_b250"].values
    gold_strat_rets = np.zeros(n, dtype=float)
    nav_gold_strat = np.ones(n, dtype=float)
    w_gold_arr = np.ones(n, dtype=float)
    cur_wg = 1.0
    g_tier_w = 1.0
    g_in_trend = True
    for i in range(1, n):
        gm = g_ma200[i - 1]
        gp = g_prices[i - 1]
        gb = g_b250[i - 1]
        if np.isfinite(gm):
            if gp > gm * 1.03:
                g_in_trend = True
            elif gp < gm * 0.97:
                g_in_trend = False
        if not g_in_trend:
            new_wg = 0.0
            g_tier_w = 1.0
        else:
            if np.isfinite(gb) and gb > 30.0:
                g_tier_w = min(g_tier_w, 0.0)
            elif np.isfinite(gb) and gb > 25.0:
                g_tier_w = min(g_tier_w, 0.50)
            elif np.isfinite(gb) and gb < 5.0:
                g_tier_w = max(g_tier_w, 1.0)
            elif np.isfinite(gb) and gb < 15.0:
                g_tier_w = max(g_tier_w, 0.50)
            new_wg = g_tier_w
        g_ret = new_wg * ret_gold[i] + (1.0 - new_wg) * ret_bond[i] - abs(new_wg - cur_wg) * fee
        gold_strat_rets[i] = g_ret
        nav_gold_strat[i] = nav_gold_strat[i - 1] * (1.0 + g_ret)
        cur_wg = new_wg
        w_gold_arr[i] = cur_wg

    # 稳健双引擎：50% 红利低波全收益 + 50% 双创/国债空仓狙击（每年首交易日再平衡至 50/50）
    nav_combo = np.ones(n, dtype=float)
    sleeve_h = 0.5
    sleeve_s = 0.5
    years_arr = dates.dt.year.values
    for i in range(1, n):
        sleeve_h *= (1.0 + ret_hldb[i])
        sleeve_s *= (1.0 + sniper_rets[i])
        total_v = sleeve_h + sleeve_s
        if years_arr[i] != years_arr[i - 1]:
            delta = abs(sleeve_h - total_v * 0.5)
            total_v -= delta * fee
            sleeve_h = total_v * 0.5
            sleeve_s = total_v * 0.5
        nav_combo[i] = total_v

    # 五层稳健组合：30% 红利两档 + 30% 双创空仓狙击 + 15% 纳指100 + 10% 黄金趋势削峰 + 15% 国债安全垫（年再平衡）
    wts5 = np.array([0.30, 0.30, 0.15, 0.10, 0.15], dtype=float)
    vals5 = wts5.copy()
    nav_five = np.ones(n, dtype=float)
    for i in range(1, n):
        vals5[0] *= (1.0 + div_two_rets[i])
        vals5[1] *= (1.0 + sniper_rets[i])
        vals5[2] *= (1.0 + ret_ndx[i])
        vals5[3] *= (1.0 + gold_strat_rets[i])
        vals5[4] *= (1.0 + ret_bond[i])
        tv = float(vals5.sum())
        if years_arr[i] != years_arr[i - 1]:
            tgt = wts5 * tv
            tv -= float(np.abs(vals5 - tgt).sum()) * 0.5 * fee
            vals5 = wts5 * tv
        nav_five[i] = tv

    # 各策略逐日“空仓吃息”比例（狙击仓空仓部分 + 固定国债安全垫），全历史与各区间窗口分别取均值
    cash_sniper_arr = 1.0 - w_cyb
    cash_gold_arr = 1.0 - w_gold_arr
    no_cash = np.zeros(n, dtype=float)
    curve_specs = [
        ("five", "五层稳健组合（30红/30双创/15纳指/10金趋势/15短债）", "#2563EB", nav_five, 0.15 + cash_sniper_arr * 0.30 + cash_gold_arr * 0.10),
        ("combo", "旧双引擎（50%红利 + 50%双创空仓狙击）", "#6366F1", nav_combo, cash_sniper_arr * 0.5),
        ("sniper", "单引擎 · 双创/国债空仓狙击（B1250）", "#059669", nav_sniper, cash_sniper_arr),
        ("hldb", "纯红利低波全收益长持（H20269）", "#D97706", nav_hldb, no_cash),
        ("gold_strat", "黄金趋势+两步清仓B2（518880 +25/30%卖 · +15/5%接）", "#CA8A04", nav_gold_strat, cash_gold_arr),
        ("gold", "纯黄金ETF死拿不动（518880 基准对照）", "#A16207", nav_gold, no_cash),
        ("cyb", "纯创业板全收益长持（399606）", "#EF4444", nav_cyb, no_cash),
    ]

    def _stats_rows(sl: slice):
        rows = []
        for key, name, color, nav, cash_arr in curve_specs:
            rows.append({
                "key": key, "name": name, "color": color,
                **_calc_metrics(pd.Series(nav[sl]), dates.iloc[sl], cash_ratio=float(np.mean(cash_arr[sl]))),
            })
        return rows

    stats_all = _stats_rows(slice(0, n))
    # 页面图三「1Y / 3Y / 5Y / 全历史」切换：取最近 N 个交易日为窗口，用同一套 _calc_metrics 复算区间绩效
    # （区间回撤按窗口内峰值计算；键名与模板中 c3-range 按钮的 data-val 一一对应）
    stats_by_range = {str(k): _stats_rows(slice(max(0, n - k), n)) for k in (250, 750, 1250)}
    stats_by_range["0"] = stats_all

    return {
        "start_date": dates.iloc[0].strftime("%Y-%m-%d"),
        "end_date": dates.iloc[-1].strftime("%Y-%m-%d"),
        "dates": [d.strftime("%Y-%m-%d") for d in dates],
        "five": [round(float(x), 4) for x in nav_five],
        "combo": [round(float(x), 4) for x in nav_combo],
        "sniper": [round(float(x), 4) for x in nav_sniper],
        "hldb": [round(float(x), 4) for x in nav_hldb],
        "gold_strat": [round(float(x), 4) for x in nav_gold_strat],
        "gold": [round(float(x), 4) for x in nav_gold],
        "cyb": [round(float(x), 4) for x in nav_cyb],
        "sniper_weight": [round(float(x) * 100.0, 1) for x in w_cyb],
        "stats": stats_all,
        "stats_by_range": stats_by_range,
    }


def evaluate_main_light(b1250: float, rp: float, mb60: float) -> dict:
    if b1250 is not None and b1250 > 30.0:
        return {
            "code": "RED",
            "tone": "red",
            "badge": "🔴 红灯 · 高位止盈回空仓",
            "short": "红灯止盈",
            "multiplier": -1,
            "headline": "去漂移指标触发高位过热止盈区，启动 12 周分批卖出双创仓位，全额买回短债/国债进入空仓吃息模式。",
            "reason": f"去漂移 B1250 = {b1250:+.2f}%（> +30%，辅助参考 R_p = {rp:.4f}）",
        }
    if (b1250 is not None and b1250 < -40.0) or (mb60 is not None and mb60 < -20.0):
        return {
            "code": "DEEP_GREEN",
            "tone": "deep-green",
            "badge": "🟢🟢 深绿灯 · 极端深坑加速",
            "short": "深绿加速",
            "multiplier": 2,
            "headline": "双创已跌入历史罕见绝望深坑，周定投可翻倍至 2/12 份（50%创业板 + 50%科创50），严守分批纪律不梭哈。",
            "reason": f"去漂移 B1250 = {b1250:+.2f}%（< -40%）或创业板月线 MA60 乖离 = {mb60:+.2f}%（< -20%）",
        }
    if b1250 is not None and b1250 < -30.0:
        return {
            "code": "GREEN",
            "tone": "green",
            "badge": "🟢 绿灯 · 左侧常态分批吸纳",
            "short": "绿灯定投",
            "multiplier": 1,
            "headline": "双创相对红利进入严选左侧便宜区（历史 1 年胜率约 80%），按 12 周计划每周执行 1/12 份（50%创业板 + 50%科创50），余款继续躺短债吃息。",
            "reason": f"去漂移 B1250 = {b1250:+.2f}%（< -30%，辅助参考 R_p = {rp:.4f}）",
        }
    if b1250 is not None and b1250 > 0.0:
        return {
            "code": "GREY_PAUSE",
            "tone": "grey",
            "badge": "⚪ 灰灯 · 反弹至中枢上方/持仓观察",
            "short": "灰灯暂停",
            "multiplier": 0,
            "headline": "已反弹至 5 年均线中枢上方：若 12 周定投尚未建完则暂停余下加仓（余款留短债吃息）；已建双创份额继续持有，等待红灯止盈。",
            "reason": f"去漂移 B1250 = {b1250:+.2f}%（介于 0% ~ +30%，辅助参考 R_p = {rp:.4f}）",
        }
    return {
        "code": "GREY",
        "tone": "grey",
        "badge": "⚪ 灰灯 · 中性观望不动区",
        "short": "灰灯观望",
        "multiplier": 0,
        "headline": "处于中性观望区，按兵不动：已有双创仓位继续持有，空仓资金继续躺短债/货基吃息，不急追，等回调跌入 < -30% 严选便宜区再出手。",
        "reason": f"去漂移 B1250 = {b1250:+.2f}%（介于 -30% ~ 0%，辅助参考 R_p = {rp:.4f}）",
    }


def evaluate_dividend_light(b60: float, b250: float, rp: float) -> dict:
    if b250 > 15.0:
        return {
            "code": "RED",
            "tone": "red",
            "badge": "🔴 极端过热重减",
            "headline": "红利低波全收益已进入极端过热区（B250 > +15%，历史 P92+，近 7 年 6 个月均值 -6.2%、胜率仅 5.9%），建议累计减仓 50%~70% 转短债落袋，保留 30%~50% 底仓防踏空。",
        }
    if b250 > 10.0:
        return {
            "code": "YELLOW",
            "tone": "yellow",
            "badge": "🟡 偏热警戒轻减",
            "headline": "红利低波全收益进入偏热区间（B250 > +10%，近 7 年 6 个月胜率已跌破 50%），切忌追高，可先分 2 周落袋 25%~30% 转短债吃息。",
        }
    if b60 < -3.0 or b250 < -3.0 or rp > 0.34:
        return {
            "code": "GREEN",
            "tone": "green",
            "badge": "🟢 打折加仓区",
            "headline": "红利低波全收益回踩均线下方打折区（历史 B250 < -3% 次年正收益胜率高达 99.7%），可逢低分批补仓收息底仓。",
        }
    return {
        "code": "GREY",
        "tone": "grey",
        "badge": "⚪ 安心长持收租",
        "headline": "红利低波全收益处于温和健康区间（B250 介于 -3% ~ +10%），安心长持吃 ~5% 股息，不做无谓短线波段（基于全收益指数，免疫夏季除息假跌）。",
    }


def evaluate_ndx_light(b60: float, b250: float) -> dict:
    if b60 < 0.0 or b250 < 5.0:
        return {
            "code": "GREEN",
            "tone": "green",
            "badge": "🟢 回调舒适区",
            "headline": "纳指 100 位于季线下方或年线附近舒适区间，保持既定周/月定投节奏，享受回调摊低成本。",
        }
    if b250 > 25.0:
        return {
            "code": "YELLOW",
            "tone": "yellow",
            "badge": "🟡 偏热注意节奏",
            "headline": "纳指 100 高于年线 25% 以上偏热区，底仓继续长持即可，切忌额外追高加码。",
        }
    return {
        "code": "GREY",
        "tone": "grey",
        "badge": "⚪ 正常定投区",
        "headline": "纳指 100 处于温和常态趋势区，按既有计划稳步定投，不主观择时。",
    }


def evaluate_gold_light(close: float, ma200: float, b250: float, in_trend: bool, target_w: float) -> dict:
    up_line = ma200 * 1.03
    dn_line = ma200 * 0.97
    if not in_trend:
        return {
            "code": "GREY",
            "tone": "grey",
            "badge": "⚪ 趋势偏空避熊",
            "headline": f"518880（{close:.3f}）位于 MA200 缓冲下轨（{dn_line:.3f}）下方空头通道，严禁左侧接飞刀！资金暂存短债吃息（防黑天鹅最多留 2%~3% 观察仓），等重新站稳 {up_line:.3f}（+3% 上轨）再右侧分 2 批跟进。",
        }
    if target_w <= 0.0 + 1e-6:
        return {
            "code": "RED",
            "tone": "red",
            "badge": "🔴 二档过热清仓",
            "headline": f"黄金处于极端狂热区（B250 = {b250:+.1f}%），B2 策略触发二档全清：暂时清仓至 0% 落袋短债防急崩；待降温至 B250 < +15% 先接回 50%，< +5% 再接满 100%。",
        }
    if target_w <= 0.50 + 1e-6:
        return {
            "code": "YELLOW",
            "tone": "yellow",
            "badge": "🟡 半仓缓冲持有",
            "headline": f"黄金处于多头半仓节奏（50%，约占总仓 5% | 当前 B250 = {b250:+.1f}%）：若继续狂飙破 +30% 则清仓至 0% 落袋短债；若回落至 B250 < +5% 附近年线再接满 100%。",
        }
    return {
        "code": "GREEN",
        "tone": "green",
        "badge": "🟢 趋势多头满配",
        "headline": f"518880 站稳 MA200 通道上方（上轨 {up_line:.3f}）且未进入过热区（B250 ≤ +25%），可分 2 批（隔约 1 个月）配至 5%~10% 配额上限并安心持有。",
    }


def _short_action_main(code: str) -> str:
    if code == "RED":
        return "12周等额全卖回短债"
    if code == "DEEP_GREEN":
        return "周定投翻倍 2/12 份"
    if code == "GREEN":
        return "每周定投 1/12 份"
    if code == "GREY_PAUSE":
        return "暂停加仓，已有份额持有"
    return "不动，空仓躺短债等 <-30%"


def _short_action_div(code: str) -> str:
    if code == "RED":
        return "分2~3周减至 30%~50% 底仓"
    if code == "YELLOW":
        return "分2周先减 25%~30% 转短债"
    if code == "GREEN":
        return "分2~4周补回 30% 满仓"
    return "满仓躺平吃 ~5% 股息"


def _short_action_ndx(code: str) -> str:
    if code == "YELLOW":
        return "暂停新增定投，老仓持有"
    if code == "GREEN":
        return "回调舒适区，坚持定投至 15%"
    return "按原节奏稳步定投至 15%"


def _short_action_gold(code: str, up_line: float) -> str:
    if code == "RED":
        return "过热清至 0%，等 <+15% 接半"
    if code == "YELLOW":
        return "半仓 50%，>+30% 清 / <+5% 接满"
    if code == "GREEN":
        return "分2批配至 5%~10% 持有"
    return f"避熊躺短债，等站稳 {up_line:.3f}"


def build_payload() -> dict:
    cyb_p = _read_csv("399006").rename(columns={"close": "cyb_p"})
    cyb_tr = _read_csv("399606").rename(columns={"close": "cyb_tr"})
    hldb_p = _read_csv("H30269").rename(columns={"close": "hldb_p"})
    hldb_tr = _read_csv("H20269").rename(columns={"close": "hldb_tr"})
    kc50 = _read_csv("000688").rename(columns={"close": "kc50"})
    csidiv = _read_csv("000922").rename(columns={"close": "csidiv"})
    h11006 = _read_csv("H11006").rename(columns={"close": "h11006"})
    gold = _read_csv("518880").rename(columns={"close": "gold"})
    ndx = _read_csv("NDX").rename(columns={"close": "ndx"})

    df = (
        cyb_p.merge(cyb_tr, on="date")
        .merge(hldb_p, on="date")
        .merge(hldb_tr, on="date")
        .merge(kc50, on="date", how="left")
        .merge(csidiv, on="date", how="left")
        .merge(h11006, on="date", how="left")
        .merge(gold, on="date", how="left")
        .merge(ndx, on="date", how="left")
        .sort_values("date")
        .reset_index(drop=True)
    )

    df["ratio_p"] = df["cyb_p"] / df["hldb_p"]
    df["ratio_tr"] = df["cyb_tr"] / df["hldb_tr"]
    df["ratio_csidiv"] = df["cyb_p"] / df["csidiv"]
    df["ratio_tr_ma1250"] = df["ratio_tr"].rolling(1250, min_periods=250).mean()
    df["b1250"] = (df["ratio_tr"] / df["ratio_tr_ma1250"] - 1.0) * 100.0
    df["ratio_p_b250"] = (df["ratio_p"] / df["ratio_p"].rolling(250).mean() - 1.0) * 100.0

    df["hldb_tr_ma60"] = df["hldb_tr"].rolling(60).mean()
    df["hldb_tr_ma250"] = df["hldb_tr"].rolling(250).mean()
    df["hldb_tr_b60"] = (df["hldb_tr"] / df["hldb_tr_ma60"] - 1.0) * 100.0
    df["hldb_tr_b250"] = (df["hldb_tr"] / df["hldb_tr_ma250"] - 1.0) * 100.0
    df["hldb_tr_1y"] = (df["hldb_tr"] / df["hldb_tr"].shift(244) - 1.0) * 100.0

    # 黄金 518880 指标（先基于自身交易序列计算再左连接，避免假日停牌污染均线）
    gold["ma60"] = gold["gold"].rolling(60).mean()
    gold["ma200"] = gold["gold"].rolling(200).mean()
    gold["ma250"] = gold["gold"].rolling(250).mean()
    gold["b60"] = (gold["gold"] / gold["ma60"] - 1.0) * 100.0
    gold["b200"] = (gold["gold"] / gold["ma200"] - 1.0) * 100.0
    gold["b250"] = (gold["gold"] / gold["ma250"] - 1.0) * 100.0
    gold["ret_1y"] = (gold["gold"] / gold["gold"].shift(244) - 1.0) * 100.0
    gold["dd_ath"] = (gold["gold"] / gold["gold"].cummax() - 1.0) * 100.0
    # 与回测引擎 100% 同构的滞回趋势与 B2 对称两步仓位状态机
    g_tr_flag = True
    g_tier = 1.0
    g_tw = 1.0
    g_trends = []
    g_tws = []
    g_states = []
    for gp, gm, gb in zip(gold["gold"].values, gold["ma200"].values, gold["b250"].values):
        if np.isfinite(gm):
            if gp > gm * 1.03:
                g_tr_flag = True
            elif gp < gm * 0.97:
                g_tr_flag = False
        if not g_tr_flag:
            g_tw = 0.0
            g_tier = 1.0
            g_st = 0
        else:
            if np.isfinite(gb) and gb > 30.0:
                g_tier = min(g_tier, 0.0)
            elif np.isfinite(gb) and gb > 25.0:
                g_tier = min(g_tier, 0.50)
            elif np.isfinite(gb) and gb < 5.0:
                g_tier = max(g_tier, 1.0)
            elif np.isfinite(gb) and gb < 15.0:
                g_tier = max(g_tier, 0.50)
            g_tw = g_tier
            g_st = 3 if g_tw >= 0.99 else (2 if g_tw >= 0.49 else 1)
        g_trends.append(g_tr_flag)
        g_tws.append(g_tw)
        g_states.append(g_st)
    gold["in_trend"] = g_trends
    gold["target_w"] = g_tws
    gold["state"] = g_states
    gold_last = gold.iloc[-1]
    gold_prev = gold.iloc[-2]
    df = df.merge(
        gold[["date", "ma60", "ma200", "ma250", "b60", "b200", "b250", "target_w", "state"]].rename(
            columns={
                "ma60": "gold_ma60",
                "ma200": "gold_ma200",
                "ma250": "gold_ma250",
                "b60": "gold_b60",
                "b200": "gold_b200",
                "b250": "gold_b250",
                "target_w": "gold_w",
                "state": "gold_state",
            }
        ),
        on="date",
        how="left",
    )

    df["cyb_vol20"] = df["cyb_tr"].pct_change().rolling(20).std() * np.sqrt(244.0) * 100.0
    df["kc50_vol20"] = df["kc50"].pct_change().rolling(20).std() * np.sqrt(244.0) * 100.0

    # 月线 MA60 乖离率（严格因果，兼容 pandas 1.x / 2.x）
    s_cyb = df.set_index("date")["cyb_p"]
    try:
        m_cyb = s_cyb.resample("ME").last()
    except ValueError:
        m_cyb = s_cyb.resample("M").last()
    m_ma60 = m_cyb.rolling(60).mean()
    m_b60 = (m_cyb / m_ma60 - 1.0) * 100.0
    # 映射到日线（仅使用前月或当月最新值）
    df["ym"] = df["date"].dt.to_period("M")
    m_map = pd.Series(m_b60.values, index=m_b60.index.to_period("M"))
    df["cyb_m_b60_daily"] = df["ym"].map(m_map)
    cyb_m_b60_now = float(m_b60.iloc[-1])
    cyb_m_floor_pts = float(m_ma60.iloc[-1] * 0.65)

    # 纳指100 指标（美股独立交易日历）
    ndx["b60"] = (ndx["ndx"] / ndx["ndx"].rolling(60).mean() - 1.0) * 100.0
    ndx["b250"] = (ndx["ndx"] / ndx["ndx"].rolling(250).mean() - 1.0) * 100.0
    ndx["ret_1y"] = (ndx["ndx"] / ndx["ndx"].shift(252) - 1.0) * 100.0
    ndx_last = ndx.iloc[-1]
    ndx_prev = ndx.iloc[-2]

    last = df.iloc[-1]
    prev = df.iloc[-2]
    sub13 = df[df["date"] >= "2013-12-19"]
    rp_pct_all = float((sub13["ratio_p"] <= last["ratio_p"]).mean() * 100.0)
    rp_pct_1y = float((df.tail(244)["ratio_p"] <= last["ratio_p"]).mean() * 100.0)
    b1250_pct_all = float((sub13["b1250"].dropna() <= last["b1250"]).mean() * 100.0)

    main_light = evaluate_main_light(float(last["b1250"]), float(last["ratio_p"]), cyb_m_b60_now)
    div_light = evaluate_dividend_light(float(last["hldb_tr_b60"]), float(last["hldb_tr_b250"]), float(last["ratio_p"]))
    ndx_light = evaluate_ndx_light(float(ndx_last["b60"]), float(ndx_last["b250"]))
    gold_light = evaluate_gold_light(
        float(gold_last["gold"]),
        float(gold_last["ma200"]),
        float(gold_last["b250"]),
        bool(gold_last["in_trend"]),
        float(gold_last["target_w"]),
    )
    gold_up_line = float(gold_last["ma200"]) * 1.03
    gold_dn_line = float(gold_last["ma200"]) * 0.97

    cyb_v20 = float(last["cyb_vol20"])
    kc50_v20 = float(last["kc50_vol20"]) if pd.notna(last["kc50_vol20"]) else 0.0
    high_vol = (cyb_v20 > 40.0) or (kc50_v20 > 45.0)

    # 最近 10 个交易日明细
    recent_rows = []
    tail_df = df.tail(11).reset_index(drop=True)
    for idx in range(len(tail_df) - 1, 0, -1):
        r = tail_df.iloc[idx]
        p = tail_df.iloc[idx - 1]
        ml = evaluate_main_light(float(r["b1250"]), float(r["ratio_p"]), float(r["cyb_m_b60_daily"]))
        recent_rows.append({
            "date": r["date"].strftime("%Y-%m-%d"),
            "cyb_p": round(float(r["cyb_p"]), 2),
            "cyb_chg": round((float(r["cyb_p"]) / float(p["cyb_p"]) - 1.0) * 100.0, 2),
            "kc50": round(float(r["kc50"]), 2) if pd.notna(r["kc50"]) else None,
            "kc50_chg": round((float(r["kc50"]) / float(p["kc50"]) - 1.0) * 100.0, 2) if pd.notna(r["kc50"]) and pd.notna(p["kc50"]) else None,
            "hldb_tr": round(float(r["hldb_tr"]), 2),
            "hldb_chg": round((float(r["hldb_tr"]) / float(p["hldb_tr"]) - 1.0) * 100.0, 2),
            "gold": round(float(r["gold"]), 3) if pd.notna(r["gold"]) else None,
            "gold_chg": round((float(r["gold"]) / float(p["gold"]) - 1.0) * 100.0, 2) if pd.notna(r["gold"]) and pd.notna(p["gold"]) else None,
            "gold_b250": round(float(r["gold_b250"]), 2) if pd.notna(r["gold_b250"]) else None,
            "rp": round(float(r["ratio_p"]), 4),
            "b1250": round(float(r["b1250"]), 2),
            "hldb_b250": round(float(r["hldb_tr_b250"]), 2),
            "tone": ml["tone"],
            "short": ml["short"],
        })

    # 五层配额 & 行动总览表（保持极简清晰，直接对应页面五层总览卡）
    layers_guide = [
        {
            "name": "① 双创狙击",
            "symbol": "创业板 399006 + 科创50（各半）",
            "quota": "30%",
            "quota_note": "稳健 30%～35%",
            "tone": main_light["tone"],
            "light": main_light["short"],
            "when_buy": "B1250 < -30% 分12周买（<-40% 翻倍）",
            "when_sell": "B1250 > +30% 分12周清至 0%",
            "action": _short_action_main(main_light["code"]),
        },
        {
            "name": "② 红利低波",
            "symbol": "H20269 全收益（压舱底薪）",
            "quota": "30%",
            "quota_note": "稳健 30%～35%",
            "tone": div_light["tone"],
            "light": div_light["badge"],
            "when_buy": "B250 < -3% 或 B60 < -3% 补回满仓",
            "when_sell": ">+10% 卖25%~30%；>+15% 留30%~50%底仓",
            "action": _short_action_div(div_light["code"]),
        },
        {
            "name": "③ 纳指 100",
            "symbol": "NDX（全球 AI 成长）",
            "quota": "15%",
            "quota_note": "稳健 15%～20%",
            "tone": ndx_light["tone"],
            "light": ndx_light["badge"],
            "when_buy": "B60 < 0% 或 B250 < +5% 舒适定投",
            "when_sell": "B250 > +25% 停投；年底超25%再平衡",
            "action": _short_action_ndx(ndx_light["code"]),
        },
        {
            "name": "④ 黄金 ETF",
            "symbol": "518880 人民币（趋势+两步清仓B2）",
            "quota": "10%",
            "quota_note": "建议 5%～10%",
            "tone": gold_light["tone"],
            "light": gold_light["badge"],
            "when_buy": f"站稳 {gold_up_line:.3f} 分2批配满；接回 <+15%接半 / <+5%接满",
            "when_sell": f">+25% 留50% / >+30% 清0%；破 {gold_dn_line:.3f} 避熊",
            "action": _short_action_gold(gold_light["code"], gold_up_line),
        },
        {
            "name": "⑤ 短债安全垫",
            "symbol": "1~3年短债 / 同业存单 A 类",
            "quota": "15%",
            "quota_note": "常备 10%～15%+",
            "tone": "grey",
            "light": "常备蓄水",
            "when_buy": "空仓双创 / 减仓 / 月结余自动暂存",
            "when_sell": "仅按绿灯信号或红利 <-6% 深坑动用",
            "action": "远离 30Y 超长债，稳吃短端息",
        },
    ]

    # 图表时间序列（从 2011-06-01 起，b1250 已有满 1 年最小窗口，保证曲线干净）
    chart_df = df[df["date"] >= "2011-06-01"].copy().reset_index(drop=True)
    bt_data = run_backtest(df)

    now_bj = (datetime.utcnow() + timedelta(hours=8)).strftime("%Y-%m-%d %H:%M")

    # 最近 30 个交易日的逐日灯色：全部复用页面红绿灯的同一套判定函数（黄金 / 纳指各按自身交易日历），
    # 供 scripts/notify_feishu.py 对比“上次提醒到哪一天”，这里不做任何过滤
    def _light_history(frame, fn):
        legend, rows = {}, []
        for _, r in frame.tail(LIGHT_HISTORY_DAYS).iterrows():
            code, badge = fn(r)
            legend[code] = badge
            rows.append([r["date"].strftime("%Y-%m-%d"), code])
        return {"legend": legend, "rows": rows}

    def _main_of(r):
        m = evaluate_main_light(float(r["b1250"]), float(r["ratio_p"]), float(r["cyb_m_b60_daily"]))
        return m["code"], m["badge"]

    def _div_of(r):
        d = evaluate_dividend_light(float(r["hldb_tr_b60"]), float(r["hldb_tr_b250"]), float(r["ratio_p"]))
        return d["code"], d["badge"]

    def _gold_of(r):
        g = evaluate_gold_light(float(r["gold"]), float(r["ma200"]), float(r["b250"]), bool(r["in_trend"]), float(r["target_w"]))
        return g["code"], g["badge"]

    def _ndx_of(r):
        x = evaluate_ndx_light(float(r["b60"]), float(r["b250"]))
        return x["code"], x["badge"]

    def _brake_of(r):
        kc = float(r["kc50_vol20"]) if pd.notna(r["kc50_vol20"]) else 0.0
        if (float(r["cyb_vol20"]) > 40.0) or (kc > 45.0):
            return "on", "⚠️ 高波动减速阀触发"
        return "off", "波动率正常，未触发减速阀"

    light_history = {
        "main": _light_history(df, _main_of),
        "div": _light_history(df, _div_of),
        "ndx": _light_history(ndx, _ndx_of),
        "gold": _light_history(gold, _gold_of),
        "brake": _light_history(df, _brake_of),
    }

    snapshot = {
        "updated_at_bj": now_bj,
        "trade_date": last["date"].strftime("%Y-%m-%d"),
        "ndx_trade_date": ndx_last["date"].strftime("%Y-%m-%d"),
        "gold_trade_date": gold_last["date"].strftime("%Y-%m-%d"),
        "main_light": main_light,
        "vol_brake": {
            "active": high_vol,
            "cyb_vol20": round(cyb_v20, 1),
            "kc50_vol20": round(kc50_v20, 1),
            "message": (
                f"高波动减速阀触发（创业板 20 日年化波动 {cyb_v20:.1f}% / 科创50 {kc50_v20:.1f}%）："
                f"严禁一次性重仓梭哈，务必坚持按周定投摊平成本！"
                if high_vol
                else f"波动率正常（创业板 {cyb_v20:.1f}% / 科创50 {kc50_v20:.1f}%），未触发减速阀。"
            ),
        },
        "div_light": {
            **div_light,
            "hldb_p": round(float(last["hldb_p"]), 2),
            "hldb_tr": round(float(last["hldb_tr"]), 2),
            "hldb_tr_chg": round((float(last["hldb_tr"]) / float(prev["hldb_tr"]) - 1.0) * 100.0, 2),
            "b60": round(float(last["hldb_tr_b60"]), 2),
            "b250": round(float(last["hldb_tr_b250"]), 2),
            "ret_1y": round(float(last["hldb_tr_1y"]), 2),
        },
        "ndx_light": {
            **ndx_light,
            "close": round(float(ndx_last["ndx"]), 2),
            "chg": round((float(ndx_last["ndx"]) / float(ndx_prev["ndx"]) - 1.0) * 100.0, 2),
            "b60": round(float(ndx_last["b60"]), 2),
            "b250": round(float(ndx_last["b250"]), 2),
            "ret_1y": round(float(ndx_last["ret_1y"]), 2),
        },
        "gold_light": {
            **gold_light,
            "close": round(float(gold_last["gold"]), 3),
            "chg": round((float(gold_last["gold"]) / float(gold_prev["gold"]) - 1.0) * 100.0, 2),
            "b60": round(float(gold_last["b60"]), 2),
            "b200": round(float(gold_last["b200"]), 2),
            "b250": round(float(gold_last["b250"]), 2),
            "ma200": round(float(gold_last["ma200"]), 3),
            "up_line": round(gold_up_line, 3),
            "dn_line": round(gold_dn_line, 3),
            "in_trend": bool(gold_last["in_trend"]),
            "ret_1y": round(float(gold_last["ret_1y"]), 2),
            "dd_ath": round(float(gold_last["dd_ath"]), 1),
        },
        "layers": layers_guide,
        "metrics": {
            "b1250": round(float(last["b1250"]), 2),
            "b1250_pct_all": round(b1250_pct_all, 1),
            "rp": round(float(last["ratio_p"]), 4),
            "rp_pct_all": round(rp_pct_all, 1),
            "rp_pct_1y": round(rp_pct_1y, 1),
            "rtr": round(float(last["ratio_tr"]), 4),
            "ratio_csidiv": round(float(last["ratio_csidiv"]), 4),
            "cyb_p": round(float(last["cyb_p"]), 2),
            "cyb_chg": round((float(last["cyb_p"]) / float(prev["cyb_p"]) - 1.0) * 100.0, 2),
            "kc50": round(float(last["kc50"]), 2) if pd.notna(last["kc50"]) else None,
            "kc50_chg": round((float(last["kc50"]) / float(prev["kc50"]) - 1.0) * 100.0, 2) if pd.notna(last["kc50"]) and pd.notna(prev["kc50"]) else None,
            "cyb_m_b60": round(cyb_m_b60_now, 2),
            "cyb_m_floor_pts": round(cyb_m_floor_pts, 0),
        },
        "recent": recent_rows,
        "light_history": light_history,
    }

    series_payload = {
        "dates": [d.strftime("%Y-%m-%d") for d in chart_df["date"]],
        "b1250": _round_list(chart_df["b1250"], 2),
        "rp": _round_list(chart_df["ratio_p"], 4),
        "rtr": _round_list(chart_df["ratio_tr"], 4),
        "rtr_ma": _round_list(chart_df["ratio_tr_ma1250"], 4),
        "hldb_tr": _round_list(chart_df["hldb_tr"], 1),
        "hldb_ma60": _round_list(chart_df["hldb_tr_ma60"], 1),
        "hldb_ma250": _round_list(chart_df["hldb_tr_ma250"], 1),
        "hldb_b250": _round_list(chart_df["hldb_tr_b250"], 2),
        "gold": _round_list(chart_df["gold"], 3),
        "gold_ma60": _round_list(chart_df["gold_ma60"], 3),
        "gold_ma200": _round_list(chart_df["gold_ma200"], 3),
        "gold_ma250": _round_list(chart_df["gold_ma250"], 3),
        "gold_b250": _round_list(chart_df["gold_b250"], 2),
        "gold_w": [None if pd.isna(v) else float(v) for v in chart_df["gold_w"]],
        "gold_state": [None if pd.isna(v) else int(v) for v in chart_df["gold_state"]],
    }

    return {"snapshot": snapshot, "series": series_payload, "backtest": bt_data}


HTML_TEMPLATE = r"""<!DOCTYPE html>
<html lang="zh-CN">
<head>
<meta charset="UTF-8" />
<meta name="viewport" content="width=device-width, initial-scale=1.0, viewport-fit=cover" />
<title>五层配置 × 红绿灯决策看板</title>
<meta name="description" content="去漂移全收益比值 BIAS1250 + 红利全收益 + 纳指100 + 黄金ETF(518880) + 短债安全垫 五层每日自动更新看板" />
<style>
:root {
  --bg: #f3f5f9;
  --surface: #ffffff;
  --surface-soft: #f8fafc;
  --border: #e4e9f2;
  --text: #0f172a;
  --text-2: #475569;
  --text-3: #64748b;
  --blue: #2563eb;
  --blue-soft: rgba(37,99,235,0.10);
  --green: #059669;
  --green-deep: #047857;
  --green-soft: rgba(5,150,105,0.11);
  --red: #dc2626;
  --red-soft: rgba(220,38,38,0.10);
  --amber: #d97706;
  --amber-soft: rgba(217,119,6,0.12);
  --grey: #475569;
  --grey-soft: rgba(100,116,139,0.12);
  --shadow: 0 2px 12px rgba(15, 23, 42, 0.05);
  --radius: 16px;
}
[data-theme="dark"] {
  --bg: #0b1120;
  --surface: #111827;
  --surface-soft: #182235;
  --border: #243047;
  --text: #f1f5f9;
  --text-2: #cbd5e1;
  --text-3: #94a3b8;
  --blue: #60a5fa;
  --blue-soft: rgba(96,165,250,0.15);
  --green: #34d399;
  --green-deep: #10b981;
  --green-soft: rgba(52,211,153,0.15);
  --red: #f87171;
  --red-soft: rgba(248,113,113,0.15);
  --amber: #fbbf24;
  --amber-soft: rgba(251,191,36,0.16);
  --grey: #94a3b8;
  --grey-soft: rgba(148,163,184,0.16);
  --shadow: 0 4px 20px rgba(0, 0, 0, 0.35);
}
* { box-sizing: border-box; }
html { scroll-behavior: smooth; }
body {
  margin: 0;
  font-family: -apple-system, BlinkMacSystemFont, "PingFang SC", "Microsoft YaHei", "Segoe UI", Roboto, sans-serif;
  background: var(--bg);
  color: var(--text);
  line-height: 1.55;
  -webkit-font-smoothing: antialiased;
}
.num { font-variant-numeric: tabular-nums; }
.wrap { max-width: 1120px; margin: 0 auto; padding: 16px 16px 48px; }

/* Header */
.topbar {
  display: flex; align-items: center; justify-content: space-between;
  flex-wrap: wrap; gap: 12px;
  padding: 12px 0 18px;
}
.brand { display: flex; align-items: center; gap: 10px; }
.brand-dot {
  width: 34px; height: 34px; border-radius: 10px;
  background: linear-gradient(135deg, #059669 0%, #2563eb 100%);
  display: grid; place-items: center; color: #fff; font-weight: 800; font-size: 15px;
  box-shadow: 0 4px 12px rgba(37,99,235,0.22);
}
.brand h1 { margin: 0; font-size: 19px; font-weight: 800; letter-spacing: -0.02em; }
.brand-sub { font-size: 12px; color: var(--text-3); margin-top: 2px; }
.topbar-right { display: flex; align-items: center; gap: 8px; flex-wrap: wrap; }
.chip {
  font-size: 12px; color: var(--text-2); background: var(--surface);
  border: 1px solid var(--border); border-radius: 999px; padding: 5px 11px;
  display: inline-flex; align-items: center; gap: 6px;
}
.chip-live-dot { width: 7px; height: 7px; border-radius: 50%; background: var(--green); }
.btn-icon {
  cursor: pointer; background: var(--surface); color: var(--text-2);
  border: 1px solid var(--border); border-radius: 999px; padding: 5px 11px;
  font-size: 12px; font-weight: 600; transition: all .15s;
}
.btn-icon:hover { border-color: var(--blue); color: var(--blue); }

/* Cards */
.card {
  background: var(--surface); border: 1px solid var(--border);
  border-radius: var(--radius); box-shadow: var(--shadow);
  padding: 20px; margin-bottom: 16px;
}
.card-title-row {
  display: flex; align-items: center; justify-content: space-between;
  flex-wrap: wrap; gap: 10px; margin-bottom: 14px;
}
.card-title { margin: 0; font-size: 16px; font-weight: 700; display: flex; align-items: center; gap: 8px; }
.card-subtitle { font-size: 12px; color: var(--text-3); }

/* Hero Main Light */
.hero { position: relative; overflow: hidden; border-width: 1.5px; }
.hero.tone-green { border-color: rgba(5,150,105,0.45); background: linear-gradient(180deg, rgba(5,150,105,0.06) 0%, var(--surface) 44%); }
.hero.tone-deep-green { border-color: rgba(4,120,87,0.65); background: linear-gradient(180deg, rgba(4,120,87,0.11) 0%, var(--surface) 46%); }
.hero.tone-red { border-color: rgba(220,38,38,0.45); background: linear-gradient(180deg, rgba(220,38,38,0.07) 0%, var(--surface) 44%); }
.hero.tone-grey { border-color: var(--border); }

.hero-top { display: flex; align-items: flex-start; justify-content: space-between; flex-wrap: wrap; gap: 12px; }
.pill {
  display: inline-flex; align-items: center; gap: 6px;
  padding: 6px 14px; border-radius: 999px; font-weight: 800; font-size: 15px;
}
.pill.tone-green { background: var(--green-soft); color: var(--green); }
.pill.tone-deep-green { background: var(--green); color: #fff; }
.pill.tone-red { background: var(--red-soft); color: var(--red); }
.pill.tone-yellow { background: var(--amber-soft); color: var(--amber); }
.pill.tone-grey { background: var(--grey-soft); color: var(--grey); }
.pill-sm { font-size: 12px; padding: 3px 10px; font-weight: 700; }

.hero-headline {
  font-size: 17px; font-weight: 700; margin: 12px 0 8px; color: var(--text); line-height: 1.5;
}
.hero-reason { font-size: 13px; color: var(--text-3); margin-bottom: 14px; }

.vol-banner {
  display: flex; align-items: center; gap: 10px;
  padding: 10px 14px; border-radius: 11px; font-size: 13px; font-weight: 600;
  margin-bottom: 16px;
}
.vol-banner.active {
  background: var(--amber-soft); color: var(--amber); border: 1px solid rgba(217,119,6,0.32);
}
.vol-banner.ok {
  background: var(--surface-soft); color: var(--text-3); border: 1px solid var(--border); font-weight: 500;
}

/* Gauge bar */
.gauge-wrap { margin: 6px 0 18px; }
.gauge-labels {
  display: flex; justify-content: space-between; font-size: 11px; color: var(--text-3); margin-bottom: 6px;
}
.gauge-track {
  position: relative; height: 12px; border-radius: 999px; overflow: visible;
  background: linear-gradient(90deg,
    #047857 0%, #047857 10%,
    #059669 10.5%, #10b981 20%,
    #94a3b8 20.5%, #cbd5e1 79.5%,
    #ef4444 80%, #dc2626 100%);
}
.gauge-needle {
  position: absolute; top: -5px; width: 14px; height: 22px; margin-left: -7px;
  background: var(--surface); border: 3px solid var(--text); border-radius: 6px;
  box-shadow: 0 2px 6px rgba(0,0,0,0.28);
}
.gauge-ticks {
  position: relative; height: 18px; font-size: 11px; color: var(--text-3); margin-top: 5px;
}
.gauge-ticks span { position: absolute; transform: translateX(-50%); white-space: nowrap; }

/* KPI Grid */
.kpi-grid {
  display: grid; grid-template-columns: repeat(5, minmax(0, 1fr)); gap: 10px;
}
.kpi {
  background: var(--surface-soft); border: 1px solid var(--border);
  border-radius: 12px; padding: 12px 13px;
}
.kpi-label { font-size: 12px; color: var(--text-3); margin-bottom: 4px; }
.kpi-val { font-size: 20px; font-weight: 800; letter-spacing: -0.02em; }
.kpi-sub { font-size: 11px; color: var(--text-3); margin-top: 3px; }
.up { color: var(--red); }
.dn { color: var(--green); }

/* Three Sub-lights */
.grid-2 { display: grid; grid-template-columns: repeat(2, minmax(0, 1fr)); gap: 16px; margin-bottom: 16px; }
.grid-3 { display: grid; grid-template-columns: repeat(3, minmax(0, 1fr)); gap: 14px; margin-bottom: 16px; }
.grid-2 .card, .grid-3 .card { margin-bottom: 0; display: flex; flex-direction: column; }
.grid-3 .card { padding: 17px; }
.sub-desc { font-size: 13px; color: var(--text-2); margin: 10px 0 12px; line-height: 1.55; flex: 1; }
.mini-stats { display: grid; grid-template-columns: repeat(2, minmax(0, 1fr)); gap: 8px; }
.mini-stat {
  background: var(--surface-soft); border: 1px solid var(--border);
  border-radius: 10px; padding: 8px 10px;
}
.mini-stat .k { font-size: 11px; color: var(--text-3); }
.mini-stat .v { font-size: 14.5px; font-weight: 800; margin-top: 2px; }
.quota-foot {
  margin-top: 10px; padding-top: 9px; border-top: 1px dashed var(--border);
  font-size: 12px; color: var(--text-2); display: flex; justify-content: space-between; gap: 8px; flex-wrap: wrap;
}
.quota-tag {
  font-weight: 700; color: var(--blue); background: var(--blue-soft);
  padding: 2px 8px; border-radius: 6px; font-size: 11.5px; white-space: nowrap;
}
.layers-table td:nth-child(4), .layers-table td:nth-child(5), .layers-table td:nth-child(6) {
  text-align: left; white-space: normal; min-width: 140px; font-size: 12.5px; color: var(--text-2);
}
.layers-table th:nth-child(4), .layers-table th:nth-child(5), .layers-table th:nth-child(6) { text-align: left; }
.layers-table td:nth-child(2), .layers-table td:nth-child(3),
.layers-table th:nth-child(2), .layers-table th:nth-child(3) { text-align: center; }
.layers-note {
  margin-top: 10px; font-size: 12px; color: var(--text-3);
  background: var(--surface-soft); border: 1px solid var(--border); border-radius: 10px; padding: 8px 12px;
}

/* Chart controls & Canvas */
.seg-group { display: inline-flex; background: var(--surface-soft); border: 1px solid var(--border); border-radius: 10px; padding: 3px; gap: 2px; flex-wrap: wrap; }
.seg-btn {
  cursor: pointer; border: none; background: transparent; color: var(--text-2);
  font-size: 12px; font-weight: 600; padding: 5px 10px; border-radius: 7px; transition: all .12s;
}
.seg-btn.active { background: var(--surface); color: var(--blue); box-shadow: 0 1px 3px rgba(0,0,0,0.08); }
.chart-box { position: relative; width: 100%; height: 320px; }
.chart-box.tall { height: 350px; }
.chart-box canvas { width: 100%; height: 100%; display: block; touch-action: pan-y; }
.chart-legend {
  display: flex; flex-wrap: wrap; gap: 14px; font-size: 12px; color: var(--text-2);
  margin: 8px 0 4px;
}
.legend-item { display: inline-flex; align-items: center; gap: 6px; cursor: pointer; user-select: none; }
.legend-item.muted { opacity: 0.35; }
.legend-swatch { width: 14px; height: 3px; border-radius: 2px; display: inline-block; }
.chart-tip {
  position: absolute; pointer-events: none; z-index: 5; display: none;
  background: rgba(15, 23, 42, 0.93); color: #f8fafc;
  padding: 9px 12px; border-radius: 10px; font-size: 12px; line-height: 1.55;
  box-shadow: 0 6px 20px rgba(0,0,0,0.28); min-width: 170px;
}

/* Tables */
.table-wrap { overflow-x: auto; -webkit-overflow-scrolling: touch; }
table { width: 100%; border-collapse: collapse; font-size: 13px; white-space: nowrap; }
th, td { padding: 10px 10px; border-bottom: 1px solid var(--border); text-align: right; }
th { font-size: 12px; color: var(--text-3); font-weight: 600; background: var(--surface-soft); }
th:first-child, td:first-child { text-align: left; }
tbody tr:hover { background: var(--surface-soft); }

/* Accordion rules */
details.rules summary {
  cursor: pointer; font-weight: 700; font-size: 15px; list-style: none;
  display: flex; align-items: center; justify-content: space-between;
}
details.rules summary::-webkit-details-marker { display: none; }
details.rules[open] summary { margin-bottom: 14px; }
.rule-list { display: grid; grid-template-columns: repeat(2, minmax(0, 1fr)); gap: 12px; }
.rule-box {
  background: var(--surface-soft); border: 1px solid var(--border);
  border-radius: 12px; padding: 13px; font-size: 12.5px; color: var(--text-2);
}
.rule-box h4 { margin: 0 0 8px; font-size: 13.5px; color: var(--text); }
.rule-box ul { margin: 0; padding-left: 17px; }
.rule-box li { margin-bottom: 5px; }

footer {
  margin-top: 22px; text-align: center; font-size: 12px; color: var(--text-3); line-height: 1.7;
}
footer a { color: var(--blue); text-decoration: none; }

@media (max-width: 960px) {
  .kpi-grid { grid-template-columns: repeat(2, minmax(0, 1fr)); }
  .kpi-grid .kpi:last-child { grid-column: span 2; }
  .grid-2, .grid-3, .rule-list { grid-template-columns: 1fr; }
  .mini-stats { grid-template-columns: repeat(2, minmax(0, 1fr)); }
  .chart-box { height: 270px; }
  .chart-box.tall { height: 290px; }
}
</style>
</head>
<body>
<div class="wrap">
  <header class="topbar">
    <div class="brand">
      <div class="brand-dot">灯</div>
      <div>
        <h1>五层配置 × 红绿灯决策看板</h1>
        <div class="brand-sub">双创 BIAS<sub>1250</sub> · 红利全收益 · 纳指100 · 黄金ETF(518880) · 短债安全垫</div>
      </div>
    </div>
    <div class="topbar-right">
      <span class="chip num"><span class="chip-live-dot"></span>A股截至 <strong id="hdr-date">--</strong></span>
      <span class="chip num" id="hdr-updated">构建 --</span>
      <button class="btn-icon" id="theme-toggle" type="button">🌙 深色</button>
    </div>
  </header>

  <!-- 1. 主灯：双创狙击红绿灯 -->
  <section class="card hero" id="hero-card">
    <div class="hero-top">
      <div>
        <div class="card-subtitle" style="margin-bottom:6px">主灯 · ① 双创狙击红绿灯（目标配额 30% · 创板/科创各半 ↔ 空仓躺短债）</div>
        <div class="pill" id="main-pill">--</div>
      </div>
      <div class="card-subtitle num" id="main-meta" style="text-align:right">--</div>
    </div>
    <div class="hero-headline" id="main-headline">--</div>
    <div class="hero-reason num" id="main-reason">--</div>
    <div class="vol-banner" id="vol-banner">--</div>

    <div class="gauge-wrap">
      <div class="gauge-labels">
        <span>🟢🟢 极端深坑（加速定投）</span>
        <span>🟢 左侧便宜区（周定投）</span>
        <span>⚪ 观望不动区</span>
        <span>🔴 高位止盈回空仓</span>
      </div>
      <div class="gauge-track">
        <div class="gauge-needle" id="gauge-needle" style="left:50%"></div>
      </div>
      <div class="gauge-ticks num">
        <span style="left:0%">-50%</span>
        <span style="left:10%">-40%</span>
        <span style="left:20%">-30%</span>
        <span style="left:50%">0%</span>
        <span style="left:80%">+30%</span>
        <span style="left:100%">+50%</span>
      </div>
    </div>

    <div class="kpi-grid num" id="main-kpis"></div>
  </section>

  <!-- 2. 三盏副灯（红利 + 纳指 + 黄金） -->
  <section class="grid-3">
    <div class="card">
      <div class="card-title-row" style="margin-bottom:6px">
        <h2 class="card-title" style="font-size:15px">② 红利底仓灯</h2>
        <span class="pill pill-sm" id="div-pill">--</span>
      </div>
      <div class="card-subtitle">H20269 全收益 · 免疫夏季除息假跌</div>
      <div class="sub-desc" id="div-desc">--</div>
      <div class="mini-stats num" id="div-stats"></div>
      <div class="quota-foot"><span class="quota-tag">配额 30%</span><span id="div-action">--</span></div>
    </div>

    <div class="card">
      <div class="card-title-row" style="margin-bottom:6px">
        <h2 class="card-title" style="font-size:15px">③ 纳指 100 温度灯</h2>
        <span class="pill pill-sm" id="ndx-pill">--</span>
      </div>
      <div class="card-subtitle num" id="ndx-sub">纳斯达克100（NDX）</div>
      <div class="sub-desc" id="ndx-desc">--</div>
      <div class="mini-stats num" id="ndx-stats"></div>
      <div class="quota-foot"><span class="quota-tag">配额 15%</span><span id="ndx-action">--</span></div>
    </div>

    <div class="card">
      <div class="card-title-row" style="margin-bottom:6px">
        <h2 class="card-title" style="font-size:15px">④ 黄金抗通胀灯</h2>
        <span class="pill pill-sm" id="gold-pill">--</span>
      </div>
      <div class="card-subtitle num" id="gold-sub">华安黄金ETF（518880 · 人民币）</div>
      <div class="sub-desc" id="gold-desc">--</div>
      <div class="mini-stats num" id="gold-stats"></div>
      <div class="quota-foot"><span class="quota-tag">配额 10%</span><span id="gold-action">--</span></div>
    </div>
  </section>

  <!-- 2.5 五层总览：配额 & 何时行动 -->
  <section class="card">
    <div class="card-title-row">
      <div>
        <h2 class="card-title">🧭 五层总览 · 配额 &amp; 何时行动</h2>
        <div class="card-subtitle">只管这 5 层就够用，防乱、不加杠杆，空仓资金自动停在 ⑤ 短债安全垫</div>
      </div>
      <span class="chip num">目标合计 <strong>100%</strong></span>
    </div>
    <div class="table-wrap">
      <table class="layers-table num">
        <thead>
          <tr>
            <th>层级 / 标的</th>
            <th>目标配额</th>
            <th>当前灯色</th>
            <th>何时买 / 加</th>
            <th>何时卖 / 减</th>
            <th>当前动作</th>
          </tr>
        </thead>
        <tbody id="layers-tbody"></tbody>
      </table>
    </div>
    <div class="layers-note">
      💡 执行纪律：<strong>先配满 ①~⑤ 桶位比例上限，再严格按灯色行动</strong>；每月工资结余先流入 <strong>⑤ 短债安全垫</strong>，每年底检查一次总比例再平衡（如黄金涨超 12% 或纳指涨超 25% 则把超出部分挪回短债/红利）。
    </div>
  </section>

  <!-- 3. 图表一：主灯核心信号历史走势 -->
  <section class="card">
    <div class="card-title-row">
      <div>
        <h2 class="card-title">📈 主灯核心信号走势（可切换视角 & 缩放周期）</h2>
        <div class="card-subtitle">悬停或手指滑动图表查看任意交易日精确数值</div>
      </div>
      <div style="display:flex;gap:8px;flex-wrap:wrap">
        <div class="seg-group" id="c1-metric">
          <button class="seg-btn active" data-val="b1250">去漂移 B1250</button>
          <button class="seg-btn" data-val="rp">价格比值 R_p</button>
          <button class="seg-btn" data-val="rtr">全收益比值通道</button>
        </div>
        <div class="seg-group" id="c1-range">
          <button class="seg-btn" data-val="250">1Y</button>
          <button class="seg-btn" data-val="750">3Y</button>
          <button class="seg-btn active" data-val="1250">5Y</button>
          <button class="seg-btn" data-val="0">全历史</button>
        </div>
      </div>
    </div>
    <div class="chart-box" id="c1-box">
      <canvas id="c1-canvas"></canvas>
      <div class="chart-tip num" id="c1-tip"></div>
    </div>
  </section>

  <!-- 5. 图表二：红利 & 黄金温度雷达（二合一保持页面精简） -->
  <section class="card">
    <div class="card-title-row">
      <div>
        <h2 class="card-title" id="c2-title">🛡️ 红利低波全收益（H20269）买点与过热雷达</h2>
        <div class="card-subtitle" id="c2-sub">绿线 -3% 下方为打折买点；黄线 +10% 偏热轻减（减 25%~30%）；红线 +15% 极端过热重减（留 30%~50% 底仓）</div>
      </div>
      <div style="display:flex;gap:8px;flex-wrap:wrap">
        <div class="seg-group" id="c2-asset">
          <button class="seg-btn active" data-val="hldb">红利 H20269</button>
          <button class="seg-btn" data-val="gold">黄金 518880</button>
        </div>
        <div class="seg-group" id="c2-metric">
          <button class="seg-btn active" data-val="b250">年线乖离 B250</button>
          <button class="seg-btn" data-val="price">净值 &amp; 均线</button>
        </div>
        <div class="seg-group" id="c2-range">
          <button class="seg-btn" data-val="250">1Y</button>
          <button class="seg-btn" data-val="750">3Y</button>
          <button class="seg-btn active" data-val="1250">5Y</button>
          <button class="seg-btn" data-val="0">全历史</button>
        </div>
      </div>
    </div>
    <div class="chart-legend" id="c2-legend" style="display:none"></div>
    <div class="chart-box" id="c2-box">
      <canvas id="c2-canvas"></canvas>
      <div class="chart-tip num" id="c2-tip"></div>
    </div>
  </section>

  <!-- 6. 图表三：13年真实全收益回测对比 -->
  <section class="card">
    <div class="card-title-row">
      <div>
        <h2 class="card-title">🏆 长期真实全收益因果回测（<span id="bt-period">--</span>）</h2>
        <div class="card-subtitle" id="bt-sub">严格 T 日信号 T+1 执行，计入单边 0.15% 摩擦成本，空仓期买入真实中证国债全收益（H11006）</div>
      </div>
      <div style="display:flex;gap:8px;flex-wrap:wrap">
        <div class="seg-group" id="c3-scale">
          <button class="seg-btn active" data-val="linear">线性净值</button>
          <button class="seg-btn" data-val="log">对数坐标</button>
        </div>
        <div class="seg-group" id="c3-range">
          <button class="seg-btn" data-val="250">1Y</button>
          <button class="seg-btn" data-val="750">3Y</button>
          <button class="seg-btn" data-val="1250">5Y</button>
          <button class="seg-btn active" data-val="0">全历史</button>
        </div>
      </div>
    </div>
    <div class="chart-legend" id="c3-legend"></div>
    <div class="chart-box tall" id="c3-box">
      <canvas id="c3-canvas"></canvas>
      <div class="chart-tip num" id="c3-tip"></div>
    </div>
    <div class="table-wrap" style="margin-top:14px">
      <table class="num">
        <thead>
          <tr>
            <th>策略对比（全收益含息口径 · <span id="bt-scope">全历史</span>）</th>
            <th>累计收益</th>
            <th>年化收益</th>
            <th>最大回撤</th>
            <th>年化波动</th>
            <th>夏普比率</th>
            <th>卡玛比率</th>
            <th>平均空仓吃息</th>
          </tr>
        </thead>
        <tbody id="bt-tbody"></tbody>
      </table>
    </div>
  </section>

  <!-- 7. 近 10 个交易日明细 -->
  <section class="card">
    <div class="card-title-row">
      <h2 class="card-title">📅 近 10 个交易日信号记录</h2>
      <span class="card-subtitle">A股涨红跌绿</span>
    </div>
    <div class="table-wrap">
      <table class="num">
        <thead>
          <tr>
            <th>交易日</th>
            <th>创业板指</th>
            <th>科创50</th>
            <th>红利全收益</th>
            <th>黄金 518880</th>
            <th>价格比值 R_p</th>
            <th>去漂移 B1250</th>
            <th>红利 B250</th>
            <th>黄金 B250</th>
            <th>主灯状态</th>
          </tr>
        </thead>
        <tbody id="recent-tbody"></tbody>
      </table>
    </div>
  </section>

  <!-- 8. 极简操作规则速查 -->
  <section class="card">
    <details class="rules">
      <summary>
        <span>📖 极简操作规则速查（仓位上限 &amp; 买卖比例）</span>
        <span style="font-size:12px;color:var(--text-3);font-weight:500;white-space:nowrap;flex-shrink:0">点击展开 / 收起</span>
      </summary>
      <div class="rule-box" style="margin-bottom:12px">
        <strong>参考五层总仓位骨架（目标年化 10%+ 稳健复利 · 坚决不加杠杆）</strong>：<strong>① 双创狙击 30%</strong>（创板/科创各半，无信号躺短债） + <strong>② 红利低波 30%</strong>（现金流底薪） + <strong>③ 纳指100 15%</strong>（全球 AI 成长） + <strong>④ 黄金ETF 10%</strong>（抗通胀/债信稀释保险） + <strong>⑤ 短债安全垫 15%</strong>（1~3 年短债/存单，远离 30Y 超长债，每年底再平衡一次）。
      </div>
      <div class="rule-list">
        <div class="rule-box">
          <h4>1. ① 双创狙击（满仓上限 30%～35%）</h4>
          <ul>
            <li><strong>🟢🟢 深绿加速</strong>：B1250 &lt; -40% 或创业板月线 MA60 &lt; -20% → 周定投翻倍（<strong>2/12 份</strong>，创板/科创各半），打满即止。</li>
            <li><strong>🟢 绿灯吸纳</strong>：B1250 &lt; -30%（历史约前 27% 便宜区，1 年胜率 ~80%）→ 每周买 <strong>1/12 份</strong>，余款全程躺短债。</li>
            <li><strong>⚪ 灰灯观望</strong>：B1250 ∈ [-30%, +30%] → 买 0 / 卖 0，已有份额持有；若 12 周未建完且 B1250 &gt; 0% 则暂停加仓。</li>
            <li><strong>🔴 红灯止盈</strong>：B1250 &gt; +30% → <strong>12 周等额全清至 0%</strong>（每周卖 1/12），全额回归短债/国债空仓吃息。</li>
            <li><strong>⚠️ 波动减速阀</strong>：创业板 20 日波 &gt; 40% 或科创50 &gt; 45% → 严禁一次性梭哈（R_p 仅作辅助核对）。</li>
          </ul>
        </div>
        <div class="rule-box">
          <h4>2. ② 红利低波 H20269（满仓上限 30%～35%）</h4>
          <ul>
            <li>采用<strong>全收益指数 H20269</strong>，免疫 5–7 月除息假跌；超涨分档落袋，平时不做无谓短波段。</li>
            <li><strong>🟢 绿灯打折</strong>：B250 &lt; -3% 或 B60 &lt; -3% → 分 2~4 周补回满仓；若深坑 <strong>B250 &lt; -6%</strong> 可临时借短债多加 5%~10%，反弹回 +5% 吐回短债。</li>
            <li><strong>⚪ 灰灯收租</strong>：B250 ∈ [-3%, +10%] → 满仓不动吃 ~5% 股息。</li>
            <li><strong>🟡 黄灯轻减</strong>：B250 &gt; +10% → 分 2 周卖出红利持仓的 <strong>25%~30%</strong> 转短债（保留 70%~75%）。</li>
            <li><strong>🔴 红灯重减</strong>：B250 &gt; +15% → 再分 2~3 周累计卖掉 <strong>50%~70%</strong>，保留 <strong>30%~50% 底仓</strong>防疯牛踏空。</li>
            <li><strong>🔄 减仓后阶梯回买</strong>：跌回年线 <strong>B250 &lt; 0%</strong> 先接回卖出量的一半，跌进 <strong>&lt; -3%</strong> 绿灯接回满仓。</li>
          </ul>
        </div>
        <div class="rule-box">
          <h4>3. ③ 纳指 100（目标上限 15%～20%）</h4>
          <ul>
            <li><strong>🟢 绿灯舒适区</strong>：B60 &lt; 0% 或 B250 &lt; +5% → 坚持周/月定投收集低价筹码。</li>
            <li><strong>⚪ 灰灯正常区</strong>：按原节奏稳步定投至目标仓位，不主观猜顶。</li>
            <li><strong>🟡 黄灯偏热区</strong>：B250 &gt; +25% → <strong>暂停新增定投</strong>，老底仓继续持有不追高。</li>
            <li><strong>🔄 年度再平衡</strong>：每年底检查一次，若纳指涨超总资产 <strong>25%</strong>，把超出的 5% 止盈挪回短债/红利。</li>
          </ul>
        </div>
        <div class="rule-box">
          <h4>4. ④ 黄金 ETF（5%~10%，趋势+两步清仓B2） &amp; ⑤ 短债安全垫（10%~15%）</h4>
          <ul>
            <li><strong>黄金定位</strong>：人民币 518880 / 联接 A（000216 / 002610）；<strong>黄金无股息锚，不左侧抄底接飞刀</strong>（20 年 XAU 在 B250&lt;-10% 买入 1 年胜率仅 21%）。</li>
            <li><strong>🟢 趋势多头进场</strong>：收盘站稳 <strong>MA200 × 1.03</strong> 且 B250 ≤ +25% → 实操建议<strong>分 2 批</strong>（先配 5%，隔约 1 个月仍在通道内再补满至 10%）。</li>
            <li><strong>🟡 一档卖一半</strong>：<strong>B250 &gt; +25%</strong> → 先卖 50% 落袋短债，保留 <strong>50%</strong> 吃趋势鱼尾防踏空。</li>
            <li><strong>🔴 二档全清仓</strong>：<strong>B250 &gt; +30%</strong> → 剩余全卖至 <strong>0%</strong> 躺短债防泡沫急崩。</li>
            <li><strong>🔄 宽阶梯接回（B2）</strong>：仍在多头通道内，降温至 <strong>B250 &lt; +15%</strong> 先接回 <strong>50%</strong>，回落至 <strong>B250 &lt; +5%</strong> 附近年线再接满 <strong>100%</strong>。</li>
            <li><strong>⚪ 偏空避熊</strong>：跌破 <strong>MA200 × 0.97</strong> → 全清躺短债（防黑天鹅最多留 2%~3% 观察仓），等重新站稳上轨再跟进。</li>
            <li><strong>⚠️ 诚实提示（样本外）</strong>：B2 对称两步买卖在 20 年 XAU（含 2008–2023 剔除疯牛样本外）最大回撤与夏普均为稳健最优档（夏普 0.32/0.49），近 3 年 518880 最大回撤压至 -7.5%，代价是在超级疯牛年份（如 2025）会主动让渡部分鱼尾收益换安稳。</li>
            <li><strong>⑤ 短债安全垫</strong>：只配 1~3 年短债 / 同业存单 A 类，<strong>远离 30Y 超长国债与美长债 TLT</strong>；另备 6~12 个月应急生活费。</li>
          </ul>
        </div>
      </div>
    </details>
  </section>

  <footer>
    <div>数据源：深交所国证 / 新浪 / 腾讯（399006、399606、518880）· 中证指数官网（H30269、H20269、000688、000922、H11006）· Yahoo / 腾讯美股（NDX）</div>
    <div>免责声明：本看板仅用于个人定量指标研究与历史数据展示，不构成任何投资建议。市场有风险，投资须谨慎。</div>
  </footer>
</div>

<script>
const APP_DATA = __APP_DATA_JSON__;

(function () {
  const S = APP_DATA.snapshot;
  const SR = APP_DATA.series;
  const BT = APP_DATA.backtest;

  const fmtSign = (v, d = 2, suf = '%') => (v == null ? '--' : (v > 0 ? '+' : '') + v.toFixed(d) + suf);
  const clsChg = (v) => (v == null ? '' : v > 0 ? 'up' : v < 0 ? 'dn' : '');

  // Theme management
  const rootEl = document.documentElement;
  const themeBtn = document.getElementById('theme-toggle');
  function applyTheme(t) {
    rootEl.setAttribute('data-theme', t);
    themeBtn.textContent = t === 'dark' ? '☀️ 浅色' : '🌙 深色';
    localStorage.setItem('fund_theme', t);
    drawAllCharts();
  }
  const savedTheme = localStorage.getItem('fund_theme') || (window.matchMedia('(prefers-color-scheme: dark)').matches ? 'dark' : 'light');
  rootEl.setAttribute('data-theme', savedTheme);
  themeBtn.textContent = savedTheme === 'dark' ? '☀️ 浅色' : '🌙 深色';
  themeBtn.addEventListener('click', () => applyTheme(rootEl.getAttribute('data-theme') === 'dark' ? 'light' : 'dark'));

  // Header
  document.getElementById('hdr-date').textContent = S.trade_date;
  document.getElementById('hdr-updated').textContent = '更新 ' + S.updated_at_bj + ' CST';

  // 1. Hero Main Light
  const ml = S.main_light;
  const heroCard = document.getElementById('hero-card');
  heroCard.classList.add('tone-' + ml.tone);
  const mainPill = document.getElementById('main-pill');
  mainPill.className = 'pill tone-' + ml.tone;
  mainPill.textContent = ml.badge;
  document.getElementById('main-meta').innerHTML =
    `去漂移分位 ${S.metrics.b1250_pct_all}% · 价格比值历史分位 ${S.metrics.rp_pct_all}%`;
  document.getElementById('main-headline').textContent = ml.headline;
  document.getElementById('main-reason').textContent = '判定依据：' + ml.reason;

  const vb = document.getElementById('vol-banner');
  vb.className = 'vol-banner ' + (S.vol_brake.active ? 'active' : 'ok');
  vb.textContent = (S.vol_brake.active ? '⚠️ ' : '✅ ') + S.vol_brake.message;

  // Gauge position (-50% to +50% mapped 1:1 to 0%..100%)
  const clampedB = Math.max(-50, Math.min(50, S.metrics.b1250));
  const needlePct = ((clampedB + 50) / 100) * 100;
  document.getElementById('gauge-needle').style.left = needlePct.toFixed(1) + '%';

  const m = S.metrics;
  const kpis = [
    {
      label: '去漂移比值 B1250',
      val: fmtSign(m.b1250, 2, '%'),
      valCls: m.b1250 < -30 ? 'dn' : m.b1250 > 30 ? 'up' : '',
      sub: `5年均线乖离 · 历史分位 ${m.b1250_pct_all}%`
    },
    {
      label: '传统价格比值 R_p',
      val: m.rp.toFixed(4),
      valCls: m.rp < 0.21 ? 'dn' : m.rp > 0.34 ? 'up' : '',
      sub: `13年分位 ${m.rp_pct_all}% · 近1年 ${m.rp_pct_1y}%`
    },
    {
      label: '创业板指 (399006)',
      val: m.cyb_p.toFixed(2),
      valCls: clsChg(m.cyb_chg),
      sub: `日涨跌 ${fmtSign(m.cyb_chg)} · 20日波 ${S.vol_brake.cyb_vol20}%`
    },
    {
      label: '科创50 (000688)',
      val: m.kc50 != null ? m.kc50.toFixed(2) : '--',
      valCls: clsChg(m.kc50_chg),
      sub: `日涨跌 ${fmtSign(m.kc50_chg)} · 20日波 ${S.vol_brake.kc50_vol20}%`
    },
    {
      label: '创业板月线 MA60 乖离',
      val: fmtSign(m.cyb_m_b60, 2, '%'),
      valCls: m.cyb_m_b60 < -20 ? 'dn' : '',
      sub: `历史 -35% 铁底参考 ≈ ${Math.round(m.cyb_m_floor_pts)} 点`
    }
  ];
  document.getElementById('main-kpis').innerHTML = kpis.map(k => `
    <div class="kpi">
      <div class="kpi-label">${k.label}</div>
      <div class="kpi-val ${k.valCls}">${k.val}</div>
      <div class="kpi-sub">${k.sub}</div>
    </div>
  `).join('');

  // 2. Sub-lights
  const dl = S.div_light;
  const divPill = document.getElementById('div-pill');
  divPill.className = 'pill pill-sm tone-' + dl.tone;
  divPill.textContent = dl.badge;
  document.getElementById('div-desc').textContent = dl.headline;
  document.getElementById('div-stats').innerHTML = [
    ['H20269 全收益', dl.hldb_tr.toFixed(2), clsChg(dl.hldb_tr_chg)],
    ['季线乖离 B60', fmtSign(dl.b60), dl.b60 < -3 ? 'dn' : ''],
    ['年线乖离 B250', fmtSign(dl.b250), dl.b250 < -3 ? 'dn' : dl.b250 > 10 ? 'up' : ''],
    ['近1年全收益', fmtSign(dl.ret_1y), clsChg(dl.ret_1y)],
  ].map(([k, v, c]) => `<div class="mini-stat"><div class="k">${k}</div><div class="v ${c}">${v}</div></div>`).join('');
  document.getElementById('div-action').textContent = S.layers[1].action;

  const nl = S.ndx_light;
  const ndxPill = document.getElementById('ndx-pill');
  ndxPill.className = 'pill pill-sm tone-' + nl.tone;
  ndxPill.textContent = nl.badge;
  document.getElementById('ndx-sub').textContent = `NDX · 美股收盘 ${S.ndx_trade_date}`;
  document.getElementById('ndx-desc').textContent = nl.headline;
  document.getElementById('ndx-stats').innerHTML = [
    ['NDX 点位', nl.close.toFixed(2), clsChg(nl.chg)],
    ['季线乖离 B60', fmtSign(nl.b60), nl.b60 < 0 ? 'dn' : ''],
    ['年线乖离 B250', fmtSign(nl.b250), nl.b250 > 25 ? 'up' : nl.b250 < 5 ? 'dn' : ''],
    ['近1年涨幅', fmtSign(nl.ret_1y), clsChg(nl.ret_1y)],
  ].map(([k, v, c]) => `<div class="mini-stat"><div class="k">${k}</div><div class="v ${c}">${v}</div></div>`).join('');
  document.getElementById('ndx-action').textContent = S.layers[2].action;

  const gl = S.gold_light;
  const goldPill = document.getElementById('gold-pill');
  goldPill.className = 'pill pill-sm tone-' + gl.tone;
  goldPill.textContent = gl.badge;
  document.getElementById('gold-sub').textContent = `华安黄金ETF 518880 · ${S.gold_trade_date}`;
  document.getElementById('gold-desc').textContent = gl.headline;
  document.getElementById('gold-stats').innerHTML = [
    ['518880 收盘', gl.close.toFixed(3), clsChg(gl.chg)],
    ['MA200 偏离', fmtSign(gl.b200), gl.in_trend ? 'up' : 'dn'],
    ['进场轨 (+3%)', gl.up_line.toFixed(3), ''],
    ['年线乖离 B250', fmtSign(gl.b250), gl.b250 > 25 ? 'up' : gl.b250 < -10 ? 'dn' : ''],
  ].map(([k, v, c]) => `<div class="mini-stat"><div class="k">${k}</div><div class="v ${c}">${v}</div></div>`).join('');
  document.getElementById('gold-action').textContent = S.layers[3].action;

  // 2.5 Five-layer overview table
  document.getElementById('layers-tbody').innerHTML = S.layers.map(l => `
    <tr>
      <td><strong>${l.name}</strong><div style="font-size:11.5px;color:var(--text-3);margin-top:2px">${l.symbol}</div></td>
      <td><strong style="font-size:15px;color:var(--blue)">${l.quota}</strong><div style="font-size:11px;color:var(--text-3)">${l.quota_note}</div></td>
      <td><span class="pill pill-sm tone-${l.tone}">${l.light}</span></td>
      <td>${l.when_buy}</td>
      <td>${l.when_sell}</td>
      <td><strong>${l.action}</strong></td>
    </tr>
  `).join('');

  // ── Pure HTML5 Canvas Interactive Line Chart Engine ────────────────────────
  function getThemeColors() {
    const dark = rootEl.getAttribute('data-theme') === 'dark';
    return {
      grid: dark ? '#223047' : '#e6ebf2',
      axis: dark ? '#94a3b8' : '#64748b',
      text: dark ? '#e2e8f0' : '#0f172a',
      cross: dark ? 'rgba(148,163,184,0.45)' : 'rgba(71,85,105,0.40)',
      greenZone: dark ? 'rgba(16,185,129,0.12)' : 'rgba(5,150,105,0.09)',
      deepGreenZone: dark ? 'rgba(16,185,129,0.20)' : 'rgba(4,120,87,0.15)',
      amberZone: dark ? 'rgba(251,191,36,0.12)' : 'rgba(217,119,6,0.09)',
      redZone: dark ? 'rgba(248,113,113,0.14)' : 'rgba(220,38,38,0.10)',
    };
  }

  function setupChart(canvasId, boxId, tipId, getConfig) {
    const canvas = document.getElementById(canvasId);
    const box = document.getElementById(boxId);
    const tip = document.getElementById(tipId);
    let hoverIdx = -1;
    let lastCfg = null;

    function draw() {
      const cfg = getConfig();
      lastCfg = cfg;
      const dpr = window.devicePixelRatio || 1;
      const W = box.clientWidth;
      const H = box.clientHeight;
      if (W <= 0 || H <= 0) return;
      canvas.width = Math.round(W * dpr);
      canvas.height = Math.round(H * dpr);
      const ctx = canvas.getContext('2d');
      ctx.setTransform(dpr, 0, 0, dpr, 0, 0);

      const tc = getThemeColors();
      const pad = { l: 54, r: 16, t: 16, b: 28 };
      const cw = W - pad.l - pad.r;
      const ch = H - pad.t - pad.b;

      const dates = cfg.dates;
      const n = dates.length;
      if (n < 2) return;

      const isLog = !!cfg.logScale;
      const mapVal = (v) => (isLog ? Math.log(Math.max(v, 0.01)) : v);

      let minV = Infinity, maxV = -Infinity;
      for (const s of cfg.series) {
        if (s.hidden) continue;
        for (const v of s.data) {
          if (v != null && isFinite(v)) {
            const mv = mapVal(v);
            if (mv < minV) minV = mv;
            if (mv > maxV) maxV = mv;
          }
        }
      }
      if (cfg.includeValues) {
        for (const v of cfg.includeValues) {
          const mv = mapVal(v);
          if (mv < minV) minV = mv;
          if (mv > maxV) maxV = mv;
        }
      }
      if (!isFinite(minV) || minV === maxV) { minV = 0; maxV = 1; }
      const span = maxV - minV;
      minV -= span * 0.08;
      maxV += span * 0.08;

      const xOf = (i) => pad.l + (i / (n - 1)) * cw;
      const yOf = (v) => pad.t + (1 - (mapVal(v) - minV) / (maxV - minV)) * ch;

      ctx.clearRect(0, 0, W, H);

      // Vertical regime background shading (e.g. gold trend state: hold / trim / cash)
      if (cfg.vBands) {
        for (const vb of cfg.vBands) {
          const x1 = xOf(vb.i0);
          const x2 = xOf(vb.i1);
          if (x2 > x1) {
            ctx.fillStyle = vb.color;
            ctx.fillRect(x1, pad.t, x2 - x1, ch);
          }
        }
      }

      // Shaded bands
      if (cfg.bands) {
        for (const b of cfg.bands) {
          const y1 = Math.max(pad.t, Math.min(pad.t + ch, b.from === '-inf' ? pad.t + ch : yOf(b.from)));
          const y2 = Math.max(pad.t, Math.min(pad.t + ch, b.to === '+inf' ? pad.t : yOf(b.to)));
          const top = Math.min(y1, y2);
          const h = Math.abs(y1 - y2);
          if (h > 0.5) {
            ctx.fillStyle = b.color;
            ctx.fillRect(pad.l, top, cw, h);
          }
        }
      }

      // Horizontal grid & Y labels
      ctx.font = '11px -apple-system, BlinkMacSystemFont, "Segoe UI", sans-serif';
      ctx.textAlign = 'right';
      ctx.textBaseline = 'middle';
      const ticks = 5;
      for (let i = 0; i <= ticks; i++) {
        const frac = i / ticks;
        const y = pad.t + frac * ch;
        const mv = maxV - frac * (maxV - minV);
        const rawV = isLog ? Math.exp(mv) : mv;
        ctx.strokeStyle = tc.grid;
        ctx.lineWidth = 1;
        ctx.beginPath();
        ctx.moveTo(pad.l, y);
        ctx.lineTo(pad.l + cw, y);
        ctx.stroke();
        ctx.fillStyle = tc.axis;
        ctx.fillText(cfg.yFmt(rawV), pad.l - 7, y);
      }

      // Reference lines
      if (cfg.refLines) {
        for (const rl of cfg.refLines) {
          const y = yOf(rl.val);
          if (y >= pad.t && y <= pad.t + ch) {
            ctx.save();
            ctx.strokeStyle = rl.color;
            ctx.lineWidth = rl.width || 1.2;
            ctx.setLineDash(rl.dash || [5, 4]);
            ctx.beginPath();
            ctx.moveTo(pad.l, y);
            ctx.lineTo(pad.l + cw, y);
            ctx.stroke();
            if (rl.label) {
              ctx.font = '600 10.5px -apple-system, BlinkMacSystemFont, sans-serif';
              const tw = ctx.measureText(rl.label).width;
              const lx = pad.l + cw - tw - 10;
              const ly = rl.below ? y + 3 : y - 16;
              ctx.fillStyle = rootEl.getAttribute('data-theme') === 'dark' ? 'rgba(17,24,39,0.82)' : 'rgba(255,255,255,0.84)';
              ctx.fillRect(lx, ly, tw + 8, 14);
              ctx.fillStyle = rl.color;
              ctx.textAlign = 'right';
              ctx.textBaseline = 'top';
              ctx.fillText(rl.label, pad.l + cw - 6, ly + 1);
            }
            ctx.restore();
          }
        }
      }

      // X axis date labels
      ctx.fillStyle = tc.axis;
      ctx.textAlign = 'center';
      ctx.textBaseline = 'top';
      ctx.font = '11px -apple-system, BlinkMacSystemFont, sans-serif';
      const xCount = W < 520 ? 4 : 6;
      for (let i = 0; i <= xCount; i++) {
        const idx = Math.min(n - 1, Math.round((i / xCount) * (n - 1)));
        const x = xOf(idx);
        const lbl = dates[idx].slice(0, 7);
        ctx.fillText(lbl, Math.max(pad.l + 24, Math.min(pad.l + cw - 24, x)), pad.t + ch + 8);
      }

      // Plot series
      for (const s of cfg.series) {
        if (s.hidden) continue;
        ctx.save();
        ctx.strokeStyle = s.color;
        ctx.lineWidth = s.width || 2;
        if (s.dash) ctx.setLineDash(s.dash);
        ctx.beginPath();
        let started = false;
        for (let i = 0; i < n; i++) {
          const v = s.data[i];
          if (v == null || !isFinite(v)) { started = false; continue; }
          const x = xOf(i), y = yOf(v);
          if (!started) { ctx.moveTo(x, y); started = true; }
          else ctx.lineTo(x, y);
        }
        ctx.stroke();
        ctx.restore();
      }

      // Optional event markers (buy / trim / exit signal dots)
      if (cfg.markers) {
        for (const mk of cfg.markers) {
          if (mk.idx < 0 || mk.idx >= n || mk.val == null || !isFinite(mk.val)) continue;
          const mx = xOf(mk.idx), my = yOf(mk.val);
          ctx.beginPath();
          ctx.fillStyle = mk.color;
          ctx.arc(mx, my, 4.5, 0, Math.PI * 2);
          ctx.fill();
          ctx.strokeStyle = '#fff';
          ctx.lineWidth = 1.6;
          ctx.stroke();
        }
      }

      // Hover crosshair + dots
      if (hoverIdx >= 0 && hoverIdx < n) {
        const hx = xOf(hoverIdx);
        ctx.save();
        ctx.strokeStyle = tc.cross;
        ctx.lineWidth = 1;
        ctx.setLineDash([3, 3]);
        ctx.beginPath();
        ctx.moveTo(hx, pad.t);
        ctx.lineTo(hx, pad.t + ch);
        ctx.stroke();
        ctx.restore();

        const lines = [`<div style="font-weight:700;margin-bottom:4px;border-bottom:1px solid rgba(255,255,255,0.14);padding-bottom:3px">${dates[hoverIdx]}</div>`];
        for (const s of cfg.series) {
          if (s.hidden) continue;
          const v = s.data[hoverIdx];
          if (v != null && isFinite(v)) {
            const hy = yOf(v);
            ctx.beginPath();
            ctx.fillStyle = s.color;
            ctx.arc(hx, hy, 4, 0, Math.PI * 2);
            ctx.fill();
            ctx.strokeStyle = '#fff';
            ctx.lineWidth = 1.5;
            ctx.stroke();
            lines.push(`<div style="display:flex;justify-content:space-between;gap:12px"><span><span style="display:inline-block;width:8px;height:8px;border-radius:50%;background:${s.color};margin-right:6px"></span>${s.name}</span><strong>${s.fmt ? s.fmt(v) : v}</strong></div>`);
          }
        }
        if (cfg.extraTip) {
          const extra = cfg.extraTip(hoverIdx);
          if (extra) lines.push(`<div style="margin-top:4px;color:#cbd5e1;font-size:11px">${extra}</div>`);
        }
        tip.innerHTML = lines.join('');
        tip.style.display = 'block';
        const tipW = tip.offsetWidth;
        const leftPos = hx + 14 + tipW > W ? Math.max(8, hx - tipW - 14) : hx + 14;
        tip.style.left = leftPos + 'px';
        tip.style.top = '14px';
      } else {
        tip.style.display = 'none';
      }
    }

    function onMove(clientX) {
      if (!lastCfg) return;
      const rect = canvas.getBoundingClientRect();
      const padL = 54, padR = 16;
      const rel = (clientX - rect.left - padL) / (rect.width - padL - padR);
      const n = lastCfg.dates.length;
      if (rel < -0.02 || rel > 1.02) {
        hoverIdx = -1;
      } else {
        hoverIdx = Math.max(0, Math.min(n - 1, Math.round(rel * (n - 1))));
      }
      draw();
    }

    canvas.addEventListener('mousemove', e => onMove(e.clientX));
    canvas.addEventListener('mouseleave', () => { hoverIdx = -1; draw(); });
    canvas.addEventListener('touchstart', e => { if (e.touches[0]) onMove(e.touches[0].clientX); }, { passive: true });
    canvas.addEventListener('touchmove', e => { if (e.touches[0]) onMove(e.touches[0].clientX); }, { passive: true });
    canvas.addEventListener('touchend', () => { hoverIdx = -1; draw(); });

    return draw;
  }

  function sliceArr(arr, n) {
    return n > 0 && arr.length > n ? arr.slice(arr.length - n) : arr;
  }

  function bindSeg(groupId, onChange) {
    const el = document.getElementById(groupId);
    el.querySelectorAll('.seg-btn').forEach(btn => {
      btn.addEventListener('click', () => {
        el.querySelectorAll('.seg-btn').forEach(b => b.classList.remove('active'));
        btn.classList.add('active');
        onChange(btn.getAttribute('data-val'));
      });
    });
  }

  // Chart 1 state
  let c1Metric = 'b1250', c1Range = 1250;
  const drawC1 = setupChart('c1-canvas', 'c1-box', 'c1-tip', () => {
    const tc = getThemeColors();
    const dates = sliceArr(SR.dates, c1Range);
    if (c1Metric === 'b1250') {
      return {
        dates,
        yFmt: v => (v > 0 ? '+' : '') + v.toFixed(0) + '%',
        includeValues: [-45, 35],
        bands: [
          { from: '-inf', to: -40, color: tc.deepGreenZone },
          { from: -40, to: -30, color: tc.greenZone },
          { from: 30, to: '+inf', color: tc.redZone },
        ],
        refLines: [
          { val: 30, color: '#dc2626', label: '红灯止盈 +30%' },
          { val: 0, color: '#94a3b8', dash: [2, 3], width: 1 },
          { val: -30, color: '#059669', label: '绿灯吸纳 -30%' },
          { val: -40, color: '#047857', label: '深绿加速 -40%', below: true },
        ],
        series: [{ name: '去漂移 B1250', data: sliceArr(SR.b1250, c1Range), color: '#2563eb', width: 2.2, fmt: v => fmtSign(v) }],
      };
    } else if (c1Metric === 'rp') {
      return {
        dates,
        yFmt: v => v.toFixed(2),
        includeValues: [0.16, 0.36],
        bands: [
          { from: '-inf', to: 0.18, color: tc.deepGreenZone },
          { from: 0.18, to: 0.21, color: tc.greenZone },
          { from: 0.34, to: '+inf', color: tc.redZone },
        ],
        refLines: [
          { val: 0.34, color: '#dc2626', label: '止盈线 0.34' },
          { val: 0.26, color: '#94a3b8', label: '暂停参考 0.26', dash: [3, 4], width: 1 },
          { val: 0.21, color: '#059669', label: '绿灯线 0.21' },
          { val: 0.18, color: '#047857', label: '深绿线 0.18', below: true },
        ],
        series: [{ name: '价格比值 R_p', data: sliceArr(SR.rp, c1Range), color: '#2563eb', width: 2.2, fmt: v => v.toFixed(4) }],
      };
    } else {
      const rtr = sliceArr(SR.rtr, c1Range);
      const ma = sliceArr(SR.rtr_ma, c1Range);
      const upBand = ma.map(v => (v == null ? null : v * 1.3));
      const dnBand = ma.map(v => (v == null ? null : v * 0.7));
      return {
        dates,
        yFmt: v => v.toFixed(3),
        series: [
          { name: '全收益比值 R_tr', data: rtr, color: '#2563eb', width: 2.2, fmt: v => v.toFixed(4) },
          { name: '5年移动均线 MA1250', data: ma, color: '#64748b', width: 1.5, dash: [5, 4], fmt: v => v.toFixed(4) },
          { name: '+30% 过热上轨', data: upBand, color: '#dc2626', width: 1.2, dash: [3, 3], fmt: v => v.toFixed(4) },
          { name: '-30% 便宜下轨', data: dnBand, color: '#059669', width: 1.2, dash: [3, 3], fmt: v => v.toFixed(4) },
        ],
      };
    }
  });
  bindSeg('c1-metric', v => { c1Metric = v; drawC1(); });
  bindSeg('c1-range', v => { c1Range = Number(v); drawC1(); });

  // Chart 2 state (红利 H20269 / 黄金 518880 二合一雷达)
  let c2Asset = 'hldb', c2Metric = 'b250', c2Range = 1250;
  function setSegActive(groupId, val) {
    const el = document.getElementById(groupId);
    el.querySelectorAll('.seg-btn').forEach(b => {
      b.classList.toggle('active', b.getAttribute('data-val') === val);
    });
  }
  function updateC2Header() {
    const tEl = document.getElementById('c2-title');
    const sEl = document.getElementById('c2-sub');
    const lEl = document.getElementById('c2-legend');
    if (c2Asset === 'hldb') {
      tEl.textContent = '🛡️ 红利低波全收益（H20269）买点与过热雷达';
      sEl.textContent = '绿线 -3% 下方为打折买点；黄线 +10% 偏热轻减（减 25%~30%）；红线 +15% 极端过热重减（留 30%~50% 底仓）';
      lEl.style.display = 'none';
    } else {
      tEl.textContent = '🥇 华安黄金ETF（518880 人民币）趋势通道与两步清仓B2信号图';
      sEl.textContent = '绿底=满仓(100%) · 黄底=半仓缓冲(50%) · 红底=过热清仓(0%) · 灰底=破MA200-3%避熊(0%)；圆点为真实调仓点';
      lEl.style.display = 'flex';
    }
  }
  function buildGoldOverlays(range, valArr) {
    const wArr = sliceArr(SR.gold_w, range);
    const sArr = sliceArr(SR.gold_state, range);
    const n = wArr.length;
    const dark = rootEl.getAttribute('data-theme') === 'dark';
    const bgColor = (st) => {
      if (st === 3) return dark ? 'rgba(16,185,129,0.09)' : 'rgba(5,150,105,0.07)';
      if (st === 2) return dark ? 'rgba(251,191,36,0.13)' : 'rgba(217,119,6,0.10)';
      if (st === 1) return dark ? 'rgba(248,113,113,0.15)' : 'rgba(220,38,38,0.10)';
      return dark ? 'rgba(148,163,184,0.11)' : 'rgba(100,116,139,0.09)';
    };
    const dotColor = (st, prevW, w) => {
      if (w > prevW) return '#059669';
      if (st === 2) return '#d97706';
      if (st === 1) return '#ea580c';
      return '#dc2626';
    };
    const stateLabel = (st) => {
      if (st === 3) return '多头满仓 (100%)';
      if (st === 2) return '半仓缓冲 (50%)';
      if (st === 1) return '二档过热清仓 (0% 躺短债)';
      return '偏空避熊 (0% 躺短债)';
    };
    const vBands = [];
    const markers = [];
    const changeMap = {};
    let curSt = null, curW = null, start = 0;
    for (let i = 0; i < n; i++) {
      const st = sArr[i];
      const w = wArr[i];
      if (st == null || w == null) continue;
      if (curSt === null) { curSt = st; curW = w; start = i; continue; }
      if (st !== curSt) {
        vBands.push({ i0: start, i1: i, color: bgColor(curSt) });
        if (Math.abs(w - curW) > 1e-4) {
          const tag = st === 1 ? '(过热清)' : st === 0 ? '(避熊)' : w > curW ? '(接回)' : '(减半)';
          const txt = `${Math.round(curW * 100)}% → ${Math.round(w * 100)}% ${tag}`;
          markers.push({ idx: i, val: valArr[i], color: dotColor(st, curW, w), text: txt });
          changeMap[i] = txt;
        }
        curSt = st;
        curW = w;
        start = i;
      }
    }
    if (curSt !== null && n > start) {
      vBands.push({ i0: start, i1: n - 1, color: bgColor(curSt) });
    }
    const lEl = document.getElementById('c2-legend');
    lEl.innerHTML = `
      <span class="legend-item" style="cursor:default"><span class="legend-swatch" style="background:rgba(5,150,105,0.5);height:10px;border-radius:2px"></span>满仓(100%)</span>
      <span class="legend-item" style="cursor:default"><span class="legend-swatch" style="background:rgba(217,119,6,0.55);height:10px;border-radius:2px"></span>半仓(50%)</span>
      <span class="legend-item" style="cursor:default"><span class="legend-swatch" style="background:rgba(234,88,12,0.58);height:10px;border-radius:2px"></span>过热清(0%)</span>
      <span class="legend-item" style="cursor:default"><span class="legend-swatch" style="background:rgba(100,116,139,0.45);height:10px;border-radius:2px"></span>避熊(0%)</span>
      <span class="legend-item" style="cursor:default;color:var(--text-3)">· 当前窗口共 <strong>${markers.length}</strong> 次调仓（绿接/黄减半/橘清仓/红避熊）</span>
    `;
    const extraTip = (idx) => {
      const st = sArr[idx];
      if (st == null) return '';
      const sw = changeMap[idx] ? `<br>⚡ 当日切换：<strong>${changeMap[idx]}</strong>` : '';
      return `策略状态：${stateLabel(st)}${sw}`;
    };
    return { vBands, markers, extraTip };
  }
  const drawC2 = setupChart('c2-canvas', 'c2-box', 'c2-tip', () => {
    const tc = getThemeColors();
    const dates = sliceArr(SR.dates, c2Range);
    if (c2Asset === 'hldb') {
      if (c2Metric === 'b250') {
        return {
          dates,
          yFmt: v => (v > 0 ? '+' : '') + v.toFixed(0) + '%',
          includeValues: [-8, 18],
          bands: [
            { from: '-inf', to: -3, color: tc.greenZone },
            { from: 10, to: 15, color: tc.amberZone },
            { from: 15, to: '+inf', color: tc.redZone },
          ],
          refLines: [
            { val: 15, color: '#dc2626', label: '极端重减 +15%' },
            { val: 10, color: '#d97706', label: '偏热轻减 +10%' },
            { val: 0, color: '#94a3b8', dash: [2, 3], width: 1 },
            { val: -3, color: '#059669', label: '打折加仓 -3%', below: true },
          ],
          series: [{ name: '红利全收益 B250', data: sliceArr(SR.hldb_b250, c2Range), color: '#d97706', width: 2.2, fmt: v => fmtSign(v) }],
        };
      } else {
        return {
          dates,
          yFmt: v => Math.round(v).toLocaleString(),
          series: [
            { name: '红利低波全收益 H20269', data: sliceArr(SR.hldb_tr, c2Range), color: '#d97706', width: 2.2, fmt: v => v.toFixed(1) },
            { name: 'MA60 季线', data: sliceArr(SR.hldb_ma60, c2Range), color: '#2563eb', width: 1.4, dash: [4, 3], fmt: v => v.toFixed(1) },
            { name: 'MA250 年线', data: sliceArr(SR.hldb_ma250, c2Range), color: '#059669', width: 1.6, dash: [6, 4], fmt: v => v.toFixed(1) },
          ],
        };
      }
    } else {
      if (c2Metric === 'b250') {
        const gb = sliceArr(SR.gold_b250, c2Range);
        const ov = buildGoldOverlays(c2Range, gb);
        return {
          dates,
          yFmt: v => (v > 0 ? '+' : '') + v.toFixed(0) + '%',
          includeValues: [-12, 35],
          vBands: ov.vBands,
          markers: ov.markers,
          extraTip: ov.extraTip,
          refLines: [
            { val: 30, color: '#dc2626', label: '二档清0% +30%' },
            { val: 25, color: '#d97706', label: '一档留50% +25%' },
            { val: 15, color: '#059669', label: '接回50% +15%', dash: [3, 4], width: 1.1 },
            { val: 5, color: '#0284c7', label: '接满100% +5%', dash: [3, 4], width: 1.1 },
            { val: 0, color: '#94a3b8', dash: [2, 3], width: 1 },
          ],
          series: [{ name: '黄金ETF B250', data: gb, color: '#ca8a04', width: 2.2, fmt: v => fmtSign(v) }],
        };
      } else {
        const gp = sliceArr(SR.gold, c2Range);
        const gma = sliceArr(SR.gold_ma200, c2Range);
        const gup = gma.map(v => (v == null ? null : v * 1.03));
        const gdn = gma.map(v => (v == null ? null : v * 0.97));
        const ov = buildGoldOverlays(c2Range, gp);
        return {
          dates,
          yFmt: v => v.toFixed(2),
          vBands: ov.vBands,
          markers: ov.markers,
          extraTip: ov.extraTip,
          series: [
            { name: '华安黄金ETF 518880', data: gp, color: '#ca8a04', width: 2.2, fmt: v => v.toFixed(3) },
            { name: '进场轨 MA200+3%', data: gup, color: '#059669', width: 1.2, dash: [3, 3], fmt: v => v.toFixed(3) },
            { name: 'MA200 牛熊线', data: gma, color: '#64748b', width: 1.5, dash: [5, 4], fmt: v => v.toFixed(3) },
            { name: '避熊轨 MA200-3%', data: gdn, color: '#dc2626', width: 1.2, dash: [3, 3], fmt: v => v.toFixed(3) },
          ],
        };
      }
    }
  });
  bindSeg('c2-asset', v => {
    c2Asset = v;
    // 切换至黄金时默认展示更直观的 MA200±3% 通道与信号切换点图；红利默认展示 B250 乖离图
    c2Metric = v === 'gold' ? 'price' : 'b250';
    setSegActive('c2-metric', c2Metric);
    updateC2Header();
    drawC2();
  });
  bindSeg('c2-metric', v => { c2Metric = v; drawC2(); });
  bindSeg('c2-range', v => { c2Range = Number(v); drawC2(); });

  // Chart 3: Backtest（1Y/3Y/5Y/全历史 切换：区间内各曲线以区间首日归一为 1.00x，绩效表同步切到区间口径）
  const BT_SUB_FULL = '严格 T 日信号 T+1 执行，计入单边 0.15% 摩擦成本，空仓期买入真实中证国债全收益（H11006）';
  const BT_RANGE_LABEL = { 250: '近1年', 750: '近3年', 1250: '近5年', 0: '全历史' };
  let c3Log = false, c3Range = 0;
  const c3Hidden = { combo: true, gold: true };
  const c3Meta = [
    { key: 'five', name: '五层稳健组合 (30红/30双创/15纳指/10金趋势/15短债)', color: '#2563eb', width: 2.8 },
    { key: 'combo', name: '旧双引擎 (50%红利+50%双创狙击)', color: '#6366f1', width: 1.8, dash: [2, 2] },
    { key: 'sniper', name: '单引擎 · 双创/国债空仓狙击', color: '#059669', width: 2.0 },
    { key: 'hldb', name: '纯红利低波全收益 (H20269)', color: '#d97706', width: 1.8 },
    { key: 'gold_strat', name: '黄金趋势+两步清仓B2 (518880)', color: '#ca8a04', width: 1.8, dash: [6, 3] },
    { key: 'gold', name: '纯黄金ETF死拿基准 (518880)', color: '#a16207', width: 1.4, dash: [2, 3] },
    { key: 'cyb', name: '纯创业板全收益 (399606)', color: '#ef4444', width: 1.4, dash: [4, 3] },
  ];

  // 区间首日在全长数组中的下标（与 sliceArr 同款取尾逻辑；全历史时 off=0）
  function c3Offset() {
    return c3Range > 0 && BT.dates.length > c3Range ? BT.dates.length - c3Range : 0;
  }
  function updateC3Header() {
    const dates = sliceArr(BT.dates, c3Range);
    const label = BT_RANGE_LABEL[c3Range];
    document.getElementById('bt-period').textContent = `${dates[0]} ~ ${dates[dates.length - 1]}`;
    document.getElementById('bt-scope').textContent = label;
    document.getElementById('bt-sub').textContent = c3Range === 0 ? BT_SUB_FULL
      : `${BT_SUB_FULL}；当前为${label}区间视角，各曲线以区间首日归一为 1.00x`;
  }
  function renderBtTable() {
    document.getElementById('bt-tbody').innerHTML = BT.stats_by_range[String(c3Range)].map(r => `
      <tr>
        <td><span style="display:inline-block;width:9px;height:9px;border-radius:50%;background:${r.color};margin-right:7px"></span><strong>${r.name}</strong></td>
        <td class="${clsChg(r.total_ret)}"><strong>${fmtSign(r.total_ret, 1)}</strong></td>
        <td class="${clsChg(r.cagr)}"><strong>${fmtSign(r.cagr, 2)}</strong></td>
        <td class="dn">${r.mdd.toFixed(1)}%</td>
        <td>${r.ann_vol.toFixed(1)}%</td>
        <td><strong>${r.sharpe.toFixed(2)}</strong></td>
        <td>${r.calmar.toFixed(2)}</td>
        <td>${r.cash_pct != null ? r.cash_pct.toFixed(1) + '%' : '0.0%'}</td>
      </tr>
    `).join('');
  }

  const legendEl = document.getElementById('c3-legend');
  function renderLegend() {
    legendEl.innerHTML = c3Meta.map(m => `
      <span class="legend-item ${c3Hidden[m.key] ? 'muted' : ''}" data-key="${m.key}">
        <span class="legend-swatch" style="background:${m.color}"></span>${m.name}
      </span>
    `).join('');
    legendEl.querySelectorAll('.legend-item').forEach(el => {
      el.addEventListener('click', () => {
        const k = el.getAttribute('data-key');
        c3Hidden[k] = !c3Hidden[k];
        renderLegend();
        drawC3();
      });
    });
  }

  const drawC3 = setupChart('c3-canvas', 'c3-box', 'c3-tip', () => {
    const off = c3Offset();
    return {
      dates: BT.dates.slice(off),
      logScale: c3Log,
      yFmt: v => v.toFixed(2) + 'x',
      refLines: [{ val: 1.0, color: '#94a3b8', dash: [2, 3], width: 1 }],
      series: c3Meta.map(m => {
        const full = BT[m.key];
        const base = full[off];   // 全历史时首值恒为 1.0，归一不改变原曲线
        return {
          name: m.name,
          data: full.slice(off).map(v => v / base),
          color: m.color,
          width: m.width,
          dash: m.dash,
          hidden: !!c3Hidden[m.key],
          fmt: v => v.toFixed(3) + 'x (' + fmtSign((v - 1) * 100, 1) + ')',
        };
      }),
      extraTip: idx => `当日狙击仓双创仓位：${BT.sniper_weight[off + idx]}%（其余在国债吃息）`,
    };
  });
  bindSeg('c3-scale', v => { c3Log = (v === 'log'); drawC3(); });
  bindSeg('c3-range', v => { c3Range = Number(v); updateC3Header(); renderBtTable(); drawC3(); });
  renderLegend();
  updateC3Header();
  renderBtTable();

  // Recent 10 days table
  document.getElementById('recent-tbody').innerHTML = S.recent.map(r => `
    <tr>
      <td><strong>${r.date}</strong></td>
      <td>${r.cyb_p.toFixed(2)} <span class="${clsChg(r.cyb_chg)}" style="font-size:11.5px">${fmtSign(r.cyb_chg)}</span></td>
      <td>${r.kc50 != null ? r.kc50.toFixed(2) : '--'} <span class="${clsChg(r.kc50_chg)}" style="font-size:11.5px">${fmtSign(r.kc50_chg)}</span></td>
      <td>${r.hldb_tr.toFixed(2)} <span class="${clsChg(r.hldb_chg)}" style="font-size:11.5px">${fmtSign(r.hldb_chg)}</span></td>
      <td>${r.gold != null ? r.gold.toFixed(3) : '--'} <span class="${clsChg(r.gold_chg)}" style="font-size:11.5px">${r.gold_chg != null ? fmtSign(r.gold_chg) : ''}</span></td>
      <td><strong>${r.rp.toFixed(4)}</strong></td>
      <td class="${r.b1250 < -30 ? 'dn' : r.b1250 > 30 ? 'up' : ''}"><strong>${fmtSign(r.b1250)}</strong></td>
      <td class="${r.hldb_b250 < -3 ? 'dn' : r.hldb_b250 > 10 ? 'up' : ''}">${fmtSign(r.hldb_b250)}</td>
      <td class="${r.gold_b250 > 25 ? 'up' : r.gold_b250 < -10 ? 'dn' : ''}">${r.gold_b250 != null ? fmtSign(r.gold_b250) : '--'}</td>
      <td><span class="pill pill-sm tone-${r.tone}">${r.short}</span></td>
    </tr>
  `).join('');

  function drawAllCharts() {
    drawC1();
    drawC2();
    drawC3();
  }
  window.addEventListener('resize', drawAllCharts);
  drawAllCharts();
})();
</script>
</body>
</html>
"""


def main():
    payload = build_payload()
    # 1. 输出轻量 JSON 快照（供通知脚本或外部读取）
    sig_path = PUBLIC_DIR / "signals.json"
    sig_path.write_text(
        json.dumps(payload["snapshot"], ensure_ascii=False, indent=2),
        encoding="utf-8",
    )

    # 2. 注入完整数据并生成零依赖单文件看板
    compact_json = json.dumps(payload, ensure_ascii=False, separators=(",", ":"))
    html = HTML_TEMPLATE.replace("__APP_DATA_JSON__", compact_json)
    out_html = PUBLIC_DIR / "index.html"
    out_html.write_text(html, encoding="utf-8")

    s = payload["snapshot"]
    print(f"[OK] 生成看板成功: {out_html} ({out_html.stat().st_size / 1024:.1f} KB)")
    print(f"[OK] 生成信号快照: {sig_path}")
    print(f"     最新交易日 : {s['trade_date']} (NDX: {s['ndx_trade_date']} | 黄金: {s['gold_trade_date']})")
    print(f"     主灯状态   : {s['main_light']['badge']} | B1250={s['metrics']['b1250']:+.2f}% | Rp={s['metrics']['rp']:.4f}")
    print(f"     红利副灯   : {s['div_light']['badge']} | B60={s['div_light']['b60']:+.2f}% | B250={s['div_light']['b250']:+.2f}%")
    print(f"     纳指副灯   : {s['ndx_light']['badge']} | B60={s['ndx_light']['b60']:+.2f}% | B250={s['ndx_light']['b250']:+.2f}%")
    print(f"     黄金副灯   : {s['gold_light']['badge']} | 518880={s['gold_light']['close']:.3f} | MA200={s['gold_light']['ma200']:.3f}({s['gold_light']['b200']:+.2f}%) | B250={s['gold_light']['b250']:+.2f}%")
    print("     回测绩效预览:")
    for st in payload["backtest"]["stats"]:
        print(f"       - {st['name']}: 累计 {st['total_ret']:+.1f}% | 年化 {st['cagr']:+.2f}% | 回撤 {st['mdd']:.1f}% | 夏普 {st['sharpe']:.2f}")


if __name__ == "__main__":
    main()
