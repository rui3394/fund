#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
静态交互看板生成器（零外部 CDN 依赖，毫秒级加载）
读取 data/*.csv，计算「1 主灯 + 2 副灯 + 波动减速阀」实时信号与 13 年全收益因果回测，
生成：
  - public/index.html   : 手机/桌面自适应单文件看板（内嵌原生 HTML5 Canvas 交互图表 + localStorage 隐私仓位计算器）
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
    严格因果回测（2013-12-19 至最新收盘，T日收盘信号 -> T+1日生效，单边交易成本 0.15%）：
    对比 4 条全收益净值曲线：
      1. 稳健双引擎：50% 红利低波全收益 + 50% 创业板/国债空仓狙击（每年首交易日再平衡一次）
      2. 单引擎·双创空仓狙击：去漂移 B1250 主灯驱动，绿灯12周分批入场、红灯12周分批离场、空仓全额买中证国债全收益(H11006)
      3. 纯红利低波全收益 (H20269)
      4. 纯创业板全收益 (399606)
    """
    bt = df[df["date"] >= "2013-12-19"].copy().reset_index(drop=True)
    bt["h11006"] = bt["h11006"].ffill().bfill()

    ret_cyb = bt["cyb_tr"].pct_change().fillna(0.0).values
    ret_hldb = bt["hldb_tr"].pct_change().fillna(0.0).values
    ret_bond = bt["h11006"].pct_change().fillna(0.0).values
    b1250 = bt["b1250"].values
    rp = bt["ratio_p"].values
    mb60 = bt["cyb_m_b60_daily"].values
    dates = bt["date"]

    n = len(bt)
    w_cyb = np.zeros(n, dtype=float)  # 狙击仓内创业板权重（剩余 1-w 在国债全收益）
    nav_sniper = np.ones(n, dtype=float)
    nav_cyb = np.ones(n, dtype=float)
    nav_hldb = np.ones(n, dtype=float)

    fee = 0.0015  # 单边 0.15%（含申赎/冲击）
    cur_w = 0.0   # 初始在国债空仓区等待买点
    state_in_buy = False
    state_in_sell = False

    for i in range(1, n):
        # T-1 收盘信号决定 T 日目标权重（每周逢 5 个交易日执行 1/12 份，模拟真实周定投节奏）
        sig_b = b1250[i - 1]
        sig_rp = rp[i - 1]
        sig_mb = mb60[i - 1]

        new_w = cur_w
        is_rebal_day = (i % 5 == 0)

        # 红灯止盈：进入 12 周分批卖出回空仓
        if (np.isfinite(sig_b) and sig_b > 30.0) or sig_rp > 0.34:
            state_in_sell = True
            state_in_buy = False
        elif (np.isfinite(sig_b) and sig_b < -20.0) or sig_rp < 0.21:
            state_in_buy = True
            state_in_sell = False
        elif np.isfinite(sig_b) and sig_b > 0.0 and sig_rp > 0.26:
            # 中途反弹暂停继续加仓（已建仓位继续持有，等待红灯止盈）
            state_in_buy = False

        if is_rebal_day:
            if state_in_sell and cur_w > 0.0:
                new_w = max(0.0, cur_w - 1.0 / 12.0)
                if new_w < 1e-4:
                    new_w = 0.0
                    state_in_sell = False
            elif state_in_buy and cur_w < 1.0:
                step = 2.0 / 12.0 if ((np.isfinite(sig_b) and sig_b < -30.0) or sig_rp < 0.18 or (np.isfinite(sig_mb) and sig_mb < -20.0)) else 1.0 / 12.0
                new_w = min(1.0, cur_w + step)
                if new_w > 1.0 - 1e-4:
                    new_w = 1.0

        turnover = abs(new_w - cur_w)
        cur_w = new_w
        w_cyb[i] = cur_w

        day_ret = cur_w * ret_cyb[i] + (1.0 - cur_w) * ret_bond[i] - turnover * fee
        nav_sniper[i] = nav_sniper[i - 1] * (1.0 + day_ret)
        nav_cyb[i] = nav_cyb[i - 1] * (1.0 + ret_cyb[i])
        nav_hldb[i] = nav_hldb[i - 1] * (1.0 + ret_hldb[i])

    # 稳健双引擎：50% 红利低波全收益 + 50% 双创/国债空仓狙击（每年首交易日再平衡至 50/50）
    nav_combo = np.ones(n, dtype=float)
    sleeve_h = 0.5
    sleeve_s = 0.5
    years_arr = dates.dt.year.values
    for i in range(1, n):
        sleeve_h *= (1.0 + ret_hldb[i])
        s_ret = nav_sniper[i] / nav_sniper[i - 1] - 1.0
        sleeve_s *= (1.0 + s_ret)
        total_v = sleeve_h + sleeve_s
        if years_arr[i] != years_arr[i - 1]:
            delta = abs(sleeve_h - total_v * 0.5)
            total_v -= delta * fee
            sleeve_h = total_v * 0.5
            sleeve_s = total_v * 0.5
        nav_combo[i] = total_v

    avg_cash_sniper = float(np.mean(1.0 - w_cyb))
    avg_cash_combo = avg_cash_sniper * 0.5

    return {
        "start_date": dates.iloc[0].strftime("%Y-%m-%d"),
        "end_date": dates.iloc[-1].strftime("%Y-%m-%d"),
        "dates": [d.strftime("%Y-%m-%d") for d in dates],
        "combo": [round(float(x), 4) for x in nav_combo],
        "sniper": [round(float(x), 4) for x in nav_sniper],
        "hldb": [round(float(x), 4) for x in nav_hldb],
        "cyb": [round(float(x), 4) for x in nav_cyb],
        "sniper_weight": [round(float(x) * 100.0, 1) for x in w_cyb],
        "stats": [
            {"key": "combo", "name": "稳健双引擎（50%红利 + 50%双创空仓狙击）", "color": "#2563EB", **_calc_metrics(pd.Series(nav_combo), dates, cash_ratio=avg_cash_combo)},
            {"key": "sniper", "name": "单引擎 · 双创/国债空仓狙击（B1250）", "color": "#059669", **_calc_metrics(pd.Series(nav_sniper), dates, cash_ratio=avg_cash_sniper)},
            {"key": "hldb", "name": "纯红利低波全收益长持（H20269）", "color": "#D97706", **_calc_metrics(pd.Series(nav_hldb), dates, cash_ratio=0.0)},
            {"key": "cyb", "name": "纯创业板全收益长持（399606）", "color": "#EF4444", **_calc_metrics(pd.Series(nav_cyb), dates, cash_ratio=0.0)},
        ],
    }


def evaluate_main_light(b1250: float, rp: float, mb60: float) -> dict:
    if (b1250 is not None and b1250 > 30.0) or rp > 0.34:
        return {
            "code": "RED",
            "tone": "red",
            "badge": "🔴 红灯 · 高位止盈回空仓",
            "short": "红灯止盈",
            "multiplier": -1,
            "headline": "触发高位过热止盈区，启动 12 周分批卖出双创仓位，全额买回短债/国债进入空仓吃息模式。",
            "reason": f"去漂移 B1250 = {b1250:+.2f}%（> +30%）或价格比值 R_p = {rp:.4f}（> 0.34）",
        }
    if (b1250 is not None and b1250 < -30.0) or rp < 0.18 or (mb60 is not None and mb60 < -20.0):
        return {
            "code": "DEEP_GREEN",
            "tone": "deep-green",
            "badge": "🟢🟢 深绿灯 · 极端深坑加速",
            "short": "深绿加速",
            "multiplier": 2,
            "headline": "双创已跌入历史极低性价比深坑，周定投可翻倍至 2/12 份（50%创业板 + 50%科创50），严守分批纪律不梭哈。",
            "reason": f"去漂移 B1250 = {b1250:+.2f}% / 价格比值 R_p = {rp:.4f} / 月线MA60乖离 = {mb60:+.2f}%",
        }
    if (b1250 is not None and b1250 < -20.0) or rp < 0.21:
        return {
            "code": "GREEN",
            "tone": "green",
            "badge": "🟢 绿灯 · 左侧常态分批吸纳",
            "short": "绿灯定投",
            "multiplier": 1,
            "headline": "双创相对红利处于左侧高性价比区间，按 12 周计划每周执行 1/12 份（50%创业板 + 50%科创50），未买入资金继续躺短债吃息。",
            "reason": f"去漂移 B1250 = {b1250:+.2f}%（< -20%）或价格比值 R_p = {rp:.4f}（< 0.21）",
        }
    if (b1250 is not None and b1250 > 0.0) and rp > 0.26:
        return {
            "code": "GREY_PAUSE",
            "tone": "grey",
            "badge": "⚪ 灰灯 · 中途反弹暂停/持仓观察",
            "short": "灰灯暂停",
            "multiplier": 0,
            "headline": "已脱离左侧便宜区：若 12 周定投尚未建完则暂停余下加仓（余款留短债吃息）；已建双创份额继续持有，等待红灯止盈。",
            "reason": f"去漂移 B1250 = {b1250:+.2f}%（> 0%）且价格比值 R_p = {rp:.4f}（> 0.26）",
        }
    return {
        "code": "GREY",
        "tone": "grey",
        "badge": "⚪ 灰灯 · 中性观望不动区",
        "short": "灰灯观望",
        "multiplier": 0,
        "headline": "处于中性观望区，按兵不动：已有双创仓位继续持有，空仓资金继续躺短债/货基吃息，避免无意义折腾。",
        "reason": f"去漂移 B1250 = {b1250:+.2f}%（介于 -20% ~ +30%）且价格比值 R_p = {rp:.4f}",
    }


def evaluate_dividend_light(b60: float, b250: float, rp: float) -> dict:
    if b250 > 15.0 or b60 > 10.0:
        return {
            "code": "RED",
            "tone": "red",
            "badge": "🔴 过热减仓区",
            "headline": "红利低波全收益已显著偏离年线/季线过热区（历史 B250 > +15% 次年胜率骤降至 46.7%），建议分批减仓 30%~50% 转入短债落袋，保留收息底仓。",
        }
    if b60 < -3.0 or b250 < -3.0 or rp > 0.34:
        return {
            "code": "GREEN",
            "tone": "green",
            "badge": "🟢 打折加仓区",
            "headline": "红利低波全收益回踩均线下方打折区间（历史次年正收益胜率 78%~86%），可逢低分批补仓收息底仓。",
        }
    return {
        "code": "GREY",
        "tone": "grey",
        "badge": "⚪ 安心长持收租",
        "headline": "红利低波全收益处于温和健康区间，安心长持吃 ~5% 股息，不做无谓短线波段（基于全收益指数，免疫夏季除息假跌）。",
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


def build_payload() -> dict:
    cyb_p = _read_csv("399006").rename(columns={"close": "cyb_p"})
    cyb_tr = _read_csv("399606").rename(columns={"close": "cyb_tr"})
    hldb_p = _read_csv("H30269").rename(columns={"close": "hldb_p"})
    hldb_tr = _read_csv("H20269").rename(columns={"close": "hldb_tr"})
    kc50 = _read_csv("000688").rename(columns={"close": "kc50"})
    csidiv = _read_csv("000922").rename(columns={"close": "csidiv"})
    h11006 = _read_csv("H11006").rename(columns={"close": "h11006"})
    ndx = _read_csv("NDX").rename(columns={"close": "ndx"})

    df = (
        cyb_p.merge(cyb_tr, on="date")
        .merge(hldb_p, on="date")
        .merge(hldb_tr, on="date")
        .merge(kc50, on="date", how="left")
        .merge(csidiv, on="date", how="left")
        .merge(h11006, on="date", how="left")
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
            "rp": round(float(r["ratio_p"]), 4),
            "b1250": round(float(r["b1250"]), 2),
            "hldb_b250": round(float(r["hldb_tr_b250"]), 2),
            "tone": ml["tone"],
            "short": ml["short"],
        })

    # 图表时间序列（从 2011-06-01 起，b1250 已有满 1 年最小窗口，保证曲线干净）
    chart_df = df[df["date"] >= "2011-06-01"].copy().reset_index(drop=True)
    bt_data = run_backtest(df)

    now_bj = (datetime.utcnow() + timedelta(hours=8)).strftime("%Y-%m-%d %H:%M")

    snapshot = {
        "updated_at_bj": now_bj,
        "trade_date": last["date"].strftime("%Y-%m-%d"),
        "ndx_trade_date": ndx_last["date"].strftime("%Y-%m-%d"),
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
    }

    return {"snapshot": snapshot, "series": series_payload, "backtest": bt_data}


HTML_TEMPLATE = r"""<!DOCTYPE html>
<html lang="zh-CN">
<head>
<meta charset="UTF-8" />
<meta name="viewport" content="width=device-width, initial-scale=1.0, viewport-fit=cover" />
<title>双创 × 红利低波 · 红绿灯决策看板</title>
<meta name="description" content="去漂移全收益比值 BIAS1250 + 红利低波全收益 + 纳指100 三维红绿灯每日自动更新看板" />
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
    #047857 0%, #059669 18%, #10b981 30%,
    #94a3b8 31%, #cbd5e1 76%,
    #ef4444 78%, #dc2626 100%);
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

/* Two Sub-lights */
.grid-2 { display: grid; grid-template-columns: repeat(2, minmax(0, 1fr)); gap: 16px; margin-bottom: 16px; }
.grid-2 .card { margin-bottom: 0; }
.sub-desc { font-size: 13.5px; color: var(--text-2); margin: 10px 0 14px; line-height: 1.55; }
.mini-stats { display: grid; grid-template-columns: repeat(4, minmax(0, 1fr)); gap: 8px; }
.mini-stat {
  background: var(--surface-soft); border: 1px solid var(--border);
  border-radius: 10px; padding: 8px 10px;
}
.mini-stat .k { font-size: 11px; color: var(--text-3); }
.mini-stat .v { font-size: 15px; font-weight: 800; margin-top: 2px; }

/* Calculator & 12-week Checklist */
.privacy-tag {
  font-size: 11.5px; color: var(--green); background: var(--green-soft);
  padding: 3px 10px; border-radius: 999px; font-weight: 600;
}
.calc-grid { display: grid; grid-template-columns: 1.05fr 1.25fr; gap: 18px; align-items: start; }
.field-row { display: grid; grid-template-columns: 1fr 1fr; gap: 10px; margin-bottom: 12px; align-items: end; }
.field label { display: block; font-size: 12px; color: var(--text-3); margin-bottom: 5px; font-weight: 600; }
.field input[type="number"] {
  width: 100%; padding: 9px 11px; border-radius: 10px; font-size: 15px; font-weight: 700;
  border: 1px solid var(--border); background: var(--surface-soft); color: var(--text);
  outline: none;
}
.field input[type="number"]:focus { border-color: var(--blue); }
.range-row { margin-bottom: 12px; }
.range-head { display: flex; justify-content: space-between; font-size: 12px; color: var(--text-2); margin-bottom: 4px; font-weight: 600; }
input[type="range"] { width: 100%; accent-color: var(--blue); cursor: pointer; }

.calc-result {
  background: var(--surface-soft); border: 1px solid var(--border);
  border-radius: 12px; padding: 14px;
}
.calc-action-title { font-size: 12px; color: var(--text-3); margin-bottom: 6px; }
.calc-big { font-size: 24px; font-weight: 800; color: var(--blue); margin-bottom: 6px; }
.calc-split { font-size: 13px; color: var(--text-2); display: flex; flex-wrap: wrap; gap: 10px; }
.calc-split span {
  background: var(--surface); border: 1px solid var(--border);
  border-radius: 8px; padding: 4px 10px; font-weight: 600;
}

.checklist-head {
  display: flex; align-items: center; justify-content: space-between; gap: 8px;
  margin-bottom: 8px; font-size: 13px; font-weight: 700;
}
.progress-bar { height: 7px; border-radius: 999px; background: var(--border); overflow: hidden; margin-bottom: 10px; }
.progress-fill { height: 100%; background: linear-gradient(90deg, #059669, #2563eb); transition: width .2s; }
.week-grid { display: grid; grid-template-columns: repeat(4, minmax(0, 1fr)); gap: 7px; }
.week-btn {
  cursor: pointer; text-align: left; padding: 8px 9px; border-radius: 10px;
  border: 1px solid var(--border); background: var(--surface-soft); color: var(--text-2);
  font-size: 12px; transition: all .15s;
}
.week-btn:hover { border-color: var(--blue); }
.week-btn.done {
  background: var(--green-soft); border-color: rgba(5,150,105,0.45); color: var(--green);
}
.week-btn .w-title { font-weight: 700; display: flex; justify-content: space-between; }
.week-btn .w-date { font-size: 10.5px; color: var(--text-3); margin-top: 2px; min-height: 14px; }
.btn-link {
  background: none; border: none; color: var(--text-3); font-size: 12px;
  cursor: pointer; text-decoration: underline; padding: 0; white-space: nowrap; flex-shrink: 0;
}
.btn-link:hover { color: var(--red); }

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
.rule-list { display: grid; grid-template-columns: repeat(3, minmax(0, 1fr)); gap: 12px; }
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

@media (max-width: 900px) {
  .kpi-grid { grid-template-columns: repeat(2, minmax(0, 1fr)); }
  .kpi-grid .kpi:last-child { grid-column: span 2; }
  .grid-2, .calc-grid, .rule-list { grid-template-columns: 1fr; }
  .mini-stats { grid-template-columns: repeat(2, minmax(0, 1fr)); }
  .week-grid { grid-template-columns: repeat(3, minmax(0, 1fr)); }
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
        <h1>双创 × 红利低波 · 红绿灯决策看板</h1>
        <div class="brand-sub">去漂移全收益 BIAS<sub>1250</sub> + 红利全收益 + 纳指100 · 每交易日自动更新</div>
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
        <div class="card-subtitle" style="margin-bottom:6px">主灯 · 双创狙击红绿灯（创业板指 / 科创50 ↔ 短债空仓区）</div>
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
        <span style="left:0%">-45%</span>
        <span style="left:16.7%">-30%</span>
        <span style="left:27.8%">-20%</span>
        <span style="left:50%">0%</span>
        <span style="left:83.3%">+30%</span>
        <span style="left:100%">+45%</span>
      </div>
    </div>

    <div class="kpi-grid num" id="main-kpis"></div>
  </section>

  <!-- 2. 两盏副灯 -->
  <section class="grid-2">
    <div class="card">
      <div class="card-title-row">
        <h2 class="card-title">副灯一 · 红利底仓三色灯</h2>
        <span class="pill pill-sm" id="div-pill">--</span>
      </div>
      <div class="card-subtitle">锚定中证红利低波全收益（H20269），免疫夏季除息假跌</div>
      <div class="sub-desc" id="div-desc">--</div>
      <div class="mini-stats num" id="div-stats"></div>
    </div>

    <div class="card">
      <div class="card-title-row">
        <h2 class="card-title">副灯二 · 纳指 100 定投温度灯</h2>
        <span class="pill pill-sm" id="ndx-pill">--</span>
      </div>
      <div class="card-subtitle num" id="ndx-sub">纳斯达克100指数（NDX）</div>
      <div class="sub-desc" id="ndx-desc">--</div>
      <div class="mini-stats num" id="ndx-stats"></div>
    </div>
  </section>

  <!-- 3. 隐私安全：纯浏览器本地仓位计算器 & 12周打卡 -->
  <section class="card">
    <div class="card-title-row">
      <h2 class="card-title">🧮 我的双创分批计算器 & 12 周执行打卡</h2>
      <span class="privacy-tag">🔒 仅存于当前浏览器 localStorage，零上传</span>
    </div>
    <div class="calc-grid">
      <div>
        <div class="field-row">
          <div class="field">
            <label for="inp-budget">本轮双创狙击总预算（元）</label>
            <input id="inp-budget" type="number" min="1000" step="1000" value="100000" />
          </div>
          <div class="field">
            <label for="inp-weeks">计划分批周数（默认 12 周）</label>
            <input id="inp-weeks" type="number" min="4" max="24" step="1" value="12" />
          </div>
        </div>
        <div class="range-row">
          <div class="range-head num">
            <span>创业板占比：<strong id="lbl-cyb-pct">50%</strong></span>
            <span>科创50占比：<strong id="lbl-kc-pct">50%</strong></span>
          </div>
          <input id="inp-split" type="range" min="0" max="100" step="5" value="50" />
        </div>
        <div class="calc-result">
          <div class="calc-action-title" id="calc-action-title">结合今日主灯信号，本周建议执行：</div>
          <div class="calc-big num" id="calc-weekly-total">--</div>
          <div class="calc-split num" id="calc-split-detail"></div>
        </div>
      </div>

      <div>
        <div class="checklist-head">
          <span id="chk-summary" class="num">本轮已完成 0 / 12 周</span>
          <button class="btn-link" id="chk-reset" type="button">重置打卡记录</button>
        </div>
        <div class="progress-bar"><div class="progress-fill" id="chk-bar" style="width:0%"></div></div>
        <div class="week-grid" id="week-grid"></div>
      </div>
    </div>
  </section>

  <!-- 4. 图表一：主灯核心信号历史走势 -->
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

  <!-- 5. 图表二：红利低波全收益过热/打折雷达 -->
  <section class="card">
    <div class="card-title-row">
      <div>
        <h2 class="card-title">🛡️ 红利低波全收益（H20269）买点与过热雷达</h2>
        <div class="card-subtitle">绿色线 -3% 以下为高胜率打折区；红色线 +15% 以上为历史过热减仓区</div>
      </div>
      <div style="display:flex;gap:8px;flex-wrap:wrap">
        <div class="seg-group" id="c2-metric">
          <button class="seg-btn active" data-val="b250">年线乖离 B250</button>
          <button class="seg-btn" data-val="price">全收益净值 & 均线</button>
        </div>
        <div class="seg-group" id="c2-range">
          <button class="seg-btn" data-val="250">1Y</button>
          <button class="seg-btn" data-val="750">3Y</button>
          <button class="seg-btn active" data-val="1250">5Y</button>
          <button class="seg-btn" data-val="0">全历史</button>
        </div>
      </div>
    </div>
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
        <div class="card-subtitle">严格 T 日信号 T+1 执行，计入单边 0.15% 摩擦成本，空仓期买入真实中证国债全收益（H11006）</div>
      </div>
      <div class="seg-group" id="c3-scale">
        <button class="seg-btn active" data-val="linear">线性净值</button>
        <button class="seg-btn" data-val="log">对数坐标</button>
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
            <th>策略对比（全收益含息口径）</th>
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
            <th>价格比值 R_p</th>
            <th>去漂移 B1250</th>
            <th>红利 B250</th>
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
        <span>📖 极简操作规则速查（防过拟合宽阈值版）</span>
        <span style="font-size:12px;color:var(--text-3);font-weight:500;white-space:nowrap;flex-shrink:0">点击展开 / 收起</span>
      </summary>
      <div class="rule-list">
        <div class="rule-box">
          <h4>1. 主灯 · 双创空仓狙击红绿灯</h4>
          <ul>
            <li><strong>深绿灯</strong>：去漂移 B1250 &lt; -30% 或 R_p &lt; 0.18 或 创业板月线MA60乖离 &lt; -20% → 周定投翻倍（2/12 份）。</li>
            <li><strong>绿灯</strong>：B1250 &lt; -20% 或 R_p &lt; 0.21 → 每周定投 1/12 份双创（50%创业板 + 50%科创50），余款躺短债。</li>
            <li><strong>灰灯</strong>：其余中性区 → 按兵不动；若 12 周未建完且 B1250 &gt; 0% &amp; R_p &gt; 0.26 则暂停加仓。</li>
            <li><strong>红灯</strong>：B1250 &gt; +30% 或 R_p &gt; 0.34 → 12 周分批清仓双创，全额回归短债/国债空仓吃息。</li>
            <li><strong>波动减速阀</strong>：创业板 20 日年化波动 &gt; 40% 或科创50 &gt; 45% → 严禁一次性梭哈。</li>
          </ul>
        </div>
        <div class="rule-box">
          <h4>2. 副灯一 · 红利底仓三色灯（H20269）</h4>
          <ul>
            <li>使用<strong>全收益指数 H20269</strong> 判定，彻底消除 5–7 月分红除息带来的“假跌破均线”噪音。</li>
            <li><strong>绿灯打折</strong>：B60 &lt; -3% 或 B250 &lt; -3% 或 R_p &gt; 0.34 → 逢低补仓收息底仓。</li>
            <li><strong>灰灯收租</strong>：温和区间内躺平拿 ~5% 股息，不做无谓短线波段。</li>
            <li><strong>红灯减仓</strong>：B250 &gt; +15% 或 B60 &gt; +10% → 分批减仓 30%~50% 转短债落袋。</li>
          </ul>
        </div>
        <div class="rule-box">
          <h4>3. 副灯二 · 纳指 100 定投温度灯</h4>
          <ul>
            <li><strong>绿灯舒适区</strong>：B60 &lt; 0% 或 B250 &lt; +5% → 回调期坚持定投收集低价筹码。</li>
            <li><strong>灰灯正常区</strong>：按原有周/月节奏正常定投，不主观猜顶。</li>
            <li><strong>黄灯偏热区</strong>：B250 &gt; +25% → 底仓继续持有，不额外追高加码。</li>
          </ul>
        </div>
      </div>
    </details>
  </section>

  <footer>
    <div>数据源：深交所国证指数 / 新浪 / 腾讯（399006、399606）· 中证指数官网（H30269、H20269、000688、000922、H11006）· Yahoo / 腾讯美股（NDX）</div>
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
  const fmtMoney = (v) => '¥' + Math.round(v).toLocaleString('zh-CN');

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

  // Gauge position (-45% to +45% mapped to 0%..100%)
  const clampedB = Math.max(-45, Math.min(45, S.metrics.b1250));
  const needlePct = ((clampedB + 45) / 90) * 100;
  document.getElementById('gauge-needle').style.left = needlePct.toFixed(1) + '%';

  const m = S.metrics;
  const kpis = [
    {
      label: '去漂移比值 B1250',
      val: fmtSign(m.b1250, 2, '%'),
      valCls: m.b1250 < -20 ? 'dn' : m.b1250 > 30 ? 'up' : '',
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
    ['季线乖离 B60', fmtSign(dl.b60), dl.b60 < -3 ? 'dn' : dl.b60 > 10 ? 'up' : ''],
    ['年线乖离 B250', fmtSign(dl.b250), dl.b250 < -3 ? 'dn' : dl.b250 > 15 ? 'up' : ''],
    ['近1年全收益', fmtSign(dl.ret_1y), clsChg(dl.ret_1y)],
  ].map(([k, v, c]) => `<div class="mini-stat"><div class="k">${k}</div><div class="v ${c}">${v}</div></div>`).join('');

  const nl = S.ndx_light;
  const ndxPill = document.getElementById('ndx-pill');
  ndxPill.className = 'pill pill-sm tone-' + nl.tone;
  ndxPill.textContent = nl.badge;
  document.getElementById('ndx-sub').textContent = `纳斯达克100指数（NDX）· 美股收盘 ${S.ndx_trade_date}`;
  document.getElementById('ndx-desc').textContent = nl.headline;
  document.getElementById('ndx-stats').innerHTML = [
    ['NDX 点位', nl.close.toFixed(2), clsChg(nl.chg)],
    ['季线乖离 B60', fmtSign(nl.b60), nl.b60 < 0 ? 'dn' : ''],
    ['年线乖离 B250', fmtSign(nl.b250), nl.b250 > 25 ? 'up' : nl.b250 < 5 ? 'dn' : ''],
    ['近1年涨幅', fmtSign(nl.ret_1y), clsChg(nl.ret_1y)],
  ].map(([k, v, c]) => `<div class="mini-stat"><div class="k">${k}</div><div class="v ${c}">${v}</div></div>`).join('');

  // 3. Privacy-safe localStorage Calculator & Checklist
  const STORE_KEY = 'fund_signal_dca_v1';
  let store = { budget: 100000, weeks: 12, cybPct: 50, checks: {} };
  try {
    const raw = localStorage.getItem(STORE_KEY);
    if (raw) store = Object.assign(store, JSON.parse(raw));
  } catch (e) {}

  const inpBudget = document.getElementById('inp-budget');
  const inpWeeks = document.getElementById('inp-weeks');
  const inpSplit = document.getElementById('inp-split');
  inpBudget.value = store.budget;
  inpWeeks.value = store.weeks;
  inpSplit.value = store.cybPct;

  function saveStore() {
    try { localStorage.setItem(STORE_KEY, JSON.stringify(store)); } catch (e) {}
  }

  function renderCalc() {
    const budget = Math.max(1000, Number(inpBudget.value) || 100000);
    const weeks = Math.max(4, Math.min(24, Math.round(Number(inpWeeks.value) || 12)));
    const cybPct = Number(inpSplit.value);
    const kcPct = 100 - cybPct;
    store.budget = budget; store.weeks = weeks; store.cybPct = cybPct;
    saveStore();

    document.getElementById('lbl-cyb-pct').textContent = cybPct + '%';
    document.getElementById('lbl-kc-pct').textContent = kcPct + '%';

    const baseWeekly = budget / weeks;
    const mult = ml.multiplier;
    const actTitle = document.getElementById('calc-action-title');
    const bigEl = document.getElementById('calc-weekly-total');
    const splitEl = document.getElementById('calc-split-detail');

    if (mult > 0) {
      const amt = baseWeekly * mult;
      const cybAmt = amt * (cybPct / 100);
      const kcAmt = amt * (kcPct / 100);
      actTitle.textContent = mult === 2
        ? `今日主灯【深绿灯加速 2×】，本周建议分批买入（${mult}/${weeks} 份）：`
        : `今日主灯【绿灯常态 1×】，本周建议分批买入（1/${weeks} 份）：`;
      bigEl.style.color = 'var(--green)';
      bigEl.textContent = fmtMoney(amt) + ' / 周';
      splitEl.innerHTML = `
        <span>创业板：${fmtMoney(cybAmt)}</span>
        <span>科创50：${fmtMoney(kcAmt)}</span>
        <span>单份基准：${fmtMoney(baseWeekly)}</span>
      `;
    } else if (mult === 0) {
      actTitle.textContent = '今日主灯【灰灯观望/暂停】，本周建议执行：';
      bigEl.style.color = 'var(--grey)';
      bigEl.textContent = '¥0（暂停加仓，安心躺短债）';
      splitEl.innerHTML = `<span>已建双创份额：继续持有</span><span>基准单份参考：${fmtMoney(baseWeekly)}</span>`;
    } else {
      actTitle.textContent = `今日主灯【红灯止盈】，本周建议分批卖出（1/${weeks} 份）：`;
      bigEl.style.color = 'var(--red)';
      bigEl.textContent = `卖出 1/${weeks} 已有双创份额 → 买回短债`;
      splitEl.innerHTML = `<span>按当前双创总市值 ÷ ${weeks} 份等额卖出</span>`;
    }

    // Checklist
    const grid = document.getElementById('week-grid');
    let doneCnt = 0;
    const html = [];
    for (let i = 1; i <= weeks; i++) {
      const k = 'w' + i;
      const dt = store.checks[k];
      if (dt) doneCnt++;
      html.push(`
        <button type="button" class="week-btn ${dt ? 'done' : ''}" data-wk="${k}">
          <div class="w-title"><span>第 ${i} 周</span><span>${dt ? '✓' : '○'}</span></div>
          <div class="w-date num">${dt || '未执行'}</div>
        </button>
      `);
    }
    grid.innerHTML = html.join('');
    const pct = (doneCnt / weeks) * 100;
    const invested = Math.min(budget, doneCnt * baseWeekly);
    const remain = Math.max(0, budget - invested);
    document.getElementById('chk-summary').textContent =
      `已完成 ${doneCnt} / ${weeks} 周（估算已投 ${fmtMoney(invested)} · 余款躺短债 ${fmtMoney(remain)}）`;
    document.getElementById('chk-bar').style.width = pct.toFixed(1) + '%';

    grid.querySelectorAll('.week-btn').forEach(btn => {
      btn.addEventListener('click', () => {
        const wk = btn.getAttribute('data-wk');
        if (store.checks[wk]) {
          delete store.checks[wk];
        } else {
          const d = new Date();
          store.checks[wk] = `${String(d.getMonth() + 1).padStart(2, '0')}-${String(d.getDate()).padStart(2, '0')}`;
        }
        saveStore();
        renderCalc();
      });
    });
  }

  inpBudget.addEventListener('input', renderCalc);
  inpWeeks.addEventListener('input', renderCalc);
  inpSplit.addEventListener('input', renderCalc);
  document.getElementById('chk-reset').addEventListener('click', () => {
    store.checks = {};
    saveStore();
    renderCalc();
  });
  renderCalc();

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
      redZone: dark ? 'rgba(248,113,113,0.13)' : 'rgba(220,38,38,0.09)',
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
        includeValues: [-35, 35],
        bands: [
          { from: '-inf', to: -30, color: tc.deepGreenZone },
          { from: -30, to: -20, color: tc.greenZone },
          { from: 30, to: '+inf', color: tc.redZone },
        ],
        refLines: [
          { val: 30, color: '#dc2626', label: '红灯止盈 +30%' },
          { val: 0, color: '#94a3b8', dash: [2, 3], width: 1 },
          { val: -20, color: '#059669', label: '绿灯吸纳 -20%' },
          { val: -30, color: '#047857', label: '深绿加速 -30%', below: true },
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
      const dnBand = ma.map(v => (v == null ? null : v * 0.8));
      return {
        dates,
        yFmt: v => v.toFixed(3),
        series: [
          { name: '全收益比值 R_tr', data: rtr, color: '#2563eb', width: 2.2, fmt: v => v.toFixed(4) },
          { name: '5年移动均线 MA1250', data: ma, color: '#64748b', width: 1.5, dash: [5, 4], fmt: v => v.toFixed(4) },
          { name: '+30% 过热上轨', data: upBand, color: '#dc2626', width: 1.2, dash: [3, 3], fmt: v => v.toFixed(4) },
          { name: '-20% 便宜下轨', data: dnBand, color: '#059669', width: 1.2, dash: [3, 3], fmt: v => v.toFixed(4) },
        ],
      };
    }
  });
  bindSeg('c1-metric', v => { c1Metric = v; drawC1(); });
  bindSeg('c1-range', v => { c1Range = Number(v); drawC1(); });

  // Chart 2 state
  let c2Metric = 'b250', c2Range = 1250;
  const drawC2 = setupChart('c2-canvas', 'c2-box', 'c2-tip', () => {
    const tc = getThemeColors();
    const dates = sliceArr(SR.dates, c2Range);
    if (c2Metric === 'b250') {
      return {
        dates,
        yFmt: v => (v > 0 ? '+' : '') + v.toFixed(0) + '%',
        includeValues: [-8, 18],
        bands: [
          { from: '-inf', to: -3, color: tc.greenZone },
          { from: 15, to: '+inf', color: tc.redZone },
        ],
        refLines: [
          { val: 15, color: '#dc2626', label: '过热减仓 +15%' },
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
  });
  bindSeg('c2-metric', v => { c2Metric = v; drawC2(); });
  bindSeg('c2-range', v => { c2Range = Number(v); drawC2(); });

  // Chart 3: Backtest
  document.getElementById('bt-period').textContent = `${BT.start_date} ~ ${BT.end_date}`;
  let c3Log = false;
  const c3Hidden = {};
  const c3Meta = [
    { key: 'combo', name: '稳健双引擎 (50%红利+50%空仓狙击)', color: '#2563eb', width: 2.6 },
    { key: 'sniper', name: '单引擎 · 双创/国债空仓狙击', color: '#059669', width: 2.1 },
    { key: 'hldb', name: '纯红利低波全收益 (H20269)', color: '#d97706', width: 1.8 },
    { key: 'cyb', name: '纯创业板全收益 (399606)', color: '#ef4444', width: 1.5, dash: [4, 3] },
  ];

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

  const drawC3 = setupChart('c3-canvas', 'c3-box', 'c3-tip', () => ({
    dates: BT.dates,
    logScale: c3Log,
    yFmt: v => v.toFixed(2) + 'x',
    refLines: [{ val: 1.0, color: '#94a3b8', dash: [2, 3], width: 1 }],
    series: c3Meta.map(m => ({
      name: m.name,
      data: BT[m.key],
      color: m.color,
      width: m.width,
      dash: m.dash,
      hidden: !!c3Hidden[m.key],
      fmt: v => v.toFixed(3) + 'x (' + fmtSign((v - 1) * 100, 1) + ')',
    })),
    extraTip: idx => `当日狙击仓双创仓位：${BT.sniper_weight[idx]}%（其余在国债吃息）`,
  }));
  bindSeg('c3-scale', v => { c3Log = (v === 'log'); drawC3(); });
  renderLegend();

  // Backtest table
  document.getElementById('bt-tbody').innerHTML = BT.stats.map(r => `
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

  // Recent 10 days table
  document.getElementById('recent-tbody').innerHTML = S.recent.map(r => `
    <tr>
      <td><strong>${r.date}</strong></td>
      <td>${r.cyb_p.toFixed(2)} <span class="${clsChg(r.cyb_chg)}" style="font-size:11.5px">${fmtSign(r.cyb_chg)}</span></td>
      <td>${r.kc50 != null ? r.kc50.toFixed(2) : '--'} <span class="${clsChg(r.kc50_chg)}" style="font-size:11.5px">${fmtSign(r.kc50_chg)}</span></td>
      <td>${r.hldb_tr.toFixed(2)} <span class="${clsChg(r.hldb_chg)}" style="font-size:11.5px">${fmtSign(r.hldb_chg)}</span></td>
      <td><strong>${r.rp.toFixed(4)}</strong></td>
      <td class="${r.b1250 < -20 ? 'dn' : r.b1250 > 30 ? 'up' : ''}"><strong>${fmtSign(r.b1250)}</strong></td>
      <td class="${r.hldb_b250 < -3 ? 'dn' : r.hldb_b250 > 15 ? 'up' : ''}">${fmtSign(r.hldb_b250)}</td>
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
    print(f"     最新交易日 : {s['trade_date']} (NDX: {s['ndx_trade_date']})")
    print(f"     主灯状态   : {s['main_light']['badge']} | B1250={s['metrics']['b1250']:+.2f}% | Rp={s['metrics']['rp']:.4f}")
    print(f"     红利副灯   : {s['div_light']['badge']} | B60={s['div_light']['b60']:+.2f}% | B250={s['div_light']['b250']:+.2f}%")
    print(f"     纳指副灯   : {s['ndx_light']['badge']} | B60={s['ndx_light']['b60']:+.2f}% | B250={s['ndx_light']['b250']:+.2f}%")
    print("     回测绩效预览:")
    for st in payload["backtest"]["stats"]:
        print(f"       - {st['name']}: 累计 {st['total_ret']:+.1f}% | 年化 {st['cagr']:+.2f}% | 回撤 {st['mdd']:.1f}% | 夏普 {st['sharpe']:.2f}")


if __name__ == "__main__":
    main()
