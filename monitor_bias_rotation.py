#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
A股 创业板指(399006/399606) × 中证红利低波(H30269/H20269) 多维监控看板脚本
直接拉取【深交所国证指数官网】与【中证指数官网】官方数据源（免代理、免 Cloudflare Worker、2 秒出结果），
每日 15:05 收盘后运行即可查看全维度比值、乖离率、波动率熔断与 30 万配置参考信号。

依赖: pip install requests pandas numpy
运行: python monitor_bias_rotation.py
"""
import time
from datetime import datetime
import numpy as np
import pandas as pd
import requests

UA = "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36"


def fetch_csindex(code: str, start: str = "20100101") -> pd.DataFrame:
    """中证指数官网官方接口（H30269 红利低波、H20269 全收益、000922 中证红利）"""
    end = datetime.now().strftime("%Y%m%d")
    url = f"https://www.csindex.com.cn/csindex-home/perf/index-perf?indexCode={code}&startDate={start}&endDate={end}"
    last_err = None
    for attempt in range(3):
        try:
            r = requests.get(url, headers={"User-Agent": UA}, timeout=15)
            r.raise_for_status()
            data = r.json().get("data") or []
            if data:
                df = pd.DataFrame([
                    {"date": pd.to_datetime(d["tradeDate"]), "close": float(d["close"])}
                    for d in data
                ])
                return df.drop_duplicates("date").sort_values("date").reset_index(drop=True)
            last_err = "返回空数据"
        except Exception as e:
            last_err = e
        time.sleep(0.8 * (attempt + 1))
    raise RuntimeError(f"中证指数 {code} 获取失败: {last_err}")


def fetch_cnindex(code: str, start: str = "2010-06-01") -> pd.DataFrame:
    """深交所国证指数官网官方接口（399006 创业板指、399606 创业板全收益），失败时自动回退新浪财经"""
    end = datetime.now().strftime("%Y-%m-%d")
    url = (
        f"https://hq.cnindex.com.cn/market/market/getIndexDailyDataWithDataFormat"
        f"?indexCode={code}&startDate={start}&endDate={end}&frequency=day"
    )
    for attempt in range(3):
        try:
            r = requests.get(url, headers={"User-Agent": UA}, timeout=15)
            r.raise_for_status()
            data = ((r.json().get("data") or {}).get("data")) or []
            if data:
                df = pd.DataFrame([
                    {"date": pd.to_datetime(row[0]), "close": float(row[5])}
                    for row in data if row[5] is not None
                ])
                return df.drop_duplicates("date").sort_values("date").reset_index(drop=True)
        except Exception:
            time.sleep(0.8 * (attempt + 1))

    # 备用源：新浪财经日线
    sina_url = (
        f"https://money.finance.sina.com.cn/quotes_service/api/json_v2.php/"
        f"CN_MarketData.getKLineData?symbol=sz{code}&scale=240&ma=no&datalen=5000"
    )
    r = requests.get(sina_url, headers={"User-Agent": UA}, timeout=15)
    r.raise_for_status()
    arr = r.json()
    if arr:
        df = pd.DataFrame([{"date": pd.to_datetime(x["day"]), "close": float(x["close"])} for x in arr])
        return df.drop_duplicates("date").sort_values("date").reset_index(drop=True)
    raise RuntimeError(f"国证指数与新浪备用源均无法获取 {code}")


def main():
    print("正在从深交所国证指数官网与中证指数官网拉取最新收盘数据...")
    cyb_p = fetch_cnindex("399006").rename(columns={"close": "cyb_p"})
    cyb_tr = fetch_cnindex("399606").rename(columns={"close": "cyb_tr"})
    hldb_p = fetch_csindex("H30269").rename(columns={"close": "hldb_p"})
    hldb_tr = fetch_csindex("H20269").rename(columns={"close": "hldb_tr"})
    csidiv_p = fetch_csindex("000922").rename(columns={"close": "csidiv_p"})
    kc50 = fetch_csindex("000688", start="20191231").rename(columns={"close": "kc50"})
    kc50 = kc50[kc50["date"] >= "2019-12-31"].reset_index(drop=True)

    df = (
        cyb_p.merge(cyb_tr, on="date")
        .merge(hldb_p, on="date")
        .merge(hldb_tr, on="date")
        .merge(csidiv_p, on="date")
        .merge(kc50, on="date", how="left")
        .sort_values("date")
        .reset_index(drop=True)
    )

    # 核心比值序列
    df["ratio_p"] = df["cyb_p"] / df["hldb_p"]
    df["ratio_tr"] = df["cyb_tr"] / df["hldb_tr"]
    df["ratio_csidiv"] = df["cyb_p"] / df["csidiv_p"]

    # 乖离率指标
    df["cyb_bias60"] = (df["cyb_p"] / df["cyb_p"].rolling(60).mean() - 1) * 100
    df["cyb_bias250"] = (df["cyb_p"] / df["cyb_p"].rolling(250).mean() - 1) * 100
    df["hldb_tr_bias60"] = (df["hldb_tr"] / df["hldb_tr"].rolling(60).mean() - 1) * 100
    df["hldb_tr_bias250"] = (df["hldb_tr"] / df["hldb_tr"].rolling(250).mean() - 1) * 100
    df["ratio_p_bias250"] = (df["ratio_p"] / df["ratio_p"].rolling(250).mean() - 1) * 100
    df["ratio_tr_bias1250"] = (df["ratio_tr"] / df["ratio_tr"].rolling(1250, min_periods=250).mean() - 1) * 100

    # 动量与波动率熔断指标（量化D老实框架 + 科创50双创跟踪）
    df["cyb_mom20"] = df["cyb_tr"].pct_change(20) * 100
    df["hldb_mom20"] = df["hldb_tr"].pct_change(20) * 100
    df["cyb_vol20"] = df["cyb_tr"].pct_change().rolling(20).std() * np.sqrt(244.0) * 100
    df["cyb_ma40_bias"] = (df["cyb_tr"] / df["cyb_tr"].rolling(40).mean() - 1) * 100
    df["kc50_ma40_bias"] = (df["kc50"] / df["kc50"].rolling(40).mean() - 1) * 100
    df["kc50_vol20"] = df["kc50"].pct_change().rolling(20).std() * np.sqrt(244.0) * 100

    # 月线 MA60 乖离率（白垩纪的超级大湿框架）
    # 兼容 pandas 1.x / 2.x / 3.x
    try:
        m_cyb = df.set_index("date")["cyb_p"].resample("ME").last()
    except ValueError:
        m_cyb = df.set_index("date")["cyb_p"].resample("M").last()
    m_ma60 = m_cyb.rolling(60).mean()
    m_bias60 = ((m_cyb / m_ma60) - 1) * 100

    last = df.iloc[-1]
    prev = df.iloc[-2]
    sub13 = df[df["date"] >= "2013-12-19"]
    pct_all = (sub13["ratio_p"] <= last["ratio_p"]).mean() * 100
    pct_1y = (df.tail(244)["ratio_p"] <= last["ratio_p"]).mean() * 100

    print("\n" + "=" * 74)
    print(f"  创业板 × 红利低波 多维度轮动监控报告  |  最新交易日: {last['date'].strftime('%Y-%m-%d')}")
    print("=" * 74)
    print("【一、官方基础点位】")
    print(f"  创业板指 (399006)     : {last['cyb_p']:8.2f}  ({(last['cyb_p']/prev['cyb_p']-1)*100:+.2f}%)")
    if pd.notna(last["kc50"]) and pd.notna(prev["kc50"]):
        print(f"  科创50   (000688)     : {last['kc50']:8.2f}  ({(last['kc50']/prev['kc50']-1)*100:+.2f}%)  [MA40偏离 {last['kc50_ma40_bias']:+.2f}% | 20日波 {last['kc50_vol20']:.1f}%]")
    print(f"  红利低波 (H30269)     : {last['hldb_p']:8.2f}  ({(last['hldb_p']/prev['hldb_p']-1)*100:+.2f}%)  [价格指数]")
    print(f"  红利低波全收益(H20269): {last['hldb_tr']:8.2f}  ({(last['hldb_tr']/prev['hldb_tr']-1)*100:+.2f}%)")
    print(f"  中证红利 (000922)     : {last['csidiv_p']:8.2f}")

    print("\n【二、比值类指标】")
    r_p = last["ratio_p"]
    zone_19 = "触发买入创业板 (<0.19)" if r_p < 0.19 else ("触发卖出创业板/买红利 (>0.34)" if r_p > 0.34 else "观望区 [0.19, 0.34]")
    zone_20 = "触发买入创业板 (<0.20)" if r_p < 0.20 else ("触发卖出创业板/买红利 (>0.40)" if r_p > 0.40 else "观望区 [0.20, 0.40]")
    print(f"  1) 价格比值 R_p (399006/H30269)  : {r_p:.4f}  (2013来分位 {pct_all:.1f}% | 近1年分位 {pct_1y:.1f}%)")
    print(f"     - 知乎 0.19/0.34 状态 : {zone_19}")
    print(f"     - GitHub 0.20/0.40 状态: {zone_20}")
    print(f"  2) 全收益比值 R_tr (399606/H20269): {last['ratio_tr']:.4f}  (长期漂移约-5%/年，不可套固定数值!)")
    print(f"  3) 创指/中证红利 (399006/000922)  : {last['ratio_csidiv']:.4f}  (参照: ≤0.30黄金坑 / ≥0.70过热)")

    print("\n【三、乖离率 (BIAS) 多周期体检】")
    b1250 = last["ratio_tr_bias1250"]
    b1250_sig = "已进入左侧分批切双创区 (<-30%)" if b1250 < -30 else ("成长过热止盈区 (>+30%)" if b1250 > 30 else "中性观望区 [-30%, +30%]")
    print(f"  1) [核心去漂移] 全收益比值 MA1250(5年)乖离率 : {b1250:+6.2f}%  -> {b1250_sig}")
    print(f"  2) 价格比值 MA250(1年)乖离率                 : {last['ratio_p_bias250']:+6.2f}%  (反映近1年急跌/急涨斜率)")
    print(f"  3) 创业板月线 MA60(5年)乖离率                : {m_bias60.iloc[-1]:+6.2f}%  (历史铁底 ≈ -35%, 对应点位 ≈ {m_ma60.iloc[-1]*0.65:.0f})")
    print(f"  4) 创业板日线 MA250 年线乖离率               : {last['cyb_bias250']:+6.2f}%  (短线超跌参考 <-25%)")
    print(f"  5) 红利低波全收益 MA60 / MA250 乖离率        : {last['hldb_tr_bias60']:+6.2f}% / {last['hldb_tr_bias250']:+6.2f}%  (<-3%为均线低吸点)")

    print("\n【四、动量与风控熔断指标】")
    v20 = last["cyb_vol20"]
    mc, mh = last["cyb_mom20"], last["hldb_mom20"]
    vol_warn = "[!] 触发高波动熔断 (>40%，禁止右侧追创业板!)" if v20 > 40 else "[OK] 波动率正常 (<=40%)"
    if mc <= 0 and mh <= 0:
        mom_sig = "双负动量 -> 切国债ETF防守 (511010/511260)"
    elif mc > mh:
        mom_sig = ("创业板动量领先但波动熔断 -> 切红利/国债" if v20 > 40 else "创业板动量占优 -> 持创业板ETF(159915)")
    else:
        mom_sig = "红利低波动量占优 -> 持红利低波ETF(563020/512890)"
    print(f"  创业板 20日动量: {mc:+6.2f}% | 红利低波 20日动量: {mh:+6.2f}% | 创业板 40日线偏离: {last['cyb_ma40_bias']:+6.2f}%")
    print(f"  创业板 20日年化波动率: {v20:5.1f}%  -> {vol_warn}")
    print(f"  动量引擎建议: {mom_sig}")

    print("\n【五、简化红绿灯 · 方案B双创空仓狙击执行提示（纯 B1250 去漂移对称版）】")
    mb60_now = m_bias60.iloc[-1]
    if b1250 > 30:
        plan_b_msg = ">>> [🔴 红灯 · 高位止盈区] 去漂移 B1250 > +30% -> 启动 12 周分批卖出双创(50%创业板 + 50%科创50)，全额回归短债/国债空仓吃息!"
    elif b1250 < -40 or mb60_now < -20:
        plan_b_msg = ">>> [🟢🟢 深绿灯 · 极端深坑加速区] B1250 < -40% 或月线MA60 < -20% -> 周定投翻倍至 2/12 份（50%创业板 + 50%科创50），严守分批纪律不梭哈!"
    elif b1250 < -30:
        plan_b_msg = ">>> [🟢 绿灯 · 左侧常态分批吸纳区] 去漂移 B1250 < -30% -> 按 12 周计划每周执行 1/12 份（50%创业板 + 50%科创50），余款继续躺短债吃息。"
    elif b1250 > 0:
        plan_b_msg = ">>> [⚪ 灰灯 · 中途反弹暂停区] B1250 > 0% -> 若12周未建完则暂停余下加仓(余款留短债吃息)；已建双创份额继续持有等待红灯止盈!"
    else:
        plan_b_msg = ">>> [⚪ 灰灯 · 中性持有/空仓观望区] B1250 介于 -30% ~ 0% -> 已有仓位继续持有，空仓资金躺短债吃息，不急追，等回调进入 <-30% 便宜区再出手。"
    print(f"  {plan_b_msg}")
    if v20 > 40 or (pd.notna(last["kc50_vol20"]) and last["kc50_vol20"] > 45):
        print("  [⚠️ 高波动减速阀] 当前双创20日年化波动率偏高（创业板>40% 或 科创50>45%），严禁一次性重仓梭哈，务必坚持分周定投摊平成本！")
    print("=" * 74)


if __name__ == "__main__":
    main()
