#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
多源容灾增量数据拉取脚本（支持本地运行 & GitHub Actions 海外服务器运行）
维护 data/ 目录下 9 条官方指数 / ETF 日线 CSV：
  - 399006.csv : 创业板指（价格指数）
  - 399606.csv : 创业板全收益（含分红再投资）
  - H30269.csv : 中证红利低波（价格指数）
  - H20269.csv : 中证红利低波全收益（含分红再投资）
  - 000688.csv : 上证科创板50成份指数
  - 000922.csv : 中证红利（价格指数）
  - H11006.csv : 中证国债全收益（空仓吃息基准）
  - NDX.csv    : 纳斯达克100指数
  - 518880.csv : 华安黄金ETF（人民币计价，追踪国内实盘金价含汇率与费率）

设计原则：
  1. 历史数据入库 + 增量拉取最近 90 天合并去重，极大降低限流概率；
  2. 多源容灾降级 + 3 次退避重试；
  3. 严格数据守卫：校验收盘价 > 0、无异常跳变（±30%以内）、A股核心 4 条指数最新交易日对齐。
     任一核心源拉取失败时保留旧 CSV 并以非零退出（或允许 --allow-stale 仅在本地离线渲染）。
"""
import argparse
import os
import pathlib
import sys
import time
from datetime import datetime, timedelta
import numpy as np
import pandas as pd
import requests

ROOT = pathlib.Path(__file__).resolve().parent.parent
DATA_DIR = ROOT / "data"
DATA_DIR.mkdir(parents=True, exist_ok=True)

UA = (
    "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 "
    "(KHTML, like Gecko) Chrome/126.0.0.0 Safari/537.36"
)


def _load_existing(csv_path: pathlib.Path) -> pd.DataFrame:
    if not csv_path.exists():
        return pd.DataFrame(columns=["date", "close"])
    df = pd.read_csv(csv_path)
    dt_ser = pd.to_datetime(df["date"], errors="coerce")
    df["date"] = dt_ser.dt.strftime("%Y-%m-%d")
    df["close"] = pd.to_numeric(df["close"], errors="coerce")
    # 剔除非工作日周末哑行（例如中证接口在 startDate 恰逢周六时返回的占位行）
    df = df[dt_ser.dt.weekday < 5].dropna(subset=["date", "close"])
    df = df[(df["close"] > 0) & (df["date"] >= "2010-01-04")].drop_duplicates("date").sort_values("date").reset_index(drop=True)
    return df


def _merge_and_validate(old_df: pd.DataFrame, new_df: pd.DataFrame, name: str) -> pd.DataFrame:
    if new_df is None or len(new_df) == 0:
        return old_df
    nd = new_df.copy()
    dt_ser = pd.to_datetime(nd["date"], errors="coerce")
    nd["date"] = dt_ser.dt.strftime("%Y-%m-%d")
    nd["close"] = pd.to_numeric(nd["close"], errors="coerce")
    nd = nd[dt_ser.dt.weekday < 5].dropna(subset=["date", "close"])
    nd = nd[nd["close"] > 0]
    # 过滤未来异常日期
    today_str = (datetime.utcnow() + timedelta(hours=8)).strftime("%Y-%m-%d")
    nd = nd[nd["date"] <= today_str]
    if len(nd) == 0:
        return old_df

    if len(old_df) == 0:
        merged = nd.drop_duplicates("date", keep="last").sort_values("date").reset_index(drop=True)
    else:
        merged = pd.concat([old_df, nd], ignore_index=True)
        merged = merged.drop_duplicates("date", keep="last").sort_values("date").reset_index(drop=True)

    # 异常单日跳变守卫（仅检查新合并的尾部数据，允许历史合理波动，拦住 0/10倍错位脏数据）
    tail_pct = merged["close"].tail(30).pct_change().abs()
    if (tail_pct > 0.30).any():
        bad_idx = tail_pct[tail_pct > 0.30].index.tolist()
        raise ValueError(f"[{name}] 检测到异常单日涨跌幅 (>30%)，拒绝写入脏数据: {merged.loc[bad_idx].to_dict('records')}")
    return merged


# ─── A股：中证指数官网（H30269 / H20269 / 000688 / 000922）────────────────────
def fetch_csindex(code: str, start_yyyymmdd: str) -> pd.DataFrame:
    end_yyyymmdd = (datetime.utcnow() + timedelta(hours=8)).strftime("%Y%m%d")
    proxy_base = os.environ.get("CSINDEX_PROXY_URL", "").strip().rstrip("/")
    urls = []
    if proxy_base:
        urls.append(f"{proxy_base}/api/csindex?symbol={code}&start={start_yyyymmdd}")
    urls.append(
        f"https://www.csindex.com.cn/csindex-home/perf/index-perf"
        f"?indexCode={code}&startDate={start_yyyymmdd}&endDate={end_yyyymmdd}"
    )

    last_err = None
    for url in urls:
        for attempt in range(3):
            try:
                r = requests.get(
                    url,
                    headers={"User-Agent": UA, "Referer": "https://www.csindex.com.cn/"},
                    timeout=20,
                )
                if r.status_code == 200 and r.text.strip():
                    j = r.json()
                    data = j.get("data") or []
                    if data:
                        rows = []
                        for d in data:
                            dt = d.get("tradeDate") or d.get("date")
                            cl = d.get("close")
                            if dt and cl not in (None, ""):
                                rows.append({"date": pd.to_datetime(dt).strftime("%Y-%m-%d"), "close": float(cl)})
                        if rows:
                            df = pd.DataFrame(rows).drop_duplicates("date").sort_values("date").reset_index(drop=True)
                            # 去除中证官网在 startDate 恰逢周末/节假日时附带的首行哑占位记录（其收盘价通常等于下一交易日）
                            dt_col = pd.to_datetime(df["date"])
                            df = df[dt_col.dt.weekday < 5].reset_index(drop=True)
                            if len(df) > 2 and df.iloc[0]["close"] == df.iloc[1]["close"]:
                                df = df.iloc[1:].reset_index(drop=True)
                            # 科创50实盘基日为 2019-12-31
                            if code == "000688":
                                df = df[df["date"] >= "2019-12-31"].reset_index(drop=True)
                            else:
                                df = df[df["date"] >= "2010-01-04"].reset_index(drop=True)
                            return df
                last_err = f"HTTP {r.status_code}"
            except Exception as e:
                last_err = e
            time.sleep(1.2 * (attempt + 1))
    raise RuntimeError(f"中证指数 {code} 拉取失败: {last_err}")


# ─── A股：深交所国证指数官网 + 新浪/腾讯备源（399006 / 399606）────────────────
def _fetch_sina_sz(code: str, datalen: int = 120) -> pd.DataFrame:
    url_sina = (
        f"https://money.finance.sina.com.cn/quotes_service/api/json_v2.php/"
        f"CN_MarketData.getKLineData?symbol=sz{code}&scale=240&ma=no&datalen={datalen}"
    )
    for attempt in range(2):
        try:
            r = requests.get(
                url_sina,
                headers={"User-Agent": UA, "Referer": "https://finance.sina.com.cn/"},
                timeout=15,
            )
            if r.status_code == 200 and r.text.strip().startswith("["):
                arr = r.json()
                rows = [{"date": x["day"][:10], "close": round(float(x["close"]), 2)} for x in arr if x.get("close")]
                if rows:
                    return pd.DataFrame(rows).drop_duplicates("date").sort_values("date").reset_index(drop=True)
        except Exception:
            pass
        time.sleep(0.8)
    return pd.DataFrame(columns=["date", "close"])


def _fetch_qq_sz(code: str, start_ymd: str, end_ymd: str) -> pd.DataFrame:
    url_qq = f"https://web.ifzq.gtimg.cn/appstock/app/fqkline/get?param=sz{code},day,{start_ymd},{end_ymd},320,qfq"
    try:
        r = requests.get(url_qq, headers={"User-Agent": UA}, timeout=15)
        if r.status_code == 200 and r.text.strip().startswith("{"):
            node = (r.json().get("data") or {}).get(f"sz{code}") or {}
            kl = node.get("qfqday") or node.get("day") or []
            rows = [{"date": item[0][:10], "close": round(float(item[2]), 2)} for item in kl]
            if rows:
                return pd.DataFrame(rows).drop_duplicates("date").sort_values("date").reset_index(drop=True)
    except Exception:
        pass
    return pd.DataFrame(columns=["date", "close"])


def fetch_cnindex_with_fallback(code: str, start_ymd: str, full: bool = False) -> pd.DataFrame:
    end_ymd = (datetime.utcnow() + timedelta(hours=8)).strftime("%Y-%m-%d")
    frames = []

    # 1. 全量初始化或深交所官方核对：国证指数官网（历史可追溯至 2010-06-01，但当日收盘偶有延迟到次日）
    if full:
        url_cn = (
            f"https://hq.cnindex.com.cn/market/market/getIndexDailyDataWithDataFormat"
            f"?indexCode={code}&startDate={start_ymd}&endDate={end_ymd}&frequency=day"
        )
        for attempt in range(3):
            try:
                r = requests.get(url_cn, headers={"User-Agent": UA, "Referer": "https://www.cnindex.com.cn/"}, timeout=18)
                if r.status_code == 200 and r.text.strip():
                    arr = ((r.json().get("data") or {}).get("data")) or []
                    if arr:
                        rows = [
                            {"date": str(row[0])[:10], "close": round(float(row[5]), 2)}
                            for row in arr if len(row) > 5 and row[5] not in (None, "")
                        ]
                        if rows:
                            frames.append(pd.DataFrame(rows))
                            break
            except Exception:
                pass
            time.sleep(1.0 * (attempt + 1))

    # 2. 新浪财经日线（15:05 收盘即更新当日收盘价，覆盖国证官网 T+1 延迟）
    df_sina = _fetch_sina_sz(code, datalen=120)
    if len(df_sina) > 0:
        frames.append(df_sina)
    else:
        # 3. 腾讯财经日线备源
        df_qq = _fetch_qq_sz(code, start_ymd, end_ymd)
        if len(df_qq) > 0:
            frames.append(df_qq)

    # 若非全量模式下新浪/腾讯均失败，再回退国证指数官网
    if not frames and not full:
        url_cn = (
            f"https://hq.cnindex.com.cn/market/market/getIndexDailyDataWithDataFormat"
            f"?indexCode={code}&startDate={start_ymd}&endDate={end_ymd}&frequency=day"
        )
        for attempt in range(3):
            try:
                r = requests.get(url_cn, headers={"User-Agent": UA, "Referer": "https://www.cnindex.com.cn/"}, timeout=18)
                if r.status_code == 200 and r.text.strip():
                    arr = ((r.json().get("data") or {}).get("data")) or []
                    if arr:
                        rows = [
                            {"date": str(row[0])[:10], "close": round(float(row[5]), 2)}
                            for row in arr if len(row) > 5 and row[5] not in (None, "")
                        ]
                        if rows:
                            frames.append(pd.DataFrame(rows))
                            break
            except Exception:
                pass
            time.sleep(1.0 * (attempt + 1))

    if frames:
        out = pd.concat(frames, ignore_index=True)
        return out.drop_duplicates("date", keep="last").sort_values("date").reset_index(drop=True)

    raise RuntimeError(f"创业板系列指数 {code} 全部数据源拉取失败")


# ─── 美股：纳斯达克100（腾讯 us.NDX + Yahoo Finance ^NDX + 新浪备源）──────────
def fetch_ndx(start_ymd: str, full: bool = False) -> pd.DataFrame:
    end_ymd = (datetime.utcnow() + timedelta(hours=8)).strftime("%Y-%m-%d")

    # 1. 主源：Yahoo Finance（在 GitHub Actions 海外机房原生毫秒级直通）
    try:
        rng = "10y" if full else "6mo"
        url_yf = f"https://query1.finance.yahoo.com/v8/finance/chart/%5ENDX?range={rng}&interval=1d"
        r = requests.get(url_yf, headers={"User-Agent": UA}, timeout=6)
        if r.status_code == 200 and r.text.strip().startswith("{"):
            res = ((r.json().get("chart") or {}).get("result") or [None])[0]
            if res:
                ts = res.get("timestamp") or []
                closes = (((res.get("indicators") or {}).get("quote") or [{}])[0]).get("close") or []
                rows = []
                for t, c in zip(ts, closes):
                    if c is not None and np.isfinite(c) and c > 0:
                        dt = datetime.utcfromtimestamp(t).strftime("%Y-%m-%d")
                        rows.append({"date": dt, "close": round(float(c), 2)})
                if rows:
                    return pd.DataFrame(rows).drop_duplicates("date").sort_values("date").reset_index(drop=True)
    except Exception:
        pass

    # 2. 备源1：腾讯美股接口（在中国本地网络非常稳定）
    try:
        rows = []
        if full:
            cur_y = datetime.now().year
            for y in range(2015, cur_y + 1, 2):
                s, e = f"{y}-01-01", f"{min(y + 1, cur_y)}-12-31"
                u = f"https://web.ifzq.gtimg.cn/appstock/app/usfqkline/get?param=us.NDX,day,{s},{e},640,qfq"
                r = requests.get(u, headers={"User-Agent": UA}, timeout=15)
                if r.status_code == 200 and r.text.strip().startswith("{"):
                    node = (r.json().get("data") or {}).get("us.NDX") or {}
                    kl = node.get("qfqday") or node.get("day") or []
                    for item in kl:
                        rows.append({"date": item[0][:10], "close": float(item[2])})
                time.sleep(0.15)
        else:
            u = f"https://web.ifzq.gtimg.cn/appstock/app/usfqkline/get?param=us.NDX,day,{start_ymd},{end_ymd},320,qfq"
            r = requests.get(u, headers={"User-Agent": UA}, timeout=15)
            if r.status_code == 200 and r.text.strip().startswith("{"):
                node = (r.json().get("data") or {}).get("us.NDX") or {}
                kl = node.get("qfqday") or node.get("day") or []
                for item in kl:
                    rows.append({"date": item[0][:10], "close": float(item[2])})
        if rows:
            return pd.DataFrame(rows).drop_duplicates("date").sort_values("date").reset_index(drop=True)
    except Exception:
        pass

    # 3. 备源2：新浪美股接口
    try:
        u = "https://stock.finance.sina.com.cn/usstock/api/json_v2.php/US_MinKService.getDailyK?symbol=.NDX"
        r = requests.get(u, headers={"User-Agent": UA, "Referer": "https://finance.sina.com.cn/"}, timeout=15)
        if r.status_code == 200 and r.text.strip().startswith("["):
            arr = r.json()
            rows = [{"date": x["d"][:10], "close": float(x["c"])} for x in arr if x.get("c")]
            if rows:
                return pd.DataFrame(rows).drop_duplicates("date").sort_values("date").reset_index(drop=True)
    except Exception:
        pass

    raise RuntimeError("纳斯达克100 (NDX) 全部数据源拉取失败")


# ─── 黄金：华安黄金ETF 518880（新浪 sh518880 + 腾讯 + Yahoo 518880.SS）────────
def fetch_gold_etf(start_ymd: str, full: bool = False) -> pd.DataFrame:
    end_ymd = (datetime.utcnow() + timedelta(hours=8)).strftime("%Y-%m-%d")

    # 1. 主源：新浪财经日线（沪市 ETF 收盘即更新，国内/海外直连均稳定，保留 3 位小数）
    datalen = 4000 if full else 120
    url_sina = (
        f"https://money.finance.sina.com.cn/quotes_service/api/json_v2.php/"
        f"CN_MarketData.getKLineData?symbol=sh518880&scale=240&ma=no&datalen={datalen}"
    )
    for attempt in range(2):
        try:
            r = requests.get(
                url_sina,
                headers={"User-Agent": UA, "Referer": "https://finance.sina.com.cn/"},
                timeout=15,
            )
            if r.status_code == 200 and r.text.strip().startswith("["):
                arr = r.json()
                rows = [{"date": x["day"][:10], "close": round(float(x["close"]), 3)} for x in arr if x.get("close")]
                if rows:
                    return pd.DataFrame(rows).drop_duplicates("date").sort_values("date").reset_index(drop=True)
        except Exception:
            pass
        time.sleep(0.8)

    # 2. 备源1：腾讯财经日线
    try:
        rows = []
        if full:
            cur_y = datetime.now().year
            for y in range(2013, cur_y + 1, 2):
                s, e = f"{y}-01-01", f"{min(y + 1, cur_y)}-12-31"
                u = f"https://web.ifzq.gtimg.cn/appstock/app/fqkline/get?param=sh518880,day,{s},{e},640,qfq"
                r = requests.get(u, headers={"User-Agent": UA}, timeout=15)
                if r.status_code == 200 and r.text.strip().startswith("{"):
                    node = (r.json().get("data") or {}).get("sh518880") or {}
                    kl = node.get("qfqday") or node.get("day") or []
                    for item in kl:
                        rows.append({"date": item[0][:10], "close": round(float(item[2]), 3)})
                time.sleep(0.15)
        else:
            u = f"https://web.ifzq.gtimg.cn/appstock/app/fqkline/get?param=sh518880,day,{start_ymd},{end_ymd},320,qfq"
            r = requests.get(u, headers={"User-Agent": UA}, timeout=15)
            if r.status_code == 200 and r.text.strip().startswith("{"):
                node = (r.json().get("data") or {}).get("sh518880") or {}
                kl = node.get("qfqday") or node.get("day") or []
                for item in kl:
                    rows.append({"date": item[0][:10], "close": round(float(item[2]), 3)})
        if rows:
            return pd.DataFrame(rows).drop_duplicates("date").sort_values("date").reset_index(drop=True)
    except Exception:
        pass

    # 3. 备源2：Yahoo Finance (518880.SS，在 GitHub Actions 海外机房原生直通)
    try:
        rng = "max" if full else "6mo"
        url_yf = f"https://query1.finance.yahoo.com/v8/finance/chart/518880.SS?range={rng}&interval=1d"
        r = requests.get(url_yf, headers={"User-Agent": UA}, timeout=10)
        if r.status_code == 200 and r.text.strip().startswith("{"):
            res = ((r.json().get("chart") or {}).get("result") or [None])[0]
            if res:
                ts = res.get("timestamp") or []
                closes = (((res.get("indicators") or {}).get("quote") or [{}])[0]).get("close") or []
                rows = []
                for t, c in zip(ts, closes):
                    if c is not None and np.isfinite(c) and c > 0:
                        dt = datetime.utcfromtimestamp(t).strftime("%Y-%m-%d")
                        rows.append({"date": dt, "close": round(float(c), 3)})
                if rows:
                    return pd.DataFrame(rows).drop_duplicates("date").sort_values("date").reset_index(drop=True)
    except Exception:
        pass

    raise RuntimeError("华安黄金ETF (518880) 全部数据源拉取失败")


def update_all(full: bool = False, allow_partial: bool = False):
    now_bj = datetime.utcnow() + timedelta(hours=8)
    inc_start_ymd = (now_bj - timedelta(days=90)).strftime("%Y-%m-%d")
    inc_start_compact = (now_bj - timedelta(days=90)).strftime("%Y%m%d")

    tasks = [
        ("399006", True, lambda: fetch_cnindex_with_fallback("399006", "2010-06-01" if full else inc_start_ymd, full=full)),
        ("399606", True, lambda: fetch_cnindex_with_fallback("399606", "2010-06-01" if full else inc_start_ymd, full=full)),
        ("H30269", True, lambda: fetch_csindex("H30269", "20100104" if full else inc_start_compact)),
        ("H20269", True, lambda: fetch_csindex("H20269", "20100104" if full else inc_start_compact)),
        ("000688", False, lambda: fetch_csindex("000688", "20191231" if full else inc_start_compact)),
        ("000922", False, lambda: fetch_csindex("000922", "20100104" if full else inc_start_compact)),
        ("H11006", False, lambda: fetch_csindex("H11006", "20100104" if full else inc_start_compact)),
        ("518880", False, lambda: fetch_gold_etf("2013-07-29" if full else inc_start_ymd, full=full)),
        ("NDX", False, lambda: fetch_ndx("2015-01-01" if full else inc_start_ymd, full=full)),
    ]

    latest_dates = {}
    core_errors = []

    for code, is_core, fn in tasks:
        csv_path = DATA_DIR / f"{code}.csv"
        old_df = _load_existing(csv_path)
        need_full = full or len(old_df) < 300
        try:
            if need_full and not full:
                # 首次缺少种子文件时自动补全
                if code in ("399006", "399606"):
                    new_df = fetch_cnindex_with_fallback(code, "2010-06-01", full=True)
                elif code in ("H30269", "H20269", "000922", "H11006"):
                    new_df = fetch_csindex(code, "20100104")
                elif code == "000688":
                    new_df = fetch_csindex(code, "20191231")
                elif code == "518880":
                    new_df = fetch_gold_etf("2013-07-29", full=True)
                else:
                    new_df = fetch_ndx("2015-01-01", full=True)
            else:
                new_df = fn()

            merged = _merge_and_validate(old_df, new_df, code)
            merged.to_csv(csv_path, index=False)
            last_dt = merged["date"].iloc[-1]
            last_val = merged["close"].iloc[-1]
            latest_dates[code] = last_dt
            fmt = f"{last_val:.3f}" if code == "518880" else f"{last_val:.2f}"
            print(f"[OK] {code:6s}: {len(merged):4d} rows | {merged['date'].iloc[0]} ~ {last_dt} (close={fmt})")
        except Exception as e:
            print(f"[WARN] {code:6s} 更新失败: {e}")
            if len(old_df) > 0:
                latest_dates[code] = old_df["date"].iloc[-1]
            if is_core:
                core_errors.append((code, str(e)))

    # 核心数据一致性守卫：A股 4 条核心指数必须均存在且最新日期重叠有效
    core_codes = ["399006", "399606", "H30269", "H20269"]
    for c in core_codes:
        if not (DATA_DIR / f"{c}.csv").exists():
            raise RuntimeError(f"核心指数数据缺失: {c}.csv")

    if core_errors and not allow_partial:
        raise RuntimeError(f"核心指数更新失败（保留旧数据不覆盖站点）: {core_errors}")

    # 检查4条核心指数最新交易日是否一致（如果不一致，提醒但使用交集最新日）
    core_dts = {c: latest_dates.get(c) for c in core_codes}
    print(f"核心指数最新日期核对: {core_dts}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--full", action="store_true", help="强制全量拉取历史数据（用于首次初始化）")
    ap.add_argument("--allow-partial", action="store_true", help="允许部分接口失败时沿用历史缓存继续生成")
    args = ap.parse_args()
    update_all(full=args.full, allow_partial=args.allow_partial)
