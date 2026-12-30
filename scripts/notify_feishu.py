#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
飞书变灯提醒：信号灯发生“动作会变”的切换时，推一条消息到飞书群机器人（独立于看板，只用标准库）。

数据流：build_dashboard.py → public/signals.json 的 light_history（每盏灯最近 N 个交易日的逐日灯色）
       → 本脚本对比 state/notify_state.json 里“上次核对到的日期”，找出之后的切换 → 飞书 webhook。

去重靠游标：每次成功运行（发送成功或本就无需发送）都把游标推进到各灯最新日期；发送失败则游标不动，
下次运行自动补发。首次运行（或游标早于历史窗口）只对齐游标，不补发旧变灯。

用法：
  python scripts/notify_feishu.py             # CI 调用；未配置 FEISHU_WEBHOOK_URL 时静默跳过
  python scripts/notify_feishu.py --dry-run   # 只打印将要发送的消息，不发送、不推进游标
  python scripts/notify_feishu.py --test      # 发送一条测试消息（验证机器人配置），不推进游标
  python scripts/notify_feishu.py --init      # 只把游标对齐到各灯最新日期，不补发历史变灯
环境变量：FEISHU_WEBHOOK_URL（必填）、FEISHU_WEBHOOK_SECRET（机器人开启“签名校验”时填写）
"""
import argparse
import base64
import hashlib
import hmac
import json
import os
import pathlib
import sys
import time
import urllib.error
import urllib.parse
import urllib.request
from datetime import datetime, timedelta, timezone

ROOT = pathlib.Path(__file__).resolve().parent.parent
SIGNALS_PATH = ROOT / "public" / "signals.json"
STATE_PATH = ROOT / "state" / "notify_state.json"
DASHBOARD_URL = "https://rui3394.github.io/fund/"
KEYWORD = "变灯"  # 标题固定包含，兼容飞书“自定义关键词”安全设置
MAX_LISTED = 3    # 补发时每盏灯最多列出最近几次切换

# 勿扰时段守卫：仅在北京时间周一至周五 09:00 ~ 22:00 推送正式变灯；
# 凌晨 / 深夜 / 周末触发的变灯暂缓发送且不推进游标，顺延至下个工作日早上自动补发（--test 手动测试不受限）。
SEND_START_HOUR = 9
SEND_END_HOUR = 22
WEEKDAYS_ONLY = True
VALID_WEBHOOK_PREFIXES = (
    "https://open.feishu.cn/open-apis/bot/v2/hook/",
    "https://open.larksuite.com/open-apis/bot/v2/hook/",
)

# 只推送“动作会变”的切换；下面这些来回两种状态下的操作完全相同，不推送（看板上照常显示）：
#   纳指 灰（正常定投）↔ 绿（回调舒适区）：都是继续定投
#   主灯 灰（中性观望）↔ 灰暂停（反弹至中枢上方）：都不交易
QUIET_SWITCHES = {
    "ndx": [frozenset(("GREY", "GREEN"))],
    "main": [frozenset(("GREY", "GREY_PAUSE"))],
}
QUIET_DESC = "纳指 灰（正常定投）↔ 绿（回调舒适区）、主灯 灰（中性观望）↔ 灰暂停"  # 仅用于测试消息，改动上面时同步改这里
# 高波动减速阀是警示而不是信号灯，默认不推送
NOTIFY_BRAKE = False

# 推送顺序与文案：键同 light_history；field 为快照里的灯字段；layer 为 layers 下标（减速阀没有对应层）
LIGHTS = [
    {"key": "main", "name": "主灯 · 双创狙击", "field": "main_light", "layer": 0},
    {"key": "gold", "name": "黄金 ETF 518880", "field": "gold_light", "layer": 3},
    {"key": "div", "name": "红利低波", "field": "div_light", "layer": 1},
    {"key": "ndx", "name": "纳指 100", "field": "ndx_light", "layer": 2},
    {"key": "brake", "name": "高波动减速阀", "field": None, "layer": None},
]
TONE_EMOJI = {"RED": "🔴", "YELLOW": "🟡", "GREEN": "🟢", "DEEP_GREEN": "🟢", "on": "⚠️"}
# 飞书业务错误码的含义，发送失败时附在说明里，方便对照排查
FEISHU_HINTS = {
    19001: "Webhook 地址无效：检查 FEISHU_WEBHOOK_URL 是否完整（应以 https://open.feishu.cn/open-apis/bot/v2/hook/ 开头）",
    19021: "签名不匹配或缺少签名：机器人开了「签名校验」，但 FEISHU_WEBHOOK_SECRET 没配上或与飞书里的密钥不一致（重置过密钥要用新的）；"
           "若改用「自定义关键词」填「变灯」，删掉这个 Secret 即可",
    19022: "IP 不在白名单：GitHub 托管 runner 的出口 IP 不固定，机器人不能开「IP 白名单」",
    19024: "关键词不匹配：机器人开了「自定义关键词」，但标题里没有该词（标题固定含「变灯」）",
    10002: "机器人已不在群里：把它重新加回群聊，并重新复制 Webhook 地址",
    11232: "触发飞书限流，下次运行会自动补发",
    9499: "请求体格式被飞书拒绝",
}
HINT_422 = "HTTP 422：若返回 HTML 网页，说明 FEISHU_WEBHOOK_URL 填成了非飞书网页地址；若返回 JSON，检查机器人签名校验密钥"


def bj_now_dt() -> datetime:
    return datetime.now(timezone(timedelta(hours=8)))


def bj_now() -> str:
    return bj_now_dt().strftime("%Y-%m-%d %H:%M")


def in_send_window(now: datetime = None) -> bool:
    """是否处于允许发送的白天时段（北京时间周一至周五 09:00 ~ 22:00）。"""
    dt = now or bj_now_dt()
    if WEEKDAYS_ONLY and dt.weekday() >= 5:
        return False
    return SEND_START_HOUR <= dt.hour < SEND_END_HOUR


def report(level: str, msg: str) -> None:
    """打印结果；在 GitHub Actions 里同时写成注解，让发送结果与失败原因直接出现在运行的 Summary 页。"""
    print(msg)
    if os.environ.get("GITHUB_ACTIONS") == "true":
        esc = msg.replace("%", "%25").replace("\r", "%0D").replace("\n", "%0A").replace(":", "%3A")
        print(f"::{level} title=飞书变灯提醒::{esc}")


def tone_emoji(code: str) -> str:
    return TONE_EMOJI.get(code, "⚪")


def _latest(hist: dict) -> dict:
    """游标条目：某盏灯在历史窗口里最新一天的日期 / 代码 / 灯名。"""
    date, code = hist["rows"][-1]
    return {"date": date, "code": code, "badge": hist["legend"][code]}


def find_switches(rows: list, cursor: dict) -> list:
    """rows 为升序的 [日期, 代码]；返回 cursor["date"] 之后发生的 (日期, 原代码, 新代码, 原灯名)。

    原灯名取自历史图例时为 None。游标早于窗口起点时看不到前值，退化为“上次记的代码 vs 现在的代码”，
    此时直接用游标里存的灯名，最多合并成一条。"""
    start = sum(1 for d, _ in rows if d <= cursor["date"])  # 第一个晚于游标的下标
    if start == 0:
        date, code = rows[-1]
        return [(date, cursor.get("code"), code, cursor.get("badge"))] if code != cursor.get("code") else []
    out = []
    if rows[start - 1][0] == cursor["date"] and rows[start - 1][1] != cursor.get("code"):
        out.append((rows[start - 1][0], cursor.get("code"), rows[start - 1][1], cursor.get("badge")))  # 游标当天被数据修订改过灯色
    out += [(rows[i][0], rows[i - 1][1], rows[i][1], None) for i in range(start, len(rows)) if rows[i][1] != rows[i - 1][1]]
    return out


def collect_alerts(hist: dict, state_lights: dict) -> tuple:
    """返回 (需要推送的切换 {灯: [(日期, 原, 新, 原灯名), ...]}, 新游标 {灯: {date, code, badge}})。"""
    alerts, new_state = {}, {}
    for meta in LIGHTS:
        key = meta["key"]
        if key not in hist:
            continue
        new_state[key] = _latest(hist[key])
        cursor = state_lights.get(key)
        if not cursor:
            continue  # 该灯首次纳入：只对齐游标
        switches = find_switches(hist[key]["rows"], cursor)
        if key == "brake":
            switches = switches if NOTIFY_BRAKE else []
        else:
            quiet = QUIET_SWITCHES.get(key, [])
            switches = [s for s in switches if frozenset((s[1], s[2])) not in quiet]
        if switches:
            alerts[key] = switches
    return alerts, new_state


def _summary(alerts: dict) -> str:
    """日志用的一行摘要：灯: 原代码->新代码@日期"""
    return "; ".join(f"{k}: " + ", ".join(f"{a}->{b}@{d}" for d, a, b, _ in sw) for k, sw in alerts.items())


def _text(t: str) -> dict:
    return {"tag": "text", "text": t}


def _metric_line(key: str, snap: dict) -> str:
    if key == "main":
        return "指标：" + snap["main_light"]["reason"]
    if key == "gold":
        g = snap["gold_light"]
        return f"指标：518880 = {g['close']:.3f} · MA200 = {g['ma200']:.3f} · B250 = {g['b250']:+.2f}%"
    if key == "div":
        d = snap["div_light"]
        return f"指标：红利全收益 = {d['hldb_tr']:.2f} · B60 = {d['b60']:+.2f}% · B250 = {d['b250']:+.2f}%"
    if key == "ndx":
        n = snap["ndx_light"]
        return f"指标：纳指100 = {n['close']:,.2f} · B60 = {n['b60']:+.2f}% · B250 = {n['b250']:+.2f}%"
    return "指标：" + snap["vol_brake"]["message"]


def render(alerts: dict, hist: dict, snap: dict) -> tuple:
    """返回 (标题, 富文本段落)；段落为 [[节点, ...], ...]，每个段落渲染成一行。"""
    last_date = max(s[0] for sw in alerts.values() for s in sw)
    paras = [[_text(f"数据截至 A股 {snap['trade_date']} · 纳指 {snap['ndx_trade_date']} · 黄金 {snap['gold_trade_date']} 收盘，T+1 执行")]]
    for meta in LIGHTS:
        sw = alerts.get(meta["key"])
        if not sw:
            continue
        legend, latest = hist[meta["key"]]["legend"], hist[meta["key"]]["rows"][-1][0]
        for date, old, new, old_badge in sw[-MAX_LISTED:]:
            when = "" if date == latest else f"（{date[5:]}）"
            paras.append([_text(f"{tone_emoji(new)} {meta['name']}：{old_badge or legend.get(old, old)} → {legend.get(new, new)}{when}")])
        if len(sw) > MAX_LISTED:
            paras.append([_text(f"（更早还有 {len(sw) - MAX_LISTED} 次切换未列出）")])
        # 最新一天发生切换、且快照里的实时灯与之一致时，才补充当前指标与操作指令（不一致说明快照有问题，宁可不附）
        if sw[-1][0] == latest and (meta["field"] is None or snap[meta["field"]]["code"] == sw[-1][2]):
            paras.append([_text(_metric_line(meta["key"], snap))])
            if meta["layer"] is not None:
                paras.append([_text("操作：" + snap["layers"][meta["layer"]]["action"])])
    paras.append([{"tag": "a", "text": "查看完整看板", "href": DASHBOARD_URL}])
    return f"🔔 {KEYWORD}提醒 · {last_date[5:]}", paras


def render_test(snap: dict, secret: str) -> tuple:
    mode = "签名校验" if secret else "无签名（机器人安全设置须为「自定义关键词」且含「变灯」，或未开启安全设置）"
    paras = [
        [_text(f"飞书机器人已接通，当前为{mode}模式。此后信号灯发生“动作会变”的切换时，会在这里提醒。")],
        [_text(f"推送时段：仅北京时间工作日 {SEND_START_HOUR:02d}:00~{SEND_END_HOUR:02d}:00（凌晨及周末触发的变灯自动顺延至下个工作日早上补发）。")],
        [_text("当前各灯：")],
    ]
    for meta in LIGHTS:
        if meta["field"] is not None:
            light = snap[meta["field"]]
            paras.append([_text(f"{tone_emoji(light['code'])} {meta['name']}：{light['badge']}")])
    skipped = QUIET_DESC + ("" if NOTIFY_BRAKE else "、" + LIGHTS[-1]["name"])
    paras.append([_text(f"不提醒的切换（来回两种状态下操作相同）：{skipped}。")])
    paras.append([{"tag": "a", "text": "查看完整看板", "href": DASHBOARD_URL}])
    return f"🔔 {KEYWORD}提醒 · 测试", paras


def _sign(secret: str, timestamp: str) -> str:
    """飞书签名校验：以 timestamp + 换行 + 密钥 为密钥，对空串做 HmacSHA256 后 Base64。"""
    return base64.b64encode(hmac.new(f"{timestamp}\n{secret}".encode("utf-8"), digestmod=hashlib.sha256).digest()).decode("utf-8")


def _failure(res: dict, http: str = "") -> str:
    """把飞书的返回整理成一句可读的失败说明；业务错误码附排查提示。"""
    code = res.get("code", res.get("StatusCode"))
    where = f" {http}" if http else ""
    why = f"飞书返回{where} code={code} msg={res.get('msg')}" if res else f"飞书返回{where}"
    if code in FEISHU_HINTS:
        why += f"（{FEISHU_HINTS[code]}）"
    elif http.startswith("HTTP 422"):
        why += f"（{HINT_422}）"
    return why


def send_feishu(webhook: str, secret: str, title: str, paras: list, attempts: int = 3):
    """发送富文本消息；返回 (是否成功, 说明)。仅当飞书返回 code == 0 才算成功。"""
    if not webhook.startswith(VALID_WEBHOOK_PREFIXES):
        host = urllib.parse.urlparse(webhook).netloc or "无效地址"
        return False, (
            f"FEISHU_WEBHOOK_URL 格式不对（当前填写的域名是「{host}」，"
            "应以 https://open.feishu.cn/open-apis/bot/v2/hook/ 开头，请检查 GitHub Secrets 是否粘贴错了网页链接）"
        )
    body = {"msg_type": "post", "content": {"post": {"zh_cn": {"title": title, "content": paras}}}}
    if secret:
        ts = str(int(time.time()))
        body.update({"timestamp": ts, "sign": _sign(secret, ts)})
    data = json.dumps(body, ensure_ascii=False).encode("utf-8")
    why = ""
    for i in range(attempts):
        try:
            req = urllib.request.Request(webhook, data=data, headers={"Content-Type": "application/json"}, method="POST")
            with urllib.request.urlopen(req, timeout=15) as resp:
                res = json.loads(resp.read().decode("utf-8"))
            if res.get("code", res.get("StatusCode")) == 0:
                return True, res.get("msg", "success")
            why = _failure(res)
        except urllib.error.HTTPError as e:
            # 非 200：带上飞书返回的正文（里面有 code / msg），不是 JSON 时只保留前 200 字符
            try:
                text = e.read().decode("utf-8", "replace").strip()
            except Exception:
                text = ""
            try:
                res = json.loads(text) if text else {}
            except Exception:
                res = {}
            why = _failure(res, f"HTTP {e.code} {e.reason}") + ("" if res or not text else f"：{text[:200]}")
        except Exception as e:  # 网络异常 / 响应不是 JSON
            why = f"{type(e).__name__}: {e}"
        if i < attempts - 1:
            time.sleep(3 * (i + 1))
    return False, why


def load_state(path: pathlib.Path):
    if not path.exists():
        return None
    state = json.loads(path.read_text(encoding="utf-8"))
    return state if isinstance(state.get("lights"), dict) and state["lights"] else None


def write_state(path: pathlib.Path, lights: dict) -> bool:
    """仅在内容变化时写入，避免产生无意义的提交。"""
    text = json.dumps({"checked_at_bj": bj_now(), "lights": lights}, ensure_ascii=False, indent=2) + "\n"
    if path.exists() and json.loads(path.read_text(encoding="utf-8")).get("lights") == lights:
        return False
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")
    return True


def main() -> int:
    # Windows 下输出被重定向时默认用本地编码（GBK），写不出标题里的表情符号；统一改成 UTF-8
    for stream in (sys.stdout, sys.stderr):
        if getattr(stream, "encoding", "").lower().replace("-", "") != "utf8":
            stream.reconfigure(encoding="utf-8", errors="replace")

    ap = argparse.ArgumentParser(description="飞书变灯提醒")
    ap.add_argument("--dry-run", action="store_true", help="只打印将要发送的消息，不发送、不推进游标")
    ap.add_argument("--test", action="store_true", help="发送一条测试消息，不推进游标")
    ap.add_argument("--init", action="store_true", help="只把游标对齐到各灯最新日期，不补发历史变灯")
    ap.add_argument("--force", action="store_true", help="忽略勿扰时段限制，立即发送")
    ap.add_argument("--signals", default=SIGNALS_PATH, help=argparse.SUPPRESS)
    ap.add_argument("--state", default=STATE_PATH, help=argparse.SUPPRESS)
    args = ap.parse_args()

    snap = json.loads(pathlib.Path(args.signals).read_text(encoding="utf-8"))
    hist = snap.get("light_history")
    # 去掉复制时可能带进来的空格 / 换行（多出一格空白就会让签名对不上）
    webhook = "".join(os.environ.get("FEISHU_WEBHOOK_URL", "").split())
    secret = "".join(os.environ.get("FEISHU_WEBHOOK_SECRET", "").split())
    state_path = pathlib.Path(args.state)

    if args.test:
        if not webhook:
            report("error", "[notify] --test 需要配置 FEISHU_WEBHOOK_URL")
            return 1
        ok, why = send_feishu(webhook, secret, *render_test(snap, secret))
        report("notice" if ok else "error", "[notify] 测试消息已发送" if ok else f"[notify] 测试消息发送失败：{why}")
        return 0 if ok else 1

    if not hist:
        print("[notify] signals.json 缺少 light_history，请先运行 build_dashboard.py", file=sys.stderr)
        return 1
    prev = load_state(state_path)

    if not webhook and not (args.dry_run or args.init):
        # 未配置机器人：完全不启用，连游标也不动；只在日志里留下“本来要发什么”
        note = ""
        if prev is not None:
            alerts, _ = collect_alerts(hist, prev["lights"])
            if alerts:
                note = f"（本次未发送：{_summary(alerts)}）"
        print(f"[skip] 未配置 FEISHU_WEBHOOK_URL，跳过飞书变灯提醒{note}")
        return 0

    if args.init or prev is None:
        new_state = {meta["key"]: _latest(hist[meta["key"]]) for meta in LIGHTS if meta["key"] in hist}
        if args.dry_run:
            print("[dry-run] 将对齐游标到各灯最新日期（不补发历史变灯）: " + ", ".join(f"{k}={v['date']}" for k, v in new_state.items()))
            return 0
        write_state(state_path, new_state)
        print(f"[notify] {'游标已重置' if args.init else '首次运行，游标已对齐'}到各灯最新日期（不补发历史变灯）: "
              + ", ".join(f"{k}={v['date']}" for k, v in new_state.items()))
        return 0

    alerts, new_state = collect_alerts(hist, prev["lights"])
    if not alerts:
        changed = False if args.dry_run else write_state(state_path, new_state)
        print(f"[notify]{'[dry-run] ' if args.dry_run else ' '}无需提醒的变灯（A股 {snap['trade_date']}）" + ("，游标已推进" if changed else ""))
        return 0

    title, paras = render(alerts, hist, snap)
    if args.dry_run:
        print(f"[dry-run] 将发送「{title}」\n" + "\n".join("".join(n.get("text", n.get("href", "")) for n in p) for p in paras))
        return 0
    summary = _summary(alerts)
    now_dt = bj_now_dt()
    if not (args.force or in_send_window(now_dt)):
        print(
            f"[defer] 当前为勿扰时段（{now_dt.strftime('%Y-%m-%d %H:%M')} CST，仅工作日 {SEND_START_HOUR:02d}:00~{SEND_END_HOUR:02d}:00 推送），"
            f"暂缓发送并保留游标，待下个工作日白天补发：{summary}"
        )
        return 0
    ok, why = send_feishu(webhook, secret, title, paras)
    if not ok:
        report("error", f"[notify] 发送失败，游标未推进，下次运行补发：{why}（{summary}）")
        return 1
    write_state(state_path, new_state)
    report("notice", f"[notify] 已发送「{title}」：{summary}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
