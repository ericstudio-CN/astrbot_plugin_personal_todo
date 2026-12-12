"""Learning subscriptions and daily deliveries on the existing Todo worker."""

import asyncio
import json
import re
import time
from datetime import datetime, timedelta, timezone
from zoneinfo import ZoneInfo

import httpx

from .storage import retry_delay


def zone(name):
    if name == "UTC":
        return timezone.utc
    return timezone(timedelta(hours=8)) if name == "Asia/Shanghai" else ZoneInfo(name)


def prefs(store, owner):
    return {
        "enabled": False,
        "brief": True,
        "clock": "08:00",
        "zone": "Asia/Shanghai",
        "paused": {},
        "mute": "",
        **store.get_meta("learning:" + owner, {}),
    }


def exams(db, owner, now, tz, keyword=""):
    today = datetime.fromtimestamp(now, tz).date()
    rows = db.execute(
        """SELECT title,due_at FROM tasks JOIN exam_tasks ON tasks.id=task_id
        WHERE owner=? AND status='pending' AND due_at>? ORDER BY due_at""",
        (owner, now),
    )
    return [
        f"{title} · {date:%m月%d日} · 还有 {(date.date() - today).days} 天"
        for title, due in rows
        if keyword in title
        for date in [datetime.fromtimestamp(due, tz)]
    ]


def sync(store, owner, now, local, snap, cfg):
    if snap.get("complete") is not True or not isinstance(snap["items"], list):
        raise ValueError("incomplete")
    db = store._conn
    day = local.date().isoformat()
    courses = snap["courses"]
    jobs = []
    for item in snap["items"]:
        cid = item["course"]
        if cid not in courses or item["status"] not in ("pending", "done", "skipped"):
            raise ValueError("invalid task")
        state = item["status"]
        if state == "pending" and (item["paused"] or cid in cfg["paused"]):
            state = "paused"
        due = item["due_at"]
        at = int(datetime.fromisoformat(due.replace("Z", "+00:00")).timestamp()) if due else now
        # A plan-only task appears in the brief. Future SM-2 dates never trigger early.
        if not item["due"] and state == "pending":
            state = "planned"
        jobs.append(("recall", item["external_id"], json.dumps(item), state, at))
    jobs.append(
        (
            "brief",
            "daily",
            "{}",
            "pending" if cfg["brief"] else "paused",
            int(
                local.replace(
                    hour=int(cfg["clock"][:2]),
                    minute=int(cfg["clock"][3:]),
                    second=0,
                    microsecond=0,
                ).timestamp()
            ),
        )
    )
    with db:
        db.execute(
            """UPDATE learning_jobs SET state='pending'
                      WHERE owner=? AND state='processing' AND lease<=?""",
            (owner, now),
        )
        db.execute(
            """UPDATE learning_jobs SET state=CASE WHEN day=? THEN 'cancelled' ELSE 'expired' END
            WHERE owner=? AND state IN ('pending','planned','paused')""",
            (day, owner),
        )
        for source, key, payload, state, at in jobs:
            db.execute(
                """INSERT INTO learning_jobs(owner,source,external_id,day,payload,state,available)
                VALUES(?,?,?,?,?,?,?) ON CONFLICT(owner,source,external_id,day) DO UPDATE SET
                payload=excluded.payload,
                state=CASE WHEN learning_jobs.state IN ('failed','uncertain') THEN learning_jobs.state
                    WHEN sent_at IS NOT NULL AND excluded.state='pending' THEN 'sent'
                    WHEN learning_jobs.state='processing' AND lease>? THEN 'processing'
                    ELSE excluded.state END,
                available=CASE WHEN attempts>0 THEN max(available,excluded.available)
                    ELSE excluded.available END""",
                (owner, source, key, day, payload, state, at, now),
            )


def brief(store, owner, now, cfg, snap):
    lines = ["📚 今日学习简报 · " + snap["day"] + " " + snap["timezone"]]
    totals = [0] * 5
    for cid, name in snap["courses"].items():
        if cid in cfg["paused"]:
            continue
        rows = [r for r in snap["items"] if r["course"] == cid]
        plan = [r for r in rows if r["kind"] != "review"]
        done, pending = (sum(r["status"] == s for r in plan) for s in ("done", "pending"))
        today, late = (
            sum(r["due"] == s and r["status"] == "pending" for r in rows)
            for s in ("today", "overdue")
        )
        totals = [a + b for a, b in zip(totals, (len(plan), done, pending, today, late))]
        lines.append(
            f"{name} · 计划 {len(plan)}，完成 {done}，待办 {pending}，今日到期 {today}，逾期 {late}"
        )
    lines.append("合计 · 计划 {}，完成 {}，待办 {}，今日到期 {}，逾期 {}".format(*totals))
    lines.append("计划与到期可能重合，已暂停课程未列出。")
    upcoming = exams(store._conn, owner, now, zone(cfg["zone"]))
    if upcoming:
        lines.extend(["近期考试", *upcoming[:5]])
    todo = [
        r[0]
        for r in store._conn.execute(
            """SELECT title FROM tasks
        WHERE owner=? AND status='pending' AND due_at<=?
        AND id NOT IN (SELECT task_id FROM exam_tasks) ORDER BY due_at LIMIT 6""",
            (owner, now + 86400),
        )
    ]
    if todo:
        lines.extend(["待办 · 逾期及未来24小时", *todo[:6]])
    return "\n".join(lines)


async def tick(plugin, now):
    store, owner = plugin.store, plugin.owner
    cfg = prefs(store, owner)
    origin = store.get_meta("origin:" + owner)
    if not cfg["enabled"] or not origin or now < getattr(plugin, "_next_learning", 0):
        return
    plugin._next_learning = now + 60
    snap = await plugin.recall.learning("reminders")
    if plugin._closing or owner != plugin.owner or cfg != prefs(store, owner):
        return
    local = datetime.fromtimestamp(now, zone(cfg["zone"]))
    day = local.date().isoformat()
    sync(store, owner, now, local, snap, cfg)
    if cfg["mute"] == day or snap.get("paused") or origin != store.get_meta("origin:" + owner):
        return
    db = store._conn
    # One combined send, with the existing lease length and retry policy.
    with db:
        claimed = db.execute(
            """UPDATE learning_jobs SET state='processing',lease=?,attempts=attempts+1
            WHERE owner=? AND day=? AND state='pending' AND available<=?
            RETURNING source,external_id,payload,attempts""",
            (now + 120, owner, day, now),
        ).fetchall()
    if not claimed:
        return
    if any(r["source"] == "brief" for r in claimed):
        message = brief(store, owner, now, cfg, snap)
    else:
        counts = {}
        for row in claimed:
            name = snap["courses"][json.loads(row["payload"])["course"]]
            counts[name] = counts.get(name, 0) + 1
        message = "到期复习 · " + "，".join(f"{name} {n} 道" for name, n in counts.items())
    outcome = "sent"
    try:
        await plugin._send(origin, message)
    except asyncio.TimeoutError:
        outcome = "uncertain"
    except Exception:
        outcome = "pending"
    with db:
        for source, key, _, attempts in claimed:
            state = "failed" if outcome == "pending" and attempts >= 5 else outcome
            pk = (owner, source, key, day)
            db.execute(
                """UPDATE learning_jobs SET state=?,lease=0,available=?,sent_at=?
                WHERE owner=? AND source=? AND external_id=? AND day=? AND state='processing'""",
                (state, now + retry_delay(attempts), now if state == "sent" else None, *pk),
            )
            db.execute("INSERT INTO learning_audit VALUES(?,?,?,?,?,?)", (*pk, now, state))


def action(text):
    text = text.strip().rstrip("。？?")
    if text in ("今天的学习计划完成了吗", "给我看看今天的学习简报", "今日学习简报", "学习简报"):
        return "brief", ""
    if text in ("近期考试", "查看近期考试", "考试倒计时"):
        return "exams", ""
    if text in ("今天暂时不提醒", "今天暂停学习提醒", "今天不提醒"):
        return "mute", ""
    if text in ("学习提醒设置", "查询学习提醒设置", "查询当前提醒设置"):
        return "settings", ""
    if text in ("确认付费分析", "取消学习分析"):
        return "confirm" if text.startswith("确认") else "cancel", ""
    for pattern, name in [
        (r"(开启|关闭)(?:每日)?学习提醒", "switch"),
        (r"(开启|关闭)(?:每日学习|每日|学习)简报", "daily"),
        (r"(暂停|恢复)(.{1,80}?)提醒", "course"),
        (r"每天(?:早上)?(八点|(?:[01]?\d|2[0-3]):[0-5]\d)提醒我学习", "clock"),
        (r"学习时区 (\S{1,60})", "zone"),
        (r"(标记考试|取消考试标记) #?(\d{1,12})", "mark"),
        (r"距离(.+?)考试还有多久", "exams"),
        (r"分析(?:我)?最近(七|三十|7|30)天的学习情况", "analysis"),
        (r"分析一下我目前最薄弱的知识点", "analysis"),
    ]:
        match = re.fullmatch(pattern, text)
        if match:
            return name, match.groups()


async def handle(plugin, event, query):
    store, owner = plugin.store, plugin.owner
    origin = event.unified_msg_origin
    cfg = prefs(store, owner)
    now = int(time.time())
    op, args = query
    db = store._conn
    if op == "settings":
        return "学习提醒%s，简报%s %s %s，暂停课程 %s，静默日 %s" % (
            "开启" if cfg["enabled"] else "关闭",
            "开启" if cfg["brief"] else "关闭",
            cfg["clock"],
            cfg["zone"],
            "、".join(cfg["paused"].values()) or "无",
            cfg["mute"] or "无",
        )
    if op == "mark":
        key = int(args[1])
        task = store.get_task(key, owner)
        if not task or not task["due_at"] or task["status"] != "pending":
            return "请先创建有截止时间的待办，并指定有效编号。"
        with db:
            if args[0] == "标记考试":
                db.execute("INSERT OR IGNORE INTO exam_tasks VALUES(?)", (key,))
            else:
                db.execute("DELETE FROM exam_tasks WHERE task_id=?", (key,))
        return "考试标记已更新，考前提醒沿用待办提醒时间。"
    if op == "exams":
        return (
            "\n".join(exams(db, owner, now, zone(cfg["zone"]), args[0] if args else "")[:10])
            or "没有已登记的近期考试"
        )
    if op == "brief":
        return brief(store, owner, now, cfg, await plugin.recall.learning("reminders"))
    if op == "switch":
        cfg["enabled"] = args[0] == "开启"
        if cfg["enabled"]:
            cfg["mute"] = ""
    elif op == "daily":
        cfg["brief"] = args[0] == "开启"
        if cfg["brief"]:
            cfg["enabled"] = True
    elif op == "clock":
        cfg.update(
            enabled=True, brief=True, clock="08:00" if args[0] == "八点" else args[0].zfill(5)
        )
    elif op == "zone":
        zone(args[0])
        cfg["zone"] = args[0]
    elif op == "mute":
        cfg["mute"] = datetime.fromtimestamp(now, zone(cfg["zone"])).date().isoformat()
    elif op == "course":
        courses = (await plugin.recall.learning("reminders"))["courses"]
        if owner != plugin.owner or plugin._closing:
            return "操作已取消"
        cfg = prefs(store, owner)
        cid = next((k for k, v in courses.items() if v == args[1]), None)
        if not cid:
            return "找不到已授权课程，请输入课程全名"
        if args[0] == "暂停":
            cfg["paused"][cid] = args[1]
        else:
            cfg["paused"].pop(cid, None)
    elif op == "analysis":
        plugin.pending_analysis = None
        days = 30 if args and args[0] in ("三十", "30") else 7
        data = await plugin.recall.learning("analysis/preview", {"days": days})
        plugin.pending_analysis = (owner, origin, data["ticket"], time.monotonic() + 115)
        scope = "进度与计划"
        if "catalog" in data["sources"]:
            scope += "、知识点"
        if "wrong" in data["sources"]:
            scope += "、错题及作答样本"
        return (
            f"分析 {'、'.join(data['courses'])}，{data['since']} 至 {data['until']}。"
            f"Recall 将向模型发送{scope}。{data['model']} / {data['mode']}，可能产生 API 费用，"
            f"预算预留 ¥{data['ceiling'] / 1000000:.6f}。{data['warning']}"
            "请在 115 秒内回复「确认付费分析」或「取消学习分析」。"
        )
    elif op in ("confirm", "cancel"):
        pending = getattr(plugin, "pending_analysis", None)
        plugin.pending_analysis = None
        if op == "cancel":
            return "已取消待确认分析"
        if not pending or pending[:2] != (owner, origin) or pending[3] <= time.monotonic():
            return "没有有效预览，请重新申请分析"
        data = await plugin.recall.learning(
            "analysis/confirm", {"ticket": pending[2], "confirmed": True}
        )
        return "\n".join(
            label + " · " + data[key]
            for label, key in zip(
                ("学习情况", "薄弱项", "错因", "AI 推断", "建议", "强化练习"),
                ("analysis", "weaknesses", "errors", "inference", "suggestions", "practice"),
            )
        )
    else:
        return "不支持的操作"
    store.set_meta("learning:" + owner, cfg)
    plugin._next_learning = 0
    return await handle(plugin, event, ("settings", ""))


async def safe_handle(plugin, event, query):
    if not plugin._owned_chat(event) or plugin._closing or not plugin.store:
        return "学习查询未获授权"
    try:
        return await handle(plugin, event, query)
    except httpx.HTTPStatusError as exc:
        return {
            401: "学习令牌失效",
            403: "未授权相关课程或数据",
            409: "考试进行中、重复请求或预览已失效",
            422: "学习记录不足或范围无效",
            429: "预算不足或服务繁忙",
        }.get(exc.response.status_code, "学习服务异常")
    except (ValueError, KeyError, TypeError, httpx.HTTPError, asyncio.TimeoutError):
        return "请检查学习服务连接、授权或时区；如已确认分析请先查看 Recall 记录。"
