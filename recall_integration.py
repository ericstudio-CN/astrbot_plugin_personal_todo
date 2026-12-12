"""Local Recall client. Keep secrets and learning facts out of LLM arguments."""

import asyncio
import os
import re
import time

import httpx


def intent(text):
    text = text.strip().rstrip("？?。")
    if text in ("今天我需要复习什么", "今天需要复习什么", "今天复习什么", "今日学习计划"):
        return "today", ""
    if text in ("哪些课程还有未掌握的内容", "学习进度"):
        return "weak" if "未掌握" in text else "progress", ""
    match = re.fullmatch(r"(?:我的)?(.{1,80}?)进度怎么样", text)
    if match:
        return "progress", match[1]
    return {
        "我最近有哪些错题": ("mistakes", ""),
        "最近有哪些错题": ("mistakes", ""),
        "最近一次考试成绩多少": ("exams", ""),
        "到期复习": ("due", ""),
        "学习连接状态": ("status", ""),
    }.get(text)


class RecallClient:
    def __init__(self, transport=None):
        self.transport = transport
        self.cache = {}

    async def learning(self, path, body=None):
        token = os.getenv("PERSONAL_TODO_RECALL_TOKEN", "")
        if not re.fullmatch(r"[A-Za-z0-9_-]{43}", token):
            raise ValueError("missing grant")
        timeout = 310 if path == "analysis/confirm" else 5
        async with httpx.AsyncClient(
            base_url="http://127.0.0.1:18967/api/service/v1/",
            headers={"Authorization": "Bearer " + token},
            transport=self.transport,
            timeout=timeout,
            trust_env=False,
            follow_redirects=False,
        ) as client:
            call = client.get(path) if body is None else client.post(path, json=body)
            response = await asyncio.wait_for(call, timeout)
            response.raise_for_status()
            return response.json()

    async def query(self, action, course=""):
        if action not in ("today", "progress", "weak", "mistakes", "exams", "due", "status"):
            return "不支持该学习查询"
        token = os.getenv("PERSONAL_TODO_RECALL_TOKEN", "")
        if not token:
            return "尚未配置学习查询"
        if not re.fullmatch(r"[A-Za-z0-9_-]{43}", token):
            return "学习令牌格式无效"
        try:
            return await asyncio.wait_for(self._query(token, action, course), timeout=5)
        except (
            httpx.HTTPError,
            asyncio.TimeoutError,
            ValueError,
            KeyError,
            TypeError,
            AttributeError,
        ):
            return "学习服务暂时不可用，普通待办仍可使用。"

    async def _query(self, token, action, course):
        async with httpx.AsyncClient(
            base_url="http://127.0.0.1:18967/api/service/",
            headers={"Authorization": "Bearer " + token},
            transport=self.transport,
            timeout=3,
            trust_env=False,
            follow_redirects=False,
        ) as client:
            identity = await client.get("identity")
            if identity.status_code == 401:
                self.cache.clear()
                return "学习令牌无效、已过期或已撤销"
            identity.raise_for_status()
            grant = identity.json()
            if not grant.get("course_ids"):
                return "未授权学习课程"
            if action == "status":
                return "Recall 已连接，已绑定课程"
            key = (grant["id"], action, course)
            cached = self.cache.get(key)
            if cached and cached[0] > time.monotonic():
                return cached[1]
            lines = []
            for view in (
                ["today", "due"]
                if action == "today"
                else ["progress" if action == "weak" else action]
            ):
                params = {"limit": 1 if view == "exams" else 15}
                if course:
                    params["course"] = course
                response = await client.get("v1/" + view, params=params)
                if response.status_code == 403:
                    return "未授权该学习查询"
                response.raise_for_status()
                lines.extend(render(view, response.json(), action == "weak"))
            result = "\n".join(lines)
            if len(self.cache) >= 32:
                self.cache.clear()
            self.cache[key] = (time.monotonic() + 10, result)
            return result


def render(view, data, weak):
    title = {
        "today": "今日计划",
        "due": "已到期（可能与计划重合）",
        "progress": "课程进度",
        "mistakes": "当前错题",
        "exams": "最近考试",
    }[view]
    if view == "today":
        title += {"paused": "（已暂停）", "active": "", "absent": "（尚未生成）"}[data["state"]]
    lines = [title]
    for row in data["data"]:
        name = row["name"].replace("\n", " ").replace("\r", " ")
        if view == "progress":
            if weak and row["total"] == row["mastered"]:
                continue
            value = f"已学 {row['studied']}/{row['total']}，掌握 {row['mastered']}"
        elif view == "today":
            kind = {"new": "新题", "due": "复习"}[row["kind"]]
            status = {"pending": "待学", "done": "完成", "skipped": "跳过"}[row["status"]]
            value = f"{kind} {status} {row['amount']} 题"
        elif view == "exams":
            score = (
                "待评" if row["score"] is None else f"{row['score'] / 100:g}/{row['total'] / 100:g}"
            )
            value = f"{score} · {row['at_time']}"
        else:
            value = row["ref"] + " · " + (row["at_time"] or "无客观错误时间")
        lines.append(f"{name} · {value}")
    if len(lines) == 1:
        lines.append("当前范围暂无匹配记录")
    if data["next_offset"] is not None and view != "exams":
        lines.append("仅展示首批记录，完整列表请查看 Recall")
    return lines
