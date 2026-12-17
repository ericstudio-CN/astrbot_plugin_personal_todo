"""Owner FIFO and optional single-worker Modal protocol."""

from __future__ import annotations

import asyncio
import json
import re
from datetime import datetime
from types import SimpleNamespace

import astrbot.api.message_components as Comp
import httpx
from astrbot.api import logger

from .domain import LOCAL_TZ
from .manual_image import (
    DEFAULT_COMMANDS,
    MAX_BYTES,
    ImageError,
    generate,
    image_mime,
    number,
    parse_result,
    read_limited,
    request_config,
)
from .prompt_settings import choose

CONTROLS = ("/绘图队列", "/绘图进度", "/取消绘图", "/清空绘图队列", "/恢复绘图")
FLAGS = (
    "提示词返回",
    "返回提示词",
    "全部返回提示词",
    "全部提示词返回",
    "扩散",
    "轻度扩散",
    "强扩散",
    "不扩散",
)
VERBS = {"/增强画图": "draw", "/补充提示词": "text"}


def parse(raw, image, data):
    cfg = data["settings"]
    verbs = {**{k: "raw" for k in image.get("commands", DEFAULT_COMMANDS)}, **VERBS}
    groups = []
    echo_all = False
    for token in re.finditer(r'"[^"]*"(?=\s|$)|“[^”]*”(?=\s|$)|\S+', raw):
        word = token[0]
        key = word if word.startswith("/") else "/" + word
        if key in verbs and (not groups or word.startswith("/") or key in VERBS):
            groups.append(
                SimpleNamespace(
                    kind=verbs[key],
                    name="",
                    count=None,
                    echo=cfg["echo"],
                    spread=None,
                    parts=[],
                    end=token.end(),
                )
            )
            continue
        if not groups:
            return []
        g = groups[-1]
        if not g.parts and word.isdecimal() and len(word) <= 2 and g.count is None:
            if not 1 <= int(word) <= cfg["group_limit"]:
                raise ImageError("张数超出范围，请查看 /画图 帮助。")
            g.count = int(word)
        elif g.kind != "raw" and not g.parts and re.fullmatch(r"@[\w-]+", word):
            if g.name:
                raise ImageError("每组只能指定一个模板。")
            g.name = word[1:]
        elif g.kind != "raw" and word in FLAGS:
            if word.startswith("全部"):
                echo_all = True
            elif "返回" in word:
                g.echo = True
            else:
                g.spread = word
        else:
            if g.parts:
                g.parts.append(raw[g.end : token.start()] or " ")
            g.parts.append(word)
        g.end = token.end()
    for g in groups:
        g.prompt = "".join(g.parts)
        if g.prompt == "帮助" and g.kind == "raw":
            raise ImageError("请单独发送 /画图 帮助。")
        if not g.prompt.strip():
            raise ImageError("请输入提示词，例如 /增强画图 3 雨景。")
        if len(g.prompt) > 4000:
            raise ImageError("每组最多 4000 字。")
        g.count = g.count or (cfg["default_count"] if cfg["multi"] and g.kind != "text" else 1)
        if g.spread is None and g.kind != "raw" and cfg["variation"] and g.count > 1:
            g.spread = cfg["default_spread"]
        if g.spread in ("不扩散", "关闭"):
            g.spread = None
        if g.spread and not cfg["variation"]:
            raise ImageError("扩散未开启。")
        if g.kind != "raw":
            g.echo |= echo_all
            if not cfg["enabled"]:
                raise ImageError("提示词增强未开启。")
            choose(data, "template" if g.name else "default", name=g.name)
        if g.kind == "text" and g.count > 1 and not g.spread:
            raise ImageError("多份文本请使用 /补充提示词 3 扩散 内容。")
    total = sum(g.count for g in groups)
    if total > cfg["total_limit"] or total > 1 and not cfg["multi"]:
        raise ImageError("连续绘图关闭或超过单条消息上限。")
    return groups


async def expand(service, data, origin, g):
    if g.kind == "raw":
        return [g.prompt] * g.count
    out = []
    while True:
        amount = (
            min(g.count - len(out), max(1, data["settings"]["tokens"] // 450)) if g.spread else 1
        )
        result = await service.enhance(
            data,
            g.prompt,
            source="仅增强" if g.kind == "text" else "手动绘图",
            origin=origin,
            mode="template" if g.name else "default",
            name=g.name,
            spread=g.spread,
            count=amount,
            previous=out,
        )
        if result["fallback"]:
            g.fallback = True
            return [g.prompt] * g.count
        if not result["success"]:
            raise ImageError(result["error"])
        if not g.spread:
            return [result["enhanced"]] * g.count
        out.extend(result["variants"])
        if len(out) == g.count:
            return out


async def api(client, url, headers, method="GET", body=None):
    async with client.stream(
        method, url, headers={**headers, "Accept-Encoding": "identity"}, json=body
    ) as r:
        raw = await read_limited(r, MAX_BYTES * 2)
    return await asyncio.to_thread(json.loads, raw)


async def supports(client, url, headers, mode):
    if mode == "legacy":
        return False
    if mode == "auto" and not url.host.endswith(".modal.run"):
        return False
    try:
        health = await api(client, url.copy_with(path="/health"), headers)
        if health.get("batch_protocol") == "qwen-fifo-1":
            return True
    except Exception:
        pass
    if mode == "batch":
        raise ImageError("需要 Modal v0.4 批量接口。")
    return False


class Queue:
    def __init__(self, plugin):
        self.p = plugin
        self.jobs = []
        self.serial = 0
        self.tasks = set()

    def checkpoint(self, j=None):
        key = "drawing:pending:" + self.p.owner
        if j is None:
            return self.p.store.get_meta(key)
        state = dict(
            job=j.job,
            done=j.done,
            total=j.total,
            url=j.image["base_url"],
            origin=j.event.unified_msg_origin,
        )
        self.p.store.set_meta(key, state if j.done < j.total and not j.cancel else None)

    def control(self, raw, event):
        cmd, *args = raw.split()
        pending = self.checkpoint()
        if cmd == "/恢复绘图" or cmd == "/取消绘图" and pending and not self.jobs:
            if self.jobs or not pending:
                return "请等待队列结束。" if self.jobs else "无待恢复任务。"
            image = self.p.config.get("image_generation", {})
            if (
                image.get("enabled") is not True
                or pending["url"] != image.get("base_url")
                or pending["origin"] != event.unified_msg_origin
            ):
                return "生图地址或会话变化，无法恢复。"
            self.serial += 1
            j = SimpleNamespace(
                **pending,
                id=self.serial,
                charged=pending["total"],
                key="",
                stage="恢复",
                owner=self.p.owner,
                event=event,
                image=dict(image),
                cancel=cmd == "/取消绘图",
            )
            self.jobs.append(j)
            task = asyncio.create_task(self.run(j))
            self.tasks.add(task)
            task.add_done_callback(self.tasks.discard)
            return "正在恢复原任务，不会重新生成。" if not j.cancel else "正在请求取消。"
        if cmd == "/清空绘图队列":
            for j in self.jobs[1:]:
                j.cancel = True
            return "已取消等待中的任务。"
        if not self.jobs:
            if pending:
                return f"上次批量作业已发送 {pending['done']}/{pending['total']}，可用 /恢复绘图 继续取图或 /取消绘图 停止。"
            return "当前没有绘图任务。"
        if cmd == "/取消绘图":
            for j in self.jobs:
                if not args or args == [str(j.id)]:
                    j.cancel = True
                    return "已请求停止剩余图片，已提交部分可能计费。"
            return "未找到任务编号。"
        return "\n".join(f"#{j.id} {j.stage} {j.done}/{j.total}" for j in self.jobs)

    def quota(self, owner):
        day = datetime.now(LOCAL_TZ).date().isoformat()
        saved = self.p.store.get_meta("manual_images:" + owner) or {}
        return dict(day=day, keys=saved.get("keys", []) if saved.get("day") == day else [])

    async def close(self):
        for t in list(self.tasks):
            t.cancel()
        await asyncio.gather(*self.tasks, return_exceptions=True)

    async def submit(self, event, groups, data, image, key):
        cfg = data["settings"]
        total = sum(g.count for g in groups if g.kind != "text")
        owner = self.p.owner
        quota = self.quota(owner)
        if (
            any(j.key == key for j in self.jobs)
            or key in quota["keys"]
            or key in self.p.enhancer.recent
        ):
            raise ImageError("这条指令已经处理过了。")
        if len(self.jobs) >= cfg["queue_limit"]:
            raise ImageError("绘图队列已满。")
        limit = number(image, "daily_limit", 5, 0, 100)
        if total:
            request_config(image, "check")
            reserved = sum(j.total - j.charged for j in self.jobs if not j.cancel)
            if len(quota["keys"]) + reserved + total > limit:
                raise ImageError(
                    f"需要 {total} 张，今日剩余额度 {max(0, limit - len(quota['keys']) - reserved)} 张。"
                )
        self.serial += 1
        j = SimpleNamespace(
            id=self.serial,
            total=total,
            charged=0,
            done=0,
            key=key,
            cancel=False,
            stage="等待",
            owner=owner,
            event=event,
            groups=groups,
            data=data,
            image=dict(image),
            limit=limit,
        )
        self.jobs.append(j)
        self.p.enhancer.recent.append(key)
        task = asyncio.create_task(self.run(j))
        self.tasks.add(task)
        task.add_done_callback(self.tasks.discard)
        return f"绘图任务 #{j.id} 已排队，共 {total} 张。" if total and cfg["progress"] else None

    def check(self, j):
        if (
            self.p._closing
            or not self.p._owned_chat(j.event)
            or j.image != self.p.config.get("image_generation")
        ):
            raise ImageError("授权或配置变化，已停止。")
        if j.cancel:
            raise ImageError("已取消。")

    def charge(self, j, n):
        self.check(j)
        q = self.quota(j.owner)
        if len(q["keys"]) + n > j.limit or not j.charged and j.key in q["keys"]:
            raise ImageError("额度不足或重复消息。")
        q["keys"].extend(
            j.key if i == 0 else f"{j.key}:{i}" for i in range(j.charged, j.charged + n)
        )
        self.p.store.set_meta("manual_images:" + j.owner, q)
        j.charged += n

    async def send(self, j, msg):
        if not self.p._owned_chat(j.event) or self.p._closing:
            return
        if isinstance(msg, bytes):
            msg = j.event.chain_result([await asyncio.to_thread(Comp.Image.fromBytes, msg)])
        else:
            msg = j.event.plain_result(msg)
        await asyncio.wait_for(j.event.send(msg), 30)

    async def run(self, j):
        try:
            async with self.p.manual_images.lock:
                if hasattr(j, "job"):
                    url, headers, _ = request_config(j.image, "check")
                    async with httpx.AsyncClient(timeout=20, trust_env=False) as client:
                        await asyncio.wait_for(
                            self.poll(
                                j, client, url.copy_with(path="/v1/images/batches"), headers, j.job
                            ),
                            3900,
                        )
                    return
                self.check(j)
                j.stage = "增强"
                prompts = []
                for index, g in enumerate(j.groups, 1):
                    self.check(j)
                    values = await expand(self.p.enhancer, j.data, j.event.unified_msg_origin, g)
                    self.check(j)
                    if getattr(g, "fallback", False):
                        await self.send(j, f"第 {index} 组增强失败，按原文绘图。")
                    elif g.kind == "text" or g.echo and g.kind == "draw":
                        for i, value in enumerate(values if g.spread else values[:1], 1):
                            await self.send(j, f"第 {index} 组 · 提示词 {i}\n{value}")
                    if g.kind != "text":
                        prompts.extend(values)
                if prompts:
                    await self.images(j, prompts)
        except Exception as exc:
            logger.warning("绘图 #%s %s失败 %s", j.id, j.stage, type(exc).__name__)
            reason = str(exc) if isinstance(exc, ImageError) else "请求异常，未自动重试。"
            try:
                await self.send(j, f"#{j.id} {j.stage}停止，已发送 {j.done}/{j.total}。{reason}")
            except Exception:
                logger.warning("绘图状态通知发送失败")
        finally:
            self.jobs.remove(j)

    async def images(self, j, prompts):
        url, headers, body = request_config(j.image, prompts[0])
        timeout = number(j.image, "timeout_seconds", 120, 5, 600)
        j.stage = "生图"
        async with httpx.AsyncClient(timeout=20, trust_env=False) as client:
            if len(prompts) > 1 and await supports(
                client, url, headers, j.data["settings"]["transport"]
            ):
                if self.checkpoint():
                    raise ImageError("上次任务尚未结束，请先 /恢复绘图 或 /取消绘图。")
                self.charge(j, len(prompts))
                root = url.copy_with(path="/v1/images/batches")
                state = await api(client, root, headers, "POST", {"prompts": prompts})
                job = state["job"]
                if not re.fullmatch("[a-f0-9]{32}", job):
                    raise ImageError("任务编号异常。")
                j.job = job
                self.checkpoint(j)
                await asyncio.wait_for(self.poll(j, client, root, headers, job), 3900)
                return
            for prompt in prompts:
                j.stage = "生图"
                self.charge(j, 1)
                png = await asyncio.wait_for(
                    generate(url, headers, dict(body, prompt=prompt)), timeout
                )
                j.stage = "图片发送"
                await self.send(j, png)
                j.done += 1

    async def poll(self, j, client, root, headers, job):
        def path(s):
            return root.copy_with(path=f"{root.path}/{job}/{s}")

        try:
            while j.done < j.total:
                self.check(j)
                j.stage = "生图"
                state = await api(client, path(j.done), headers)
                if "data" not in state:
                    if state.get("state") != "running":
                        raise ImageError("GPU 作业停止。")
                    await asyncio.sleep(3)
                    continue
                png = await asyncio.to_thread(lambda: parse_result(json.dumps(state)))
                if not isinstance(png, bytes) or len(png) > MAX_BYTES:
                    raise ImageError("批量图片无效。")
                image_mime(png)
                self.check(j)
                j.stage = "图片发送"
                await self.send(j, png)
                j.done += 1
                self.checkpoint(j)
                try:
                    await api(client, path(j.done - 1), headers, "POST")
                except Exception:
                    logger.warning("批量图片缓存清理失败，等待服务端过期")
        finally:
            if j.done < j.total and j.cancel and self.p.owner == j.owner:
                await api(client, path("cancel"), headers, "POST")
                self.checkpoint(j)
