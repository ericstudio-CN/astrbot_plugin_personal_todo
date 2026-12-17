"""Owner FIFO and optional single-worker Modal protocol."""

from __future__ import annotations

import asyncio
import base64
import json
import re
import time
import zlib
from datetime import datetime
from types import SimpleNamespace
from uuid import uuid4

import astrbot.api.message_components as Comp
import httpx
from astrbot.api import logger

from . import billing
from .domain import LOCAL_TZ
from .manual_image import (
    DEFAULT_COMMANDS,
    MAX_BYTES,
    ImageError,
    generate,
    number,
    read_limited,
    request_config,
)
from .prompt_settings import choose

CONTROLS = (
    "/绘图队列",
    "/绘图进度",
    "/取消绘图",
    "/清空绘图队列",
    "/恢复绘图",
    "/绘图模式",
    "/绘图费用",
    "/经济模式",
    "/均衡模式",
    "/极速模式",
)
LANES = {"经济": 1, "均衡": 2, "极速": 3}
FLAGS = (
    "提示词返回",
    "返回提示词",
    "全部返回提示词",
    "全部提示词返回",
    "扩散",
    "标准扩散",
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
                g.spread = "扩散" if word == "标准扩散" else word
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


async def expand(service, data, origin, g, meter):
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
            context=getattr(g, "hint", None),
        )
        billing.usage(meter, result)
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


def batch_client(image):
    read = max(120, number(image, "timeout_seconds", 120, 5, 600))
    return httpx.AsyncClient(timeout=httpx.Timeout(20, read=read), trust_env=False)


async def api(client, url, headers, method="GET", body=None):
    fetch = method == "GET" and "/images/batches/" in url.path
    phase = "等待响应头"
    start = time.monotonic()
    try:
        async with client.stream(
            method,
            url,
            headers={**headers, "Accept-Encoding": "identity"},
            json=body,
            **({} if fetch else {"timeout": 20}),
        ) as r:
            phase = "读取正文"
            if fetch and r.status_code in (408, 429, 500, 502, 503, 504):
                raise httpx.ReadError(f"HTTP {r.status_code}")
            if fetch and r.status_code in (404, 410):
                raise ImageError("原任务或图片缓存已不存在，未重新生成。")
            raw = await read_limited(r, MAX_BYTES * 2)
            size = r.headers.get("content-length")
            if size and len(raw) != int(size):
                raise httpx.ReadError("响应不完整")
        phase = "解析正文"
        result = await asyncio.to_thread(json.loads, raw)
        if not isinstance(result, dict):
            raise ImageError("批量接口没有返回 JSON 对象。")
        if fetch:
            logger.info(
                "批量 GET index=%s HTTP=%s bytes=%s elapsed=%.2fs",
                url.path.split("/")[-1],
                r.status_code,
                len(raw),
                time.monotonic() - start,
            )
        return result
    except Exception as exc:
        if fetch:
            logger.warning(
                "批量 GET index=%s %s失败 %s elapsed=%.2fs",
                url.path.split("/")[-1],
                phase,
                type(exc).__name__,
                time.monotonic() - start,
            )
        raise


def decode_png(data):
    if not isinstance(data, list) or len(data) != 1 or not isinstance(data[0], dict):
        raise ImageError("批量图片 data 格式无效。")
    value = data[0].get("b64_json")
    if not isinstance(value, str) or not value or len(value) > 4 * ((MAX_BYTES + 2) // 3):
        raise ImageError("缺少有效的 b64_json。")
    try:
        png = base64.b64decode(value, validate=True)
    except ValueError:
        raise ImageError("图片 Base64 不完整。") from None
    if len(png) > MAX_BYTES or not png.startswith(b"\x89PNG\r\n\x1a\n\x00\x00\x00\rIHDR"):
        raise ImageError("批量结果不是有效 PNG。")
    pos = 8
    pixels = False
    while pos + 12 <= len(png):
        n = int.from_bytes(png[pos : pos + 4], "big")
        end = pos + 8 + n
        if end + 4 > len(png) or zlib.crc32(png[pos + 4 : end]) != int.from_bytes(
            png[end : end + 4], "big"
        ):
            break
        kind = png[pos + 4 : pos + 8]
        pos = end + 4
        if kind == b"IDAT" and n:
            pixels = True
        if kind == b"IEND":
            if pixels and not n and pos == len(png):
                return png
            break
    raise ImageError("PNG 不完整或校验失败。")


async def supports(client, url, headers, mode):
    if mode == "legacy":
        return False
    if mode == "auto" and not url.host.endswith(".modal.run"):
        return False
    try:
        health = await api(client, url.copy_with(path="/health"), headers)
        if health.get("batch_protocol") == "qwen-fifo-1":
            return "pipeline" if health.get("pipeline_protocol") == "qwen-feed-1" else True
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
        key = "drawing:pending:" + (j.owner if j else self.p.owner)
        if j is None:
            return self.p.store.get_meta(key)
        state = dict(
            meter=getattr(j, "meter", None),
            job=j.job,
            done=j.done,
            total=j.total,
            url=j.image["base_url"],
            origin=j.event.unified_msg_origin,
        )
        self.p.store.set_meta(key, state if j.done < j.total and not j.cancel else None)

    async def command(self, raw, event):
        cmd, *args = raw.split()
        if cmd not in ("/绘图模式", "/绘图费用", "/经济模式", "/均衡模式", "/极速模式"):
            return self.control(raw, event)
        data = self.p.enhancer.read()
        cfg = data["settings"]
        if cmd == "/绘图费用":
            if args and args not in (["开启"], ["关闭"]):
                raise ImageError("用法：/绘图费用 开启 或 关闭")
            if args:
                cfg["receipt"] = args == ["开启"]
            reply = "绘图费用回执已" + ("开启" if cfg["receipt"] else "关闭")
        else:
            if cmd != "/绘图模式":
                args = [cmd[1:-2]]
            if args:
                speed = "".join(args).removesuffix("模式")
                if speed not in LANES:
                    raise ImageError("可用模式：经济、均衡、极速。")
                cfg["speed"] = speed
            speed = cfg["speed"]
            policy = {
                "经济": "全部提示词就绪后启动 GPU",
                "均衡": "首份就绪后启动 GPU",
                "极速": "GPU 加载与增强并行",
            }[speed]
            reply = f"当前{speed}模式，同时增强最多 {LANES[speed]} 组。{policy}。" + (
                "需 Modal v0.5，等词 30 秒后释放，后续到达自动续跑。旧接口等全部增强完成。"
                if speed != "经济"
                else ""
            )
        if args:
            await self.p.enhancer.manage("save", dict(data=data))
        return reply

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
            meter=billing.meter(cfg),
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
            raise ImageError("会话不可用，未发送。")
        if isinstance(msg, bytes):
            msg = j.event.chain_result([await asyncio.to_thread(Comp.Image.fromBytes, msg)])
        else:
            msg = j.event.plain_result(msg)
        await asyncio.wait_for(j.event.send(msg), 30)

    async def prepare(self, j, feed=None):
        lanes = LANES[j.meter["mode"]]
        prompts = []
        sem = asyncio.Semaphore(lanes)

        async def one(g):
            async with sem:
                self.check(j)
                return await expand(self.p.enhancer, j.data, j.event.unified_msg_origin, g, j.meter)

        groups = j.groups
        split = (
            (lanes == 3 or feed is not None)
            and len(groups) == 1
            and groups[0].spread
            and groups[0].count > 1
        )
        if split:
            original = groups[0]
            size = min(lanes, original.count)
            groups = [
                SimpleNamespace(
                    **{
                        **vars(original),
                        "count": (1 if k == 0 else original.count - 1)
                        if lanes == 2
                        else original.count // size + int(k < original.count % size),
                        "hint": {"扩散侧重（只调整未限定细节）": hint},
                    }
                )
                for k, hint in enumerate(("光影和环境", "构图和视角", "主体细节与动态")[:size])
            ]
        tasks = [asyncio.create_task(one(g)) for g in groups]
        seen = set()
        offset = 0
        try:
            for index, (g, t) in enumerate(zip(groups, tasks), 1):
                values = await t
                self.check(j)
                if split:
                    for value in values:
                        normalized = "".join(value.split()).casefold()
                        if normalized in seen:
                            raise ImageError("并行扩散出现重复内容，停止后续绘图。")
                        seen.add(normalized)
                if feed and g.kind != "text":
                    await feed(values)
                if getattr(g, "fallback", False):
                    await self.send(j, f"第 {index} 组增强失败，按原文绘图。")
                elif g.kind == "text" or g.echo and g.kind == "draw":
                    for i, value in enumerate(values if g.spread else values[:1], 1):
                        await self.send(
                            j, f"第 {1 if split else index} 组 · 提示词 {i + offset}\n{value}"
                        )
                if split:
                    offset += len(values)
                if g.kind != "text":
                    prompts.extend(values)
            return prompts
        finally:
            for t in tasks:
                t.cancel()
            await asyncio.gather(*tasks, return_exceptions=True)

    async def pipeline(self, j):
        """Negotiate once. Only fall back before any GPU request."""
        if not j.total or j.meter["mode"] == "经济" or not any(g.kind == "draw" for g in j.groups):
            return False
        url, headers, _ = request_config(j.image, "check")
        async with batch_client(j.image) as client:
            j.protocol = await supports(client, url, headers, j.data["settings"]["transport"])
            if j.protocol != "pipeline":
                logger.info("绘图 #%s 未启用动态接口，使用兼容流程", j.id)
                return False
            if self.checkpoint():
                raise ImageError("有待恢复任务，请先 /恢复绘图 或 /取消绘图。")
            root = url.copy_with(path="/v1/images/pipelines")
            batch = url.copy_with(path="/v1/images/batches")
            job = uuid4().hex
            fed = 0
            reader = None
            starter = None

            async def begin():
                self.charge(j, j.total)
                j.job = job
                self.checkpoint(j)
                result = await api(client, root, headers, "POST", dict(job=job, total=j.total))
                if result.get("job") != job:
                    raise ImageError("流水线任务编号不一致。")
                logger.info("绘图 #%s %s模式 GPU 作业已提交", j.id, j.meter["mode"])

            async def feed(values):
                nonlocal starter, reader, fed
                self.check(j)
                if starter is None:
                    starter = asyncio.create_task(begin())
                await asyncio.shield(starter)
                self.check(j)
                result = await api(
                    client,
                    root.copy_with(path=f"{root.path}/{job}/{fed}"),
                    headers,
                    "POST",
                    dict(prompts=values),
                )
                if result.get("index") != fed or result.get("accepted") != len(values):
                    raise ImageError("提示词追加未确认。")
                fed += len(values)
                j.fed = fed
                self.checkpoint(j)
                logger.info("绘图 #%s 提示词就绪 %s/%s", j.id, fed, j.total)
                if reader is None:
                    reader = asyncio.create_task(self.poll(j, client, batch, headers, job))

            try:
                if j.meter["mode"] == "极速":
                    starter = asyncio.create_task(begin())
                await self.prepare(j, feed)
                if fed != j.total or reader is None:
                    raise ImageError("流水线输入数量不匹配。")
                await reader
                return True
            finally:
                if starter:
                    await asyncio.gather(starter, return_exceptions=True)
                if reader and not reader.done():
                    reader.cancel()
                    await asyncio.gather(reader, return_exceptions=True)
                elif reader and not reader.cancelled():
                    reader.exception()
                if fed < j.total and hasattr(j, "job"):
                    try:
                        await api(
                            client,
                            batch.copy_with(path=f"{batch.path}/{job}/cancel"),
                            headers,
                            "POST",
                        )
                        if fed == 0 or j.cancel:
                            j.cancel = True
                            self.checkpoint(j)
                    except Exception:
                        logger.warning("绘图 #%s 无法确认停止，保留进度", j.id)

    async def receipt(self, j):
        try:
            text = billing.summary(getattr(j, "meter", None), j.total)
            if text:
                await self.send(j, text)
        except Exception:
            logger.warning("绘图 #%s 费用回执发送失败，图片已发送", j.id)

    async def run(self, j):
        try:
            async with self.p.manual_images.lock:
                if hasattr(j, "job"):
                    url, headers, _ = request_config(j.image, "check")
                    async with batch_client(j.image) as client:
                        await asyncio.wait_for(
                            self.poll(
                                j, client, url.copy_with(path="/v1/images/batches"), headers, j.job
                            ),
                            3900,
                        )
                    await self.receipt(j)
                    return
                self.check(j)
                j.stage = "增强"
                if await asyncio.wait_for(self.pipeline(j), 3900):
                    await self.receipt(j)
                    return
                prompts = await self.prepare(j)
                if prompts:
                    await self.images(j, prompts)
                    await self.receipt(j)
        except Exception as exc:
            logger.warning("绘图 #%s %s失败 %s", j.id, j.stage, type(exc).__name__)
            reason = str(exc) if isinstance(exc, ImageError) else "请求异常，未自动重试。"
            if hasattr(j, "job") and not j.cancel and j.done < j.total:
                if not isinstance(exc, ImageError):
                    reason = f"{type(exc).__name__}。"
                reason += "已保留原任务，请用 /恢复绘图 继续取图，不要重新下单。"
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
        async with batch_client(j.image) as client:
            if len(prompts) > 1 and (
                j.protocol
                if hasattr(j, "protocol")
                else await supports(client, url, headers, j.data["settings"]["transport"])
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
                    generate(url, headers, dict(body, prompt=prompt), meter=j.meter), timeout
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
                j.stage = "批量取图"
                for attempt in range(3):
                    self.check(j)
                    try:
                        state = await api(client, path(j.done), headers)
                        break
                    except (httpx.TransportError, json.JSONDecodeError, UnicodeDecodeError) as exc:
                        if attempt == 2:
                            raise
                        logger.warning(
                            "绘图 #%s index=%s %s，仅重试原 GET %s/2",
                            j.id,
                            j.done,
                            type(exc).__name__,
                            attempt + 1,
                        )
                        await asyncio.sleep(2**attempt)
                if "data" not in state:
                    ready = state.get("done")
                    if (
                        state.get("state") == "paused"
                        and ready == j.done
                        and state.get("total") == j.total
                    ):
                        if not hasattr(j, "fed") and not state.get("resuming"):
                            raise ImageError(
                                "GPU 已释放，没有可取的下一张。可用 /取消绘图 结束剩余任务。"
                            )
                        j.stage = (
                            "等待 GPU 续跑" if state.get("resuming") else "GPU 已释放，等待提示词"
                        )
                        await asyncio.sleep(3)
                        continue
                    if state.get("state") in ("cancelled", "expired") and ready == j.done:
                        j.cancel = True
                        self.checkpoint(j)
                        raise ImageError("原作业已停止或等待超时，已取完可用图片。")
                    if (
                        state.get("state") != "running"
                        or state.get("total") != j.total
                        or type(ready) is not int
                        or not 0 <= ready <= j.done
                    ):
                        raise ImageError("任务状态与图片索引不匹配，未收到图片。")
                    j.stage = f"等待图片（后端完成 {ready}/{j.total}）"
                    await asyncio.sleep(3)
                    continue
                j.stage = "图片校验"
                png = await asyncio.to_thread(decode_png, state["data"])
                logger.info("绘图 #%s index=%s PNG 校验通过 bytes=%s", j.id, j.done, len(png))
                self.check(j)
                j.stage = "图片发送"
                await self.send(j, png)
                j.done += 1
                j.stage = "保存进度"
                if j.done == j.total and getattr(j, "meter", None):
                    billing.worker(j.meter, state.get("gpu_seconds"), j.total)
                self.checkpoint(j)
                logger.info("绘图 #%s QQ 发送调用完成 %s/%s", j.id, j.done, j.total)
                try:
                    await api(client, path(j.done - 1), headers, "POST")
                except Exception:
                    logger.warning("批量图片缓存清理失败，等待服务端过期")
        finally:
            if j.done < j.total and j.cancel and self.p.owner == j.owner:
                await api(client, path("cancel"), headers, "POST")
                self.checkpoint(j)
