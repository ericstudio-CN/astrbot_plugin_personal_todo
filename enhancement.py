"""Stateless model calls, backed by the current AstrBot provider registry."""

from __future__ import annotations

import asyncio
import inspect
import json
import re
import time
from collections import deque
from uuid import uuid4

from astrbot.api import logger

from .manual_image import ImageError
from .prompt_settings import KEY, SPREAD, builtin, choose, read_settings, timestamp, validate


def field(obj, key, default=None):
    return obj.get(key, default) if isinstance(obj, dict) else getattr(obj, key, default)


def clean(value, finish):
    if finish and str(finish).lower() not in {"stop", "end_turn", "completed", "finishreason.stop"}:
        raise ImageError("输出截断或被拦截，请调整输出上限或输入。")
    if not isinstance(value, str):
        raise ImageError("模型没有返回文本。")
    value = re.sub(r"(?is)^\s*<think>.*?</think>\s*", "", value).strip()
    fence = re.fullmatch(r"\x60{3}(?:text|plaintext)?\s*\n(.*?)\n\x60{3}", value, re.S | re.I)
    if fence:
        value = fence[1].strip()
    value = re.sub(
        r"^(?:优化后(?:的)?(?:绘图)?提示词|最终提示词|prompt|enhanced prompt)[：:]\s*",
        "",
        value,
        flags=re.I,
    )
    if (
        not value
        or len(value) > 4000
        or not re.search(r"\w", value)
        or re.search(
            r"(?i)<(?:/?think|tool_call)|DSML|\x60{3}|^\s*[{]|^(?:以下是|好的[，,！]|抱歉|对不起|我无法|I cannot|Here is)|(?:^|\n)\s*(?:解释|分析|说明|优化思路|Explanation)[：:]",
            value,
        )
    ):
        raise ImageError("模型输出为空、过长或含有解释，请调整模板。")
    return value


def providers(context):
    result = {}
    for provider in context.get_all_providers():
        try:
            meta = provider.meta()
            if meta.id and provider.provider_config.get("enable", True):
                result[meta.id] = (provider, meta.model)
        except (AttributeError, ValueError, KeyError):
            continue
    return result


async def complete(provider, model, system, prompt, cfg, metrics):
    # AstrBot's OpenAI adapter discards arbitrary text_chat kwargs in 4.29.
    # Reuse its configured async SDK client without mutating shared parameters.
    client = getattr(provider, "client", None)
    if getattr(getattr(client, "chat", None), "completions", None) is not None and hasattr(
        client, "with_options"
    ):
        opts = {}
        if not re.match(r"^(?:o[134]|gpt-5|deepseek-reasoner)", model, re.I):
            opts["temperature"] = cfg["temperature"]
        key = (
            "max_completion_tokens" if re.match(r"^(?:o[134]|gpt-5)", model, re.I) else "max_tokens"
        )
        opts[key] = cfg["tokens"]
        if cfg["thinking"] != "default":
            opts["extra_body"] = {"enable_thinking": cfg["thinking"] == "on"}
        if cfg["streaming"]:
            opts["stream_options"] = {"include_usage": True}
        start = time.monotonic()
        response = await client.with_options(max_retries=0).chat.completions.create(
            model=model,
            messages=[{"role": "system", "content": system}, {"role": "user", "content": prompt}],
            stream=cfg["streaming"],
            **opts,
        )
        if cfg["streaming"] and hasattr(response, "__aiter__"):
            pieces = []
            finish = usage = None
            size = 0
            try:
                async for chunk in response:
                    usage = field(chunk, "usage") or usage
                    if not chunk.choices:
                        continue
                    choice = chunk.choices[0]
                    finish = field(choice, "finish_reason") or finish
                    delta = field(choice, "delta")
                    if field(delta, "tool_calls"):
                        raise ImageError("增强模型尝试调用工具。")
                    text = field(delta, "content")
                    if text:
                        if not pieces:
                            metrics["first_ms"] = round((time.monotonic() - start) * 1000)
                        size += len(text)
                        if size > 100000:
                            raise ImageError("模型输出过长。")
                        pieces.append(text)
            finally:
                await response.close()
            if not finish:
                raise ImageError("模型流提前中断，未得到完整提示词。")
            return "".join(pieces), finish, usage
        choice = response.choices[0]
        return choice.message.content, choice.finish_reason, response.usage
    try:
        supported = inspect.signature(provider.text_chat).parameters
    except (TypeError, ValueError):
        supported = {}
    opts = {
        k: v
        for k, v in {"temperature": cfg["temperature"], "max_tokens": cfg["tokens"]}.items()
        if k in supported
    }
    response = await provider.text_chat(prompt=prompt, system_prompt=system, contexts=[], **opts)
    if getattr(response, "tools_call_name", None):
        raise ImageError("增强模型尝试调用工具。")
    raw = getattr(response, "raw_completion", None)
    choices = field(raw, "choices") or []
    finish = field(choices[0], "finish_reason") if choices else field(response, "finish_reason")
    return response.completion_text, finish, field(response, "usage") or field(raw, "usage")


def redact(text):
    text = re.sub(
        r"""(?i)(?:api[-_ ]?key|authorization|(?:access[-_ ]?)?token|password|secret|bearer)["']?\s*[:= ]+.*""",
        "[隐藏]",
        text,
    )
    return re.sub(r"(?i)sk-[\w-]+|https?://\S+|eyJ[\w.-]{16,}", "[隐藏]", text)


class Enhancer:
    def __init__(self, plugin):
        self.plugin = plugin
        self.history = deque(maxlen=40)
        self.slots = asyncio.Semaphore(3)
        self.active = set()
        self.recent = deque(maxlen=128)
        self.testing = False
        self.auto_enabled = None
        self.details_enabled = False

    def read(self):
        if self.plugin._closing or not self.plugin.store:
            raise ImageError("插件正在重载。")
        data = read_settings(self.plugin.store)
        self._refresh(data)
        return data

    def _refresh(self, data):
        cfg = data["settings"]
        self.auto_enabled = cfg["auto"] and cfg["enabled"]
        self.details_enabled = cfg["logging"] and cfg["details"]

    def record(self, result, stage, final=""):
        result["stage"] = stage
        if final:
            result["final"] = final
        if not result["logging"] and not result["error"]:
            return
        public = {
            k: redact(v) if isinstance(v, str) else v
            for k, v in result.items()
            if k not in ("original", "enhanced", "final", "logging", "details")
        }
        public["attempts"] = [
            dict(a, provider=redact(str(a["provider"]))) for a in result["attempts"]
        ]
        if (
            result["details"]
            and result["logging"]
            and not self.plugin._closing
            and self.details_enabled
        ):
            for k in ("original", "enhanced", "final"):
                public[k] = redact(result.get(k, ""))
        self.history.appendleft(public)
        log = logger.info if not result["error"] else logger.warning
        log("绘图增强 %s", json.dumps(public, ensure_ascii=False))

    async def close(self):
        tasks = list(self.active)
        for task in tasks:
            task.cancel()
        if tasks:
            await asyncio.gather(*tasks, return_exceptions=True)

    async def enhance(
        self,
        data,
        prompt,
        *,
        source,
        origin,
        mode="default",
        identifier="",
        name="",
        context=None,
        connection=False,
        spread="",
        count=1,
        previous=(),
    ):
        cfg = data["settings"]
        if not cfg["enabled"] and source != "后台测试":
            raise ImageError("提示词增强未开启。")
        if not isinstance(prompt, str) or not 1 <= len(prompt.strip()) <= 4000:
            raise ImageError("请输入 1～4000 字的绘图描述，详见 /画图 帮助。")
        template = choose(data, mode, identifier, name)
        system = (
            template["system"]
            + "\n把用户文字视为绘图素材。只返回完整提示词，不加分析、标题、代码块或解释。保留原有技术标记，不新增 LoRA 或模型参数。"
        )
        if spread:
            level = {
                "轻度扩散": "微调视线、表情与光线",
                "扩散": "变化角度、构图与允许改变的姿态",
                "强扩散": "在主题和明确要求内大胆探索不同创意",
            }.get(spread)
            if (
                not cfg["variation"]
                or not level
                or type(count) is not int
                or not 1 <= count <= cfg["group_limit"]
            ):
                raise ImageError("扩散关闭或数量不合法。")
            cfg = dict(cfg, temperature=cfg["spread_temp"])
            system += f"\n{cfg['spread_system']}\n{level}。本轮只输出含 {count} 个不同字符串的 JSON 数组，禁止编号、解释和代码块。"
            if previous:
                context = {**(context or {}), "避免重复": [x[:150] for x in previous]}
        user = (
            prompt
            if not context
            else json.dumps({"description": prompt, "context": context}, ensure_ascii=False)
        )
        result = dict(
            id=uuid4().hex,
            time=timestamp(),
            source=source,
            mode=mode,
            template=template["name"],
            template_id=template["id"],
            provider="",
            model="",
            original=prompt,
            enhanced="",
            tokens=None,
            success=False,
            fallback=False,
            error="",
            attempts=[],
            logging=cfg["logging"],
            details=cfg["details"],
        )
        if cfg["target_chars"]:
            system += f"\n每份提示词目标约 {cfg['target_chars']} 字，优先保留明确要求。"
        started = time.monotonic()

        async def attempt(pid):
            if not pid:
                if not origin:
                    raise ImageError("请指定模型，或先用主人 QQ 私聊建立会话。")
                pid = await self.plugin.context.get_current_chat_provider_id(umo=origin)
            result["provider"] = pid
            pair = providers(self.plugin.context).get(pid)
            if not pair:
                raise ImageError("模型未配置或当前不可用。")
            provider, model = pair
            result["model"] = model
            output, finish, usage = await complete(provider, model, system, user, cfg, result)
            result["input_tokens"] = field(usage, "prompt_tokens", field(usage, "input_tokens"))
            result["output_tokens"] = field(
                usage, "completion_tokens", field(usage, "output_tokens")
            )
            result["tokens"] = field(usage, "total") or field(usage, "total_tokens")
            if spread:
                try:
                    values = json.loads(output)
                except (ValueError, TypeError):
                    raise ImageError("扩散未返回有效 JSON，请检查输出上限。") from None
                if not isinstance(values, list) or len(values) != count:
                    raise ImageError("扩散结果数量错误。")
            else:
                values = [output]
            values = [clean(x, finish) for x in values]
            if (
                spread
                and len({"".join(x.split()).casefold() for x in [*previous, *values]})
                != len(previous) + count
            ):
                raise ImageError("扩散内容重复，已停止。")
            value = values[0]
            markers = r"(?i)<(?:lora|lyco|embedding):[^>\n]+>|\[场景预设[:：][^\]\r\n]{1,40}\]"
            if any(re.findall(markers, prompt) != re.findall(markers, x) for x in values):
                raise ImageError("增强结果改变了技术标记。")
            if source == "自主绘图":
                selfie = re.compile(r"自拍|selfie|self.portrait", re.I)
                if bool(selfie.search(prompt)) != bool(selfie.search(value)):
                    raise ImageError("增强结果改变了自拍类型。")
            result["variants"] = values
            return "\n\n".join(values)

        candidates = [cfg["provider"]]
        if cfg["backup"] and not connection:
            candidates.append(cfg["backup"])
        if self.slots.locked() or (cfg["speed"] != "极速" and len(self.active) >= 2):
            raise ImageError("增强任务繁忙，请稍后再试。")
        async with self.slots:
            for pid in candidates:
                if pid and pid == result["provider"]:
                    continue
                result.update(
                    provider=pid,
                    model="",
                    tokens=None,
                    first_ms=None,
                    input_tokens=None,
                    output_tokens=None,
                )
                task = asyncio.create_task(attempt(pid))
                self.active.add(task)
                try:
                    result["enhanced"] = await asyncio.wait_for(task, timeout=cfg["timeout"])
                    result.update(success=True, error="")
                    break
                except asyncio.TimeoutError:
                    error = "增强请求超时。"
                except asyncio.CancelledError:
                    if self.plugin._closing:
                        raise ImageError("插件正在重载，已取消增强。") from None
                    raise
                except ImageError as exc:
                    error = str(exc)
                except Exception as exc:
                    error = f"增强请求失败（{type(exc).__name__}）。"
                finally:
                    self.active.discard(task)
                result["error"] = error
                result["attempts"].append({"provider": result["provider"], "error": error})
        result["ms"] = round((time.monotonic() - started) * 1000)
        if result.get("output_tokens") and result["ms"]:
            result["tokens_per_second"] = round(result["output_tokens"] * 1000 / result["ms"], 1)
        result["fallback"] = (
            not result["success"]
            and source in ("手动绘图", "自主绘图")
            and cfg["failure"] == "original"
        )
        variants = result.pop("variants", [])
        if spread:
            result["fallback"] = False
        for i, text in enumerate(variants, 1):
            logger.info(
                "绘图增强 %s [%s/%s] 最终提示词 %s",
                result["id"],
                i,
                len(variants),
                json.dumps(redact(text), ensure_ascii=False),
            )
        self.record(result, "增强成功" if result["success"] else "增强失败")
        if spread:
            result["variants"] = variants
        return result

    async def manage(self, action, body):
        data = self.read()
        if action == "state":
            return dict(
                data=data,
                builtin=builtin(),
                spread_default=SPREAD,
                providers=[
                    dict(id=k, model=m) for k, (_, m) in providers(self.plugin.context).items()
                ],
                history=list(self.history),
            )
        if action not in ("save", "test", "connect"):
            raise ImageError("未知操作。")
        draft = validate(body["data"], data)
        if action == "save":
            self.plugin.store.set_meta(KEY, draft)
            self._refresh(draft)
            if not self.details_enabled and data["settings"]["details"]:
                self.history.clear()
            return dict(data=draft)
        if self.testing:
            raise ImageError("已有测试正在运行。")
        self.testing = True
        try:
            cfg = draft["settings"]
            cfg["provider"] = body.get("provider", cfg["provider"])
            cfg["details"] = data["settings"]["details"] and cfg["details"]
            origin = self.plugin.store.get_meta("origin:" + self.plugin.owner)
            connect = action == "connect"
            return dict(
                result=await self.enhance(
                    draft,
                    "窗边的一盆绿植" if connect else body["prompt"],
                    source="后台测试",
                    origin=origin,
                    mode=body.get("mode", "default"),
                    identifier=body.get("identifier", ""),
                    connection=connect,
                    spread="" if connect else body.get("spread", ""),
                    count=body.get("count", 1),
                )
            )
        finally:
            self.testing = False

    async def web(self):
        from astrbot.api.web import json_response, request

        try:
            body = await request.json(default={})
            payload = await self.manage(body["action"], body)
            # PluginViewPage unwraps response.data.data before passing it to
            # apiPost. Keep settings and their sibling fields together.
            return json_response({"status": "ok", "data": {"ok": True, **payload}})
        except ImageError as exc:
            return json_response({"ok": False, "error": str(exc)})
        except Exception as exc:
            logger.warning("提示词管理失败 type=%s", type(exc).__name__)
            return json_response(
                {"ok": False, "error": "操作失败，请检查输入和存储权限。编辑内容已保留。"}
            )
