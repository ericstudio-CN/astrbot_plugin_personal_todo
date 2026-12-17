"""AstrBot 4.29 native, per-turn image dispatch adapter."""

from __future__ import annotations

import copy
import json

from astrbot.api import logger

from .conversation import recent_dialogue
from .enhancement import field
from .manual_image import ImageError

TOOL = "companion_v2_image_generate"
STATE = "_personal_todo_prompt_runner"


def arguments(name, args):
    if not isinstance(args, dict):
        return None
    if name == TOOL:
        return args, None
    wrappers = {
        "astrbot_invoke_tool": ("name", "arguments"),
        "companion_tool_search": ("invoke_name", "invoke_arguments"),
    }
    if name not in wrappers:
        return None
    target, key = wrappers[name]
    if args.get(target) != TOOL:
        return None
    inner = args.get(key)
    if isinstance(inner, str):
        try:
            inner = json.loads(inner)
        except ValueError:
            return None
    return (inner, key) if isinstance(inner, dict) else None


def role_values(req):
    # CompanionV2 embeds structured, already prepared materials in the current turn.
    section = str(field(req, "system_prompt", "")).partition("【角色当前状态】\n")[2]
    for line in section.splitlines()[:5]:
        if not line.startswith("["):
            continue
        try:
            rows = json.loads(line)
        except (ValueError, RecursionError):
            continue
        for row in rows:
            content = field(row, "content")
            simulation = field(content, "simulation", content)
            if field(simulation, "state") in ("unknown", "disabled"):
                continue
            values = field(simulation, "values")
            if isinstance(values, dict):
                return values
    return {}


def visual_context(req, tool, args, cfg):
    state = field(field(tool, "_session"), "state", {}) or {}
    extra = {}
    if cfg["role"] and args.get("subject_mode") != "scene_only":
        role = (
            args.get("role_state")
            or state.get("role_state")
            or field(state.get("prepared"), "role_state")
            or role_values(req)
        )
        if isinstance(role, dict):
            extra["role"] = {
                k: str(role[k])[:160]
                for k in ("mood", "outfit", "appearance", "location", "hair")
                if role.get(k) and isinstance(role[k], str)
            }
        if args.get("subject_mode"):
            extra["subject"] = str(args["subject_mode"])[:64]
    if cfg["scene"]:
        extra["scene"] = str(args.get("scene") or state.get("_image_scene_context") or "")[:480]
        recent = field(req, "contexts", []) or []
        if isinstance(recent, list):
            turns = []
            for m in recent[-8:]:
                if field(m, "tool_calls"):
                    continue
                content = field(m, "content")
                if isinstance(content, list):
                    content = [
                        dict(type=field(p, "type"), text=field(p, "text")) for p in content[:12]
                    ]
                turns.append(dict(role=field(m, "role"), content=content))
            extra["recent"] = recent_dialogue(turns)[-3:]
    return extra


async def prepare_batch(plugin, event, req, response, seen):
    """Before Companion snapshots the call, change the positive description only."""
    blocked = {}
    for i, (name, args, cid) in enumerate(
        zip(response.tools_call_name, response.tools_call_args, response.tools_call_ids)
    ):
        match = arguments(name, args)
        if not match or not cid:
            continue
        inner, key = match
        prompt = inner.get("prompt")
        if not isinstance(prompt, str) or not prompt.strip():
            continue
        if cid in seen:
            blocked[i] = "本轮该绘图请求已处理，请勿重试。"
            continue
        if plugin._closing or not plugin._owned_chat(event):
            continue
        try:
            data = plugin.enhancer.read()
        except Exception as exc:
            logger.warning("无法读取自主增强设置 type=%s", type(exc).__name__)
            continue
        cfg = data["settings"]
        if not cfg["auto"] or not cfg["enabled"]:
            continue
        seen.add(cid)
        try:
            tools = getattr(req, "func_tool", None)
            tool = tools.get_tool(TOOL) if hasattr(tools, "get_tool") else None
            if not tool and not key:
                continue
            state = field(field(tool, "_session"), "state", {}) or {}
            if field(state, "enrichment_enabled") or field(
                field(state, "image_settings"), "enrichment_enabled"
            ):
                continue
            result = await plugin.enhancer.enhance(
                data,
                prompt,
                source="自主绘图",
                origin=event.unified_msg_origin,
                mode=cfg["auto_mode"],
                identifier=cfg["auto_id"],
                context=visual_context(req, tool, inner, cfg),
            )
            if not result["success"] and not result["fallback"]:
                raise ImageError(result["error"])
            if plugin._closing or not plugin._owned_chat(event):
                raise ImageError("会话授权已改变。")
            final = result["enhanced"] or prompt
            changed = {**inner, "prompt": final}
            if key:
                value = (
                    json.dumps(changed, ensure_ascii=False)
                    if isinstance(args[key], str)
                    else changed
                )
                changed = {**args, key: value}
            response.tools_call_args[i] = changed
            plugin.enhancer.record(result, "交给自主绘图工具", final)
        except ImageError as exc:
            blocked[i] = str(exc)
        except Exception as exc:
            logger.warning("自主增强适配失败 type=%s", type(exc).__name__)
            if cfg["failure"] == "stop":
                blocked[i] = "自主增强不可用。"
    return blocked


def install(plugin, event, run_context):
    if (
        not plugin._owned_chat(event)
        or not plugin.store
        or plugin._closing
        or event.get_extra(STATE)
    ):
        return
    if plugin.enhancer.auto_enabled is None:
        plugin.enhancer.read()
    if not plugin.enhancer.auto_enabled:
        return
    state = event.get_extra("_companion_v2_core_tool_dispatch") or {}
    runner = state.get("runner")
    if runner is None:
        try:
            from astrbot.core.pipeline.process_stage.follow_up import _ACTIVE_AGENT_RUNNERS

            runner = _ACTIVE_AGENT_RUNNERS.get(event.unified_msg_origin)
        except ImportError:
            return
    if (
        getattr(runner, "run_context", None) is not run_context
        or field(run_context.context, "event") is not event
    ):
        return
    original = getattr(runner, "_handle_function_tools", None)
    if not callable(original):
        return
    seen = set()

    async def dispatch(req, llm_response):
        blocked = await prepare_batch(plugin, event, req, llm_response, seen)
        if not blocked:
            async for part in original(req, llm_response):
                yield part
            return
        from astrbot.core.agent.runners.tool_loop_agent_runner import (
            ToolCallMessageSegment,
            _HandleFunctionToolsResult,
        )

        remaining = copy.copy(llm_response)
        for attr in ("tools_call_name", "tools_call_args", "tools_call_ids"):
            setattr(
                remaining,
                attr,
                [v for i, v in enumerate(getattr(llm_response, attr)) if i not in blocked],
            )
        errors = [
            ToolCallMessageSegment(
                role="tool",
                tool_call_id=llm_response.tools_call_ids[i],
                content=f"绘图已终止：{why} 请告知用户，不要重试。",
            )
            for i, why in blocked.items()
        ]
        if remaining.tools_call_ids:
            async for part in original(req, remaining):
                if part.kind == "tool_call_result_blocks":
                    part.tool_call_result_blocks.extend(errors)
                    errors = []
                yield part
        if errors:
            yield _HandleFunctionToolsResult.from_tool_call_result_blocks(errors)

    runner._handle_function_tools = dispatch
    event.set_extra(STATE, (runner, original, dispatch))


def restore(event):
    state = event.get_extra(STATE)
    if state:
        runner, original, dispatch = state
        if runner._handle_function_tools is dispatch:
            runner._handle_function_tools = original
        event.set_extra(STATE, None)
