import asyncio
import json
import sys
import unittest
from types import SimpleNamespace as NS
from unittest.mock import AsyncMock, patch

import test_manual_image as fx
from test_plugin import adapter

auto = adapter.auto_prompt
settings = adapter.prompt_settings


def provider(pid="p", text="优化后的画面"):
    return NS(
        meta=lambda: NS(id=pid, model="model-" + pid),
        provider_config={},
        text_chat=AsyncMock(return_value=NS(completion_text=text, usage={"total_tokens": 42})),
    )


class EnhancementTests(unittest.IsolatedAsyncioTestCase):
    asyncTearDown = fx.ManualImageTests.asyncTearDown

    def setUp(self):
        fx.ManualImageTests.setUp(self)
        self.model = provider()
        self.registry = [self.model]
        self.context.get_all_providers = lambda: self.registry
        self.s = self.plugin.enhancer
        self.num = 0

    async def configure(self, **kwargs):
        data = self.s.read()
        data["settings"].update({"enabled": True, "provider": "p", **kwargs})
        return (await self.s.manage("save", {"data": data}))["data"]

    async def send(self, text, **kwargs):
        self.num += 1
        kwargs.setdefault("message_id", str(self.num))
        e = fx.ImageEvent(text, **kwargs)
        e.send = AsyncMock()
        await self.plugin.manual_image(e)
        self.assertTrue(e.stopped)
        return e.send.await_args.args[0] if e.send.await_count else e.result

    async def test_commands(self):
        self.assertIn("未开启", await self.send("/增强画图 x"))
        await self.configure()
        self.assertIn("主人", await self.send("/增强画图 x", sender="456"))
        self.assertIn("/补充提示词", await self.send(" /画图 \n帮助 "))
        self.assertIn("通用 · 默认", await self.send("/提示词模板"))
        self.assertIn("不存在", await self.send("/增强画图 @无名 x"))
        self.assertIn("请输入", await self.send("/补充提示词 @通用"))
        self.assertIn("4000", await self.send("/增强画图 " + "a" * 4001))
        self.assertFalse(self.calls)
        self.assertEqual([fx.PNG], await self.send("/画图 原样"))
        self.model.text_chat.assert_not_called()
        self.assertEqual([fx.PNG], await self.send("/增强画图   A @B\n中文！", message_id="abc"))
        self.assertEqual(self.model.text_chat.await_args.kwargs["prompt"], "A @B\n中文！")
        self.assertIn("已经处理", await self.send("/增强画图 x", message_id="abc"))
        self.assertEqual(self.model.text_chat.await_count, 1)
        self.assertEqual(
            [json.loads(c.content)["prompt"] for c in self.calls], ["原样", "优化后的画面"]
        )
        self.assertEqual("优化后的画面", await self.send("/补充提示词 @自由 x"))
        self.assertNotIn("摄影", self.model.text_chat.await_args.kwargs["system_prompt"])
        self.assertEqual(len(self.calls), 2)
        self.assertNotIn("original", self.s.history[0])

    async def test_library_reload(self):
        data = await self.configure()
        tid = "a" * 32
        data["templates"].append(
            dict(settings.builtin(), id=tid, name="日常A1", system="精简为一句")
        )
        data["settings"].update(default_id=tid, auto_mode="template", auto_id=tid)
        await self.s.manage("save", {"data": data})
        with self.assertRaises(adapter.ImageError):
            await self.s.manage("save", {"data": data})
        self.plugin.store.close()
        self.plugin.store = adapter.TaskStore(self.path)
        draft = self.s.read()
        draft["templates"][1]["name"] = "改名"
        await self.s.manage("save", {"data": draft})
        self.assertEqual(self.s.read()["settings"]["auto_id"], tid)
        self.assertEqual([fx.PNG], await self.send("/增强画图 @改名 雨后"))
        self.assertTrue(
            self.model.text_chat.await_args.kwargs["system_prompt"].startswith("精简为一句")
        )
        draft = self.s.read()
        draft["templates"][1]["enabled"] = False
        with self.assertRaises(adapter.ImageError):
            await self.s.manage("save", {"data": draft})
        draft["settings"].update(default_id="general", auto_mode="free")
        await self.s.manage("save", {"data": draft})
        self.assertIn("禁用", await self.send("/补充提示词 @改名 x"))
        draft = self.s.read()
        draft["templates"].pop()
        await self.s.manage("save", {"data": draft})
        self.assertNotIn("改名", await self.send("/提示词模板"))

    async def test_refresh_test_and_backup(self):
        data = await self.configure(backup="backup")
        self.registry.append(provider("backup", "备用"))
        self.assertEqual(len((await self.s.manage("state", {}))["providers"]), 2)
        self.model.text_chat.side_effect = asyncio.TimeoutError
        result = (await self.s.manage("connect", dict(data=data)))["result"]
        self.assertIn("超时", result["error"])
        self.assertFalse(result["fallback"])
        result = (await self.s.manage("test", dict(data=data, prompt="原文")))["result"]
        self.assertEqual(("备用", 42), (result["enhanced"], result["tokens"]))
        self.registry[:] = [provider("p", "新实例")]
        self.assertEqual("新实例", await self.send("/补充提示词 原文"))
        self.assertFalse(self.calls)

    async def test_bad_outputs_and_quota(self):
        await self.configure(failure="stop")
        for text in ("", "抱歉，失败", "内容\n说明：xxx", "<think>xxx", "<lora:x:1>新增", "{}"):
            self.model.text_chat.return_value = NS(completion_text=text)
            self.assertTrue(await self.send("/增强画图 测试"))
        self.assertFalse(self.calls)
        self.model.text_chat.side_effect = RuntimeError("sk-fake")
        await self.configure(failure="original")
        self.assertIn("RuntimeError", await self.send("/补充提示词 测试"))
        self.assertFalse(self.calls)
        chain = await self.send("/增强画图 保留")
        self.assertEqual(chain[-1], fx.PNG)
        self.assertTrue(self.s.history[0]["fallback"])
        self.assertNotIn("sk-fake", str(self.s.history))
        self.assertEqual(json.loads(self.calls[0].content)["prompt"], "保留")
        self.assertEqual([fx.PNG], await self.send("/画图 恢复"))

    async def test_sdk(self):
        create = AsyncMock(
            return_value=NS(
                choices=[NS(message=NS(content="内容"), finish_reason="length")],
                usage=NS(total_tokens=5),
            )
        )
        client = NS(chat=NS(completions=NS(create=create)))
        client.with_options = lambda **kw: client
        self.model.client = client
        await self.configure(temperature=0.4, tokens=666)
        self.assertIn("截断", await self.send("/补充提示词 x"))
        opts = create.await_args.kwargs
        self.assertEqual([m["role"] for m in opts["messages"]], ["system", "user"])
        self.assertEqual((opts["temperature"], opts["max_tokens"]), (0.4, 666))
        self.assertNotIn("tools", opts)

    async def test_concurrency_shutdown(self):
        data = await self.configure()
        gate = asyncio.Event()

        async def wait(**kwargs):
            self.assertFalse(self.plugin.store._conn.in_transaction)
            await gate.wait()

        self.model.text_chat.side_effect = wait

        async def run():
            return await self.s.enhance(data, "x", origin="o", source="仅增强")

        jobs = [asyncio.create_task(run()) for _ in range(2)]
        await asyncio.sleep(0)
        await asyncio.sleep(0)
        self.assertEqual(self.model.text_chat.await_count, 2)
        with self.assertRaisesRegex(adapter.ImageError, "繁忙"):
            await run()
        await self.s.close()
        await asyncio.gather(*jobs, return_exceptions=True)
        self.assertFalse(self.s.active)
        self.assertFalse(self.calls)

    async def test_auto(self):
        event = fx.ImageEvent("自然聊天")
        ctx = NS(context=NS(event=event))
        calls = []

        async def original(req, response):
            calls.extend(response.tools_call_args)
            yield "done"

        runner = NS(run_context=ctx, _handle_function_tools=original)
        event.set_extra("_companion_v2_core_tool_dispatch", {"runner": runner})
        await self.configure()
        auto.install(self.plugin, event, ctx)
        self.assertIs(runner._handle_function_tools, original)
        await self.configure(auto=True, auto_mode="free", scene=True)
        self.model.text_chat.return_value.completion_text = "优化后的自拍画面"
        auto.install(self.plugin, event, ctx)
        req = NS(
            func_tool=NS(get_tool=lambda n: NS()),
            contexts=[dict(role="user", content="窗边"), dict(role="tool", content="机密")],
        )
        args = {"prompt": "自拍", "lora": "不动", "role_state": {"mood": "不传"}}
        response = NS(tools_call_name=[auto.TOOL], tools_call_args=[args], tools_call_ids=["cid"])
        self.assertEqual(["done"], [x async for x in runner._handle_function_tools(req, response)])
        self.assertEqual(calls, [dict(args, prompt="优化后的自拍画面")])
        user = self.model.text_chat.await_args.kwargs["prompt"]
        self.assertIn("窗边", user)
        self.assertNotIn("机密", user)
        self.assertNotIn("不传", user)
        self.assertEqual(self.model.text_chat.await_count, 1)
        auto.restore(event)
        self.assertIs(runner._handle_function_tools, original)

    async def test_tool_failure_mixed_batch(self):
        await self.configure(auto=True, failure="stop")
        self.model.text_chat.side_effect = asyncio.TimeoutError
        event = fx.ImageEvent("自然聊天")
        ctx = NS(context=NS(event=event))
        calls = []

        async def original(req, response):
            calls.extend(response.tools_call_name)
            yield NS(kind="tool_call_result_blocks", tool_call_result_blocks=["ok"])

        runner = NS(run_context=ctx, _handle_function_tools=original)
        event.set_extra("_companion_v2_core_tool_dispatch", {"runner": runner})
        auto.install(self.plugin, event, ctx)
        response = NS(
            tools_call_name=["other", "astrbot_invoke_tool"],
            tools_call_args=[{}, dict(name=auto.TOOL, arguments=json.dumps({"prompt": "花"}))],
            tools_call_ids=["a", "b"],
        )
        sdk = NS(ToolCallMessageSegment=NS, _HandleFunctionToolsResult=NS())
        with patch.dict(sys.modules, {"astrbot.core.agent.runners.tool_loop_agent_runner": sdk}):
            parts = [x async for x in runner._handle_function_tools(NS(), response)]
        self.assertEqual(calls, ["other"])
        self.assertIn("超时", parts[0].tool_call_result_blocks[1].content)
        self.assertEqual(parts[0].tool_call_result_blocks[1].tool_call_id, "b")
        auto.restore(event)

    async def test_role_material_and_markers(self):
        await self.configure(failure="stop")
        req = NS(
            system_prompt="【角色当前状态】\n仅当前\n"
            + json.dumps(
                [dict(content=dict(simulation=dict(values=dict(mood="开心", private="secret"))))]
            )
        )
        self.assertEqual(
            auto.visual_context(req, None, {}, dict(role=True, scene=False)),
            {"role": {"mood": "开心"}},
        )
        self.assertEqual(
            auto.visual_context(
                req, None, dict(subject_mode="scene_only"), dict(role=True, scene=False)
            ),
            {},
        )
        self.assertIn("技术标记", await self.send("/增强画图 <lora:abc:1> 树"))
        self.assertFalse(self.calls)
        self.model.text_chat.return_value.completion_text = "<lora:abc:1> 树木"
        self.assertEqual([fx.PNG], await self.send("/增强画图 @自由 <lora:abc:1> 树"))
        self.assertEqual(json.loads(self.calls[0].content)["prompt"], "<lora:abc:1> 树木")

    async def test_web_api_and_storage_failure(self):
        data = await self.configure()
        req = NS(json=AsyncMock(return_value=dict(action="save", data=data)))
        module = NS(request=req, json_response=lambda r: r)
        with patch.dict(sys.modules, {"astrbot.api.web": module}):
            with patch.object(self.plugin.store, "set_meta", side_effect=OSError("private")):
                result = await self.s.web()
            self.assertFalse(result["ok"])
            self.assertNotIn("private", result["error"])
            self.assertTrue((await self.s.web())["data"]["ok"])

    async def test_dashboard_unwraps_one_data_layer(self):
        async def post(action, **kwargs):
            req = NS(json=AsyncMock(return_value=dict(action=action, **kwargs)))
            module = NS(request=req, json_response=lambda r: r)
            with patch.dict(sys.modules, {"astrbot.api.web": module}):
                body = await self.s.web()
            # AstrBot 4.29.4 PluginViewPage.vue forwards response.data?.data ?? response.data
            reply = body.get("data", body)
            self.assertTrue(reply["ok"])
            return reply

        state = await post("state")
        self.assertEqual(state["providers"][0]["id"], "p")
        self.assertEqual(state["builtin"]["id"], "general")
        self.assertEqual(state["history"], [])
        draft = state["data"]
        draft["settings"].update(enabled=True, provider="p")
        saved = (await post("save", data=draft))["data"]
        self.assertEqual((await post("state"))["data"], saved)
        for action in ("connect", "test"):
            reply = await post(action, data=saved, prompt="测试")
            self.assertTrue(reply["result"]["success"])
        self.assertFalse(self.calls)

    async def test_no_charge_on_duplicate_and_send_failure(self):
        await self.configure(details=True)
        self.settings["daily_limit"] = 1
        ev = fx.ImageEvent("/增强画图 sk-fakeSecret")
        ev.send = AsyncMock(side_effect=RuntimeError("sk-key"))
        await self.plugin.manual_image(ev)
        self.assertIn("图片发送失败", self.s.history[0]["stage"])
        self.assertNotIn("sk-", str(self.s.history))
        self.assertEqual([fx.PNG], await self.send("/增强画图 第二张", message_id="next"))
        self.assertEqual(self.model.text_chat.await_count, 2)
        self.assertEqual(len(self.calls), 2)
        await self.configure(details=False)
        self.assertFalse(self.s.history)
        await self.send("/补充提示词 文本", message_id="txt")
        self.assertIn("已经处理", await self.send("/补充提示词 文本", message_id="txt"))
        self.assertEqual(self.model.text_chat.await_count, 3)
