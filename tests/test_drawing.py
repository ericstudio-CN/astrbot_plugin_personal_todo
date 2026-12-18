import asyncio
import json
import unittest
from unittest.mock import AsyncMock, patch

import test_enhancement as base
import test_manual_image as fx
from test_plugin import adapter

drawing = adapter.drawing


class DrawingTests(unittest.IsolatedAsyncioTestCase):
    async def test_standard_spread_alias(self):
        data = await self.configure(default_spread="强扩散")
        groups = drawing.parse(
            "/增强画图 3 标准扩散 返回提示词 雨后校园 增强画图 2 星空 扩散",
            self.settings,
            data,
        )
        self.assertEqual(
            [(g.prompt, g.spread) for g in groups], [("雨后校园", "扩散"), ("星空", "扩散")]
        )
        self.assertTrue(groups[0].echo)
        for raw in ["/画图 标准扩散 雨景", "/增强画图 “标准扩散” 雨景", "/增强画图 标准扩散效果"]:
            self.assertEqual(
                drawing.parse(raw, self.settings, data)[0].prompt, raw.split(" ", 1)[1]
            )
        self.model.text_chat.return_value = base.NS(completion_text='["细雨","小雨","阵雨"]')
        result = await self.finish(await self.submit("/补充提示词 3 标准扩散 雨景"))
        self.assertEqual(len(result), 3)
        self.assertEqual(self.model.text_chat.await_args.kwargs["prompt"], "雨景")
        self.assertFalse(self.calls)

    async def pipeline_case(self, mode):
        await self.configure(speed=mode, transport="batch")
        started = asyncio.Event()
        first = asyncio.Event()
        log = []

        async def model(**kwargs):
            if mode == "极速":
                await asyncio.wait_for(started.wait(), 1)
            p = kwargs["prompt"]
            if p == "second":
                await asyncio.wait_for(first.wait(), 1)
            log.append(p)
            return base.NS(completion_text=p + " improved")

        self.model.text_chat.side_effect = model

        async def api(client, url, headers, method="GET", body=None):
            path = url.path
            if path == "/health":
                return dict(batch_protocol="qwen-fifo-1", pipeline_protocol="qwen-feed-1")
            if path.endswith("/pipelines"):
                log.append("begin")
                started.set()
                return body
            if "/pipelines/" in path:
                index = int(path.split("/")[-1])
                log.append(body["prompts"][0])
                return dict(index=index, accepted=1)
            if method == "POST":
                if path.endswith("/0"):
                    first.set()
                return {"ok": True}
            if path.endswith("/1") and "second improved" not in log:
                await asyncio.sleep(0.01)
            return {"data": [{"b64_json": fx.ENCODED}], "gpu_seconds": 12}

        with patch.object(drawing, "api", side_effect=api):
            result = await self.finish(await self.submit("/增强画图 first 增强画图 second"))
        self.assertEqual(result, [[fx.PNG]] * 2)
        self.assertEqual(log.count("begin"), 1)
        self.assertLess(log.index("first improved"), log.index("second"))
        self.assertIsNone(self.plugin.draw_queue.checkpoint())
        return log

    async def test_pipeline_fast(self):
        self.assertEqual((await self.pipeline_case("极速"))[0], "begin")

    async def test_pipeline_balanced(self):
        self.assertEqual((await self.pipeline_case("均衡"))[:2], ["first", "begin"])

    async def test_paused_does_not_resubmit(self):
        await self.configure(transport="batch", speed="极速")
        starts = []

        async def api(client, url, headers, method="GET", body=None):
            if url.path == "/health":
                return dict(batch_protocol="qwen-fifo-1", pipeline_protocol="qwen-feed-1")
            if url.path.endswith("/pipelines"):
                starts.append(body)
                return body
            if "/pipelines/" in url.path:
                return dict(index=0, accepted=1)
            if method == "POST":
                return {"ok": True}
            return replies.pop(0)

        replies = [dict(done=0, total=1, state="paused", resuming=True), self.response]
        self.response["data"][0]["b64_json"] = fx.ENCODED
        with (
            patch.object(drawing, "api", side_effect=api),
            patch.object(asyncio, "sleep", AsyncMock()),
        ):
            result = await self.finish(await self.submit("/增强画图 test"))
        self.assertEqual(result, [[fx.PNG]])
        self.assertEqual(len(starts), 1)
        self.assertEqual(len(self.plugin.draw_queue.quota(self.plugin.owner)["keys"]), 1)

    async def test_speed_command_parallel_and_receipt(self):
        await self.configure(input_rate=1.0, output_rate=2.0, receipt=True, transport="batch")
        self.assertIn("极速", (await self.submit("/绘图模式 极速")).result)
        self.assertEqual(self.plugin.enhancer.read()["settings"]["speed"], "极速")
        gate = asyncio.Event()
        pending = []

        async def complete(**kw):
            i = len(pending)
            pending.append(kw)
            if i == 2:
                gate.set()
            await asyncio.wait_for(gate.wait(), 1)
            return base.NS(
                completion_text=json.dumps([f"画面{i}"]),
                usage=dict(prompt_tokens=100, completion_tokens=50),
            )

        self.model.text_chat.side_effect = complete
        img = {"data": [{"b64_json": fx.ENCODED}], "gpu_seconds": 35.74}
        replies = [{"batch_protocol": "qwen-fifo-1"}, {"job": "f" * 32}, img, {}, img, {}, img, {}]
        with patch.object(drawing, "api", AsyncMock(side_effect=replies)) as api:
            result = await self.finish(await self.submit("/增强画图 3 扩散 窗边", "draw1"))
            self.assertEqual(
                api.await_args_list[1].args[-1]["prompts"], ["画面0", "画面1", "画面2"]
            )
        self.assertIn("$0.000600", result[-1])
        self.assertIn("$0.020364", result[-1])
        self.assertIn("关闭", (await self.submit("/绘图费用 关闭")).result)
        self.assertIn("经济", (await self.submit("/经济模式")).result)

    async def test_missing_prices_not_billed_as_zero(self):
        await self.configure(receipt=True)
        e = await self.submit("/增强画图 一张")
        receipt = e.send.await_args.args[0][-1].text
        self.assertIn("数据不全", receipt)
        self.assertNotIn("$0", receipt)

    async def test_stream_metrics(self):
        await self.configure(streaming=True, thinking="off", target_chars=120)

        class Stream:
            close = AsyncMock()

            async def __aiter__(self):
                for text in ["花", "朵"]:
                    yield base.NS(
                        choices=[base.NS(delta=base.NS(content=text), finish_reason=None)]
                    )
                yield base.NS(choices=[base.NS(delta=base.NS(content=""), finish_reason="stop")])
                yield base.NS(
                    choices=[],
                    usage=base.NS(prompt_tokens=10, completion_tokens=2, total_tokens=12),
                )

        create = AsyncMock(return_value=Stream())
        client = base.NS(chat=base.NS(completions=base.NS(create=create)))
        client.with_options = lambda **kw: client
        self.model.client = client
        self.assertEqual((await self.submit("/补充提示词 花")).result, "花朵")
        self.assertFalse(create.await_args.kwargs["extra_body"]["enable_thinking"])
        self.assertIsNotNone(self.s.history[0]["first_ms"])
        self.assertEqual(self.s.history[0]["tokens"], 12)
        Stream.close.assert_awaited_once()

    setUp = base.EnhancementTests.setUp
    asyncTearDown = base.EnhancementTests.asyncTearDown
    configure = base.EnhancementTests.configure

    async def submit(self, text, key="one"):
        e = fx.ImageEvent(text, message_id=key)
        e.send = AsyncMock()
        await self.plugin.manual_image(e)
        self.assertTrue(e.stopped)
        return e

    async def finish(self, e):
        await asyncio.gather(*self.plugin.draw_queue.tasks)
        return [c.args[0] for c in e.send.await_args_list]

    async def test_local_echo_order(self):
        await self.configure()
        self.settings["daily_limit"] = 10
        self.model.text_chat.side_effect = [
            base.NS(completion_text="A"),
            base.NS(completion_text="B"),
        ]
        e = await self.submit("/增强画图 5 提示词1 提示词返回 增强画图  2 提示词2")
        result = await self.finish(e)
        self.assertEqual(result[1:], [[fx.PNG]] * 7)
        self.assertIn("A", result[0])
        self.assertEqual(
            [json.loads(r.content)["prompt"] for r in self.calls], ["A"] * 5 + ["B"] * 2
        )
        self.assertEqual(self.model.text_chat.await_count, 2)
        self.assertIn("处理过", (await self.submit("/增强画图 2 A")).result)

    async def test_spread_and_global(self):
        await self.configure(logging=False)
        self.model.text_chat.side_effect = [
            base.NS(completion_text='["画面甲","画面乙"]'),
            base.NS(completion_text="星空"),
        ]
        e = await self.submit("/增强画图 2 @自由 扩散 海边 全部提示词返回\n/增强画图 夜景")
        result = await self.finish(e)
        self.assertEqual(len(result), 6)
        self.assertIn("画面甲", result[0])
        self.assertIn("星空", result[2])
        self.assertIn("画面乙", str(adapter.logger.info.mock_calls))
        self.assertEqual(
            [json.loads(c.content)["prompt"] for c in self.calls], ["画面甲", "画面乙", "星空"]
        )

    async def test_batch_ignores_legacy_daily_limit(self):
        await self.configure()
        self.settings["daily_limit"] = 0
        result = await self.finish(await self.submit("/画图 7 x"))
        self.assertEqual(result, [[fx.PNG]] * 7)

    async def test_validation_before_billing(self):
        await self.configure()
        self.assertIn("不存在", (await self.submit("/增强画图 2 a 增强画图 @未知 b")).result)
        self.assertIn("范围", (await self.submit("/画图 0 x")).result)
        self.model.text_chat.assert_not_awaited()
        self.model.text_chat.return_value = base.NS(completion_text='["A","A"]')
        self.assertIn("重复", (await self.finish(await self.submit("/增强画图 2 扩散 x")))[0])
        self.assertFalse(self.calls)

    async def test_queue_and_cancel(self):
        await self.configure()
        first = await self.submit("/自拍 2 x")
        await self.submit("/画图 2 y", "two")
        self.assertIn("#2", (await self.submit("/绘图进度")).result)
        await self.submit("/取消绘图 2")
        self.assertEqual(await self.finish(first), [[fx.PNG]] * 2)
        self.assertEqual(len(self.calls), 2)
        self.model.text_chat.assert_not_called()

    async def test_batch_protocol(self):
        self.response = {"data": [{"b64_json": fx.ENCODED}]}
        await self.configure(transport="batch")
        replies = [
            {"batch_protocol": "qwen-fifo-1"},
            {"job": "f" * 32},
            self.response,
            {},
            self.response,
            {},
        ]
        with patch.object(drawing, "api", AsyncMock(side_effect=replies)) as api:
            result = await self.finish(await self.submit("/画图 2 原文"))
            self.assertEqual(result, [[fx.PNG]] * 2)
            self.assertEqual(api.await_args_list[1].args[-1], dict(prompts=["原文", "原文"]))
            self.assertEqual(api.await_count, 6)
        self.assertFalse(self.calls)

    async def test_running_then_read_timeout_only_retries_index(self):
        await self.configure(transport="batch")
        image = {"data": [{"b64_json": fx.ENCODED}]}
        replies = [
            {"batch_protocol": "qwen-fifo-1"},
            {"job": "b" * 32},
            {"state": "running", "done": 0, "total": 3},
            drawing.httpx.ReadTimeout("slow"),
            image,
            {"ok": True},
            image,
            {"ok": True},
            image,
            {"ok": True},
        ]
        with (
            patch.object(drawing, "api", AsyncMock(side_effect=replies)) as api,
            patch.object(asyncio, "sleep", AsyncMock()),
        ):
            result = await self.finish(await self.submit("/画图 3 原文"))
        self.assertEqual(result, [[fx.PNG]] * 3)
        actions = [
            (c.args[3] if len(c.args) > 3 else "GET", c.args[1].path.split("/")[-1])
            for c in api.await_args_list
        ]
        self.assertEqual(
            actions,
            [
                ("GET", "health"),
                ("POST", "batches"),
                ("GET", "0"),
                ("GET", "0"),
                ("GET", "0"),
                ("POST", "0"),
                ("GET", "1"),
                ("POST", "1"),
                ("GET", "2"),
                ("POST", "2"),
            ],
        )
        self.assertIsNone(self.plugin.draw_queue.checkpoint())

    async def test_invalid_200_or_send_failure_keeps_image(self):
        await self.configure(transport="batch")
        replies = [
            {"batch_protocol": "qwen-fifo-1"},
            {"job": "c" * 32},
            {"data": [{"b64_json": fx.ENCODED[:-8]}]},
        ]
        with patch.object(drawing, "api", AsyncMock(side_effect=replies)) as api:
            result = await self.finish(await self.submit("/画图 3 原文"))
            self.assertEqual(api.await_count, 3)
            self.assertIn("/恢复绘图", result[0])
        self.assertEqual(self.plugin.draw_queue.checkpoint()["done"], 0)
        with patch.object(
            drawing, "api", AsyncMock(return_value={"data": [{"b64_json": fx.ENCODED}]})
        ) as api:
            event = await self.submit("/恢复绘图")
            event.send.side_effect = [RuntimeError("QQ offline"), None]
            await self.finish(event)
            self.assertEqual(api.await_count, 1)
            self.assertEqual(self.plugin.draw_queue.checkpoint()["done"], 0)

    async def test_text_spread(self):
        await self.configure()
        self.model.text_chat.return_value = base.NS(completion_text='["A","B"]')
        result = await self.finish(await self.submit("/补充提示词 2 轻度扩散 雨景"))
        self.assertEqual(len(result), 2)
        self.assertFalse(self.calls)

    async def test_resume_without_second_submission(self):
        self.response = {"data": [{"b64_json": fx.ENCODED}]}
        await self.configure(transport="batch")
        replies = [
            {"batch_protocol": "qwen-fifo-1"},
            {"job": "a" * 32},
            self.response,
            {},
            TimeoutError(),
        ]
        with patch.object(drawing, "api", AsyncMock(side_effect=replies)):
            await self.finish(await self.submit("/画图 2 原文"))
        self.plugin.draw_queue = drawing.Queue(self.plugin)
        self.assertIn("1/2", (await self.submit("/绘图进度")).result)
        with patch.object(drawing, "api", AsyncMock(side_effect=[self.response, {}])) as api:
            result = await self.finish(await self.submit("/恢复绘图"))
            self.assertEqual(result, [[fx.PNG]])
            self.assertEqual(api.await_count, 2)
            self.assertIsNone(self.plugin.draw_queue.checkpoint())
