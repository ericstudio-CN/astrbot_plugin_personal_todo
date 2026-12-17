import asyncio
import json
import unittest
from unittest.mock import AsyncMock, patch

import test_enhancement as base
import test_manual_image as fx
from test_plugin import adapter

drawing = adapter.drawing


class DrawingTests(unittest.IsolatedAsyncioTestCase):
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

    async def test_validation_before_billing(self):
        await self.configure()
        self.assertIn("额度", (await self.submit("/增强画图 5 a 增强画图 2 b")).result)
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

    async def test_text_spread(self):
        await self.configure()
        self.model.text_chat.return_value = base.NS(completion_text='["A","B"]')
        result = await self.finish(await self.submit("/补充提示词 2 轻度扩散 雨景"))
        self.assertEqual(len(result), 2)
        self.assertFalse(self.calls)

    async def test_resume_without_second_submission(self):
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
