"""Adapter behaviour with fake AstrBot surfaces and the real SQLite store.

These exercise commands and delivery without a QQ session or a paid model call.
The fake API signatures follow the AstrBot methods used by main.py; the real
framework and platform still require the documented deployment smoke test.
"""

import asyncio
import importlib
import json
import os
import sys
import tempfile
import types
import unittest
from datetime import datetime
from pathlib import Path
from unittest.mock import AsyncMock, Mock, patch

import httpx

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))


class Plain:
    def __init__(self, text):
        self.text = text


class Image:
    def __init__(self, url="", file="", path=""):
        self.url, self.file, self.path = url, file, path


class Reply:
    def __init__(self, chain=None, message_str="", time=0):
        self.chain = chain
        self.message_str = message_str
        self.time = time


class MessageChain:
    def __init__(self):
        self.text = ""

    def message(self, text):
        self.text += text
        return self


def unchanged_decorator(*args, **kwargs):
    def decorate(function):
        function._test_registration = (args, kwargs)
        return function

    return decorate


class Star:
    def __init__(self, context):
        self.context = context


def load_adapter():
    modules = {
        name: types.ModuleType(name)
        for name in (
            "astrbot",
            "astrbot.api",
            "astrbot.api.event",
            "astrbot.api.star",
            "astrbot.api.message_components",
        )
    }
    modules["astrbot"].__path__ = []
    modules["astrbot.api"].__path__ = []
    modules["astrbot.api"].AstrBotConfig = dict
    modules["astrbot.api"].logger = Mock()
    modules["astrbot.api.event"].AstrMessageEvent = object
    modules["astrbot.api.event"].MessageChain = MessageChain
    modules["astrbot.api.event"].filter = types.SimpleNamespace(
        command=unchanged_decorator,
        event_message_type=unchanged_decorator,
        on_llm_request=unchanged_decorator,
        on_agent_begin=unchanged_decorator,
        on_agent_done=unchanged_decorator,
        on_decorating_result=unchanged_decorator,
        llm_tool=unchanged_decorator,
        EventMessageType=types.SimpleNamespace(PRIVATE_MESSAGE="private-message"),
    )
    modules["astrbot.api.star"].Context = object
    modules["astrbot.api.star"].Star = Star
    modules["astrbot.api.star"].StarTools = types.SimpleNamespace(get_data_dir=Mock())
    modules["astrbot.api.star"].register = unchanged_decorator
    modules["astrbot.api.message_components"].Plain = Plain
    modules["astrbot.api.message_components"].Image = Image
    modules["astrbot.api.message_components"].Reply = Reply
    with patch.dict(sys.modules, modules):
        return importlib.import_module("astrbot_plugin_personal_todo.main")


adapter = load_adapter()


def stamp(value):
    return int(datetime.fromisoformat(value).timestamp())


NOW = stamp("2026-11-05T12:00:00+08:00")


def extraction(**changes):
    task = {
        "title": "提交报名材料",
        "due_at": "2026-11-06T18:00:00+08:00",
        "due_precision": "datetime",
        "importance": "normal",
        "importance_reason": "用户指定事项",
        "source_excerpt": "明天18点前提交报名材料",
        "remind_at": [],
        "needs_confirmation": False,
        "question": "",
    }
    task.update(changes)
    return json.dumps({"tasks": [task], "questions": []}, ensure_ascii=False)


def automatic_extraction(**changes):
    payload = json.loads(extraction(**changes))
    payload["is_task"] = True
    return json.dumps(payload, ensure_ascii=False)


class Event:
    def __init__(self, text, *, sender="123", private=True, message_id="m1", components=None):
        self.text = text
        self.sender = sender
        self.private = private
        self.unified_msg_origin = f"qq:private:{sender}" if private else "qq:group:789"
        self.message_obj = types.SimpleNamespace(message_id=message_id)
        self.components = [Plain(text)] if components is None else components
        self.stopped = False
        self.extras = {}
        self.result = None

    def is_private_chat(self):
        return self.private

    def get_platform_name(self):
        return "aiocqhttp"

    def get_sender_id(self):
        return self.sender

    def get_message_str(self):
        return self.text

    def get_messages(self):
        return self.components

    def stop_event(self):
        self.stopped = True

    def plain_result(self, text):
        return text

    def get_extra(self, key, default=None):
        return self.extras.get(key, default)

    def set_extra(self, key, value):
        self.extras[key] = value

    def get_result(self):
        return self.result

    def set_result(self, value):
        self.result = (
            types.SimpleNamespace(chain=[Plain(value)]) if isinstance(value, str) else value
        )


class PluginTests(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.path = Path(self.temp.name) / "todo.sqlite3"
        self.context = types.SimpleNamespace(
            get_current_chat_provider_id=AsyncMock(return_value="deepseek-provider"),
            llm_generate=AsyncMock(
                return_value=types.SimpleNamespace(completion_text=extraction())
            ),
            send_message=AsyncMock(return_value=True),
        )
        self.config = {
            "owner_qq": "123",
            "daily_summary_enabled": False,
            "conversational_mode": False,
        }
        self.plugin = adapter.PersonalTodoPlugin(self.context, self.config)
        self.plugin.store = adapter.TaskStore(self.path)
        self.plugin.client = types.SimpleNamespace(aclose=AsyncMock())
        self.plugin.poll_seconds = 30
        self.plugin.model_timeout = 1
        self.plugin.lead_minutes = 120
        self.plugin.date_clock = "20:00"
        self.plugin.image_limit = 8 * 1024**2
        self.clock = patch.object(adapter.time, "time", return_value=NOW)
        self.clock.start()
        adapter.logger.reset_mock()

    @patch.dict(os.environ, {"PERSONAL_TODO_RECALL_TOKEN": "x" * 43})
    async def test_recall_owner_cache_and_revoke(self):
        calls = []

        def serve(request):
            calls.append(request.url.path)
            if len(calls) == 4:
                return httpx.Response(401)
            if request.url.path.endswith("identity"):
                return httpx.Response(200, json={"id": "token", "course_ids": ["A"]})
            return httpx.Response(
                200,
                json={
                    "next_offset": None,
                    "data": [{"name": "艺术史", "studied": 2, "total": 10, "mastered": 1}],
                },
            )

        self.plugin.recall = adapter.RecallClient(httpx.MockTransport(serve))
        for event in [Event("学习进度", sender="456"), Event("学习进度", private=False)]:
            self.assertIn("未获授权", await self.plugin.recall_study(event, "progress"))
        self.assertFalse(calls)
        for expected in ("2/10", "2/10", "撤销"):
            event = Event("我的艺术史进度怎么样？")
            replies = [x async for x in self.plugin.auto_capture(event)]
            self.assertTrue(event.stopped)
            self.assertIn(expected, replies[0])
        self.assertEqual(calls.count("/api/service/v1/progress"), 1)

    @patch.dict(os.environ, {"PERSONAL_TODO_RECALL_TOKEN": "x" * 43})
    async def test_recall_timeout(self):
        def timeout(request):
            raise httpx.ReadTimeout("timeout")

        self.plugin.recall = adapter.RecallClient(httpx.MockTransport(timeout))
        self.assertIn("不可用", await self.plugin.recall.query("today"))
        self.assertEqual(self.plugin.store.list_tasks("123"), [])

    async def learn(self, text):
        event = Event(text)
        reply = [value async for value in self.plugin.auto_capture(event)]
        self.assertTrue(event.stopped)
        return reply[0]

    def snapshot(self):
        return dict(
            complete=True,
            day="2026-11-05",
            timezone="Asia/Shanghai",
            courses={"art": "艺术史"},
            items=[
                dict(
                    external_id="q1",
                    course="art",
                    status="pending",
                    kind="due",
                    paused=False,
                    due="overdue",
                    due_at="2026-11-03T00:00:00Z",
                )
            ],
        )

    @patch.dict(os.environ, {"PERSONAL_TODO_RECALL_TOKEN": "x" * 43})
    async def test_learning_delivery_http_restart(self):
        import threading
        from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

        snap = self.snapshot()

        class Handler(BaseHTTPRequestHandler):
            def do_GET(self):
                if self.path != "/api/service/v1/reminders":
                    self.send_error(404)
                    return
                self.send_response(200)
                self.end_headers()
                self.wfile.write(json.dumps(snap).encode())

            def log_message(self, *args):
                pass

        server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        threading.Thread(target=server.serve_forever, daemon=True).start()
        self.addCleanup(server.server_close)
        self.addCleanup(server.shutdown)

        class Local(httpx.AsyncHTTPTransport):
            async def handle_async_request(self, request):
                request.url = request.url.copy_with(port=server.server_port)
                return await super().handle_async_request(request)

        self.plugin.recall = adapter.RecallClient(Local())
        await self.learn("每天早上八点提醒我学习。")
        await self.plugin._tick(NOW)
        self.context.send_message.assert_awaited_once()
        self.assertIn("逾期 1", self.context.send_message.await_args.args[1].text)
        self.plugin.store.close()
        self.plugin.store = adapter.TaskStore(self.path)
        await self.plugin._tick(NOW + 90)
        db = self.plugin.store._conn
        self.assertEqual(
            db.execute("SELECT count(*) FROM learning_jobs WHERE state='sent'").fetchone()[0], 2
        )
        snap["items"][0]["status"] = "done"
        await self.plugin._tick(NOW + 180)
        self.assertEqual(
            db.execute("SELECT state FROM learning_jobs WHERE source='recall'").fetchone()[0],
            "done",
        )
        self.context.send_message.assert_awaited_once()
        self.context.llm_generate.assert_not_awaited()

    @patch.dict(os.environ, {"PERSONAL_TODO_RECALL_TOKEN": "x" * 43})
    async def test_learning_offline_pause_retry(self):
        snap = self.snapshot()
        self.plugin.recall.learning = AsyncMock(return_value=snap)
        await self.learn("开启每日学习提醒")
        await self.learn("关闭每日简报")
        await self.learn("暂停艺术史提醒")
        await self.plugin._tick(NOW)
        self.context.send_message.assert_not_awaited()
        await self.learn("恢复艺术史提醒")
        self.context.send_message.side_effect = [RuntimeError(), True]
        await self.plugin._tick(NOW + 60)
        for error in (
            httpx.ReadTimeout("test"),
            httpx.HTTPStatusError("test", request=Mock(), response=httpx.Response(401)),
        ):
            self.plugin.recall.learning.side_effect = error
            await self.plugin._tick(NOW + 120)
            self.plugin._next_learning = 0
        self.assertEqual(self.context.send_message.await_count, 1)
        self.plugin.recall.learning.side_effect = None
        await self.plugin._tick(NOW + 240)
        self.assertEqual(self.context.send_message.await_count, 2)
        db = self.plugin.store._conn
        self.assertEqual(
            [r[0] for r in db.execute("SELECT outcome FROM learning_audit")], ["pending", "sent"]
        )
        snap["items"] = []
        await self.plugin._tick(NOW + 360)
        await self.learn("学习时区 UTC")
        await self.learn("今天暂时不提醒")
        await self.learn("开启每日简报")
        await self.plugin._tick(NOW + 8 * 3600)
        self.assertEqual(self.context.send_message.await_count, 2)
        self.context.send_message.side_effect = None
        await self.plugin._tick(NOW + 86400)
        self.assertEqual(self.context.send_message.await_count, 2)  # 04:00 UTC
        await self.plugin._tick(NOW + 86400 + 4 * 3600)
        self.assertEqual(self.context.send_message.await_count, 3)

    @patch.dict(os.environ, {"PERSONAL_TODO_RECALL_TOKEN": "x" * 43})
    async def test_explicit_exam(self):
        self.assertIn("没有", await self.learn("距离英语考试还有多久？"))
        tasks, _ = self.plugin.store.add_tasks(
            "123",
            "qq:private:123",
            "exam",
            [
                dict(
                    title="英语考试",
                    due_at=NOW + 86400,
                    due_precision="datetime",
                    importance="high",
                    importance_reason="",
                    source_excerpt="",
                    reminder_times=[NOW + 3600],
                )
            ],
            NOW,
        )
        await self.learn("标记考试 #" + str(tasks[0]["id"]))
        self.assertIn("还有 1 天", await self.learn("距离英语考试还有多久？"))
        self.assertEqual(self.plugin.store.claim_due(NOW + 86401), [])
        self.assertFalse(
            adapter.learning.exams(self.plugin.store._conn, "123", NOW + 86401, adapter.LOCAL_TZ)
        )

    @patch.dict(os.environ, {"PERSONAL_TODO_RECALL_TOKEN": "x" * 43})
    async def test_analysis_owner_confirmation(self):
        client = AsyncMock(
            return_value=dict(
                ticket="example",
                courses=["艺术史"],
                since="a",
                until="b",
                model="mock",
                mode="fast",
                ceiling=100,
                warning="",
                sources=["progress"],
            )
        )
        self.plugin.recall.learning = client
        self.assertIn("费用", await self.learn("分析我最近七天的学习情况。"))
        client.assert_awaited_once()
        for event in (Event("确认付费分析", sender="456"), Event("确认付费分析", private=False)):
            self.assertFalse([x async for x in self.plugin.auto_capture(event)])
        client.return_value = dict.fromkeys(
            ["analysis", "inference", "weaknesses", "errors", "practice", "suggestions"], "模拟"
        )
        self.assertIn("模拟", await self.learn("确认付费分析"))
        self.assertIn("没有有效", await self.learn("确认付费分析"))
        self.assertEqual(client.await_count, 2)

    async def asyncTearDown(self):
        await self.plugin.terminate()
        self.clock.stop()
        self.temp.cleanup()

    async def capture(self, event):
        results = [result async for result in self.plugin.capture(event)]
        self.assertEqual(1, len(results))
        return results[0]

    async def command(self, text, **kwargs):
        event = Event(text, **kwargs)
        results = [result async for result in self.plugin.todo(event)]
        self.assertTrue(event.stopped)
        self.assertEqual(1, len(results))
        return results[0]

    async def automatic(self, event):
        return [result async for result in self.plugin.auto_capture(event)]

    async def dispatch(self, event, merger):
        """Simulate priority-ordered registered handlers, including a chat merger.

        Matching metadata comes from the decorators, not a direct call to the
        auto handler, so removing its registration makes the regression fail.
        """
        token = event.text.lstrip("/").split(maxsplit=1)[0] if event.text else ""
        handlers = []
        for name in ("capture", "todo", "auto_capture"):
            method = getattr(self.plugin, name)
            args, options = method._test_registration
            if args[0] == "private-message":
                matched = event.private
            else:
                matched = token in {args[0], *options.get("alias", set())}
            if matched:
                handlers.append((options.get("priority", 0), method))
        handlers.append((100, merger))
        outputs = []
        for _, method in sorted(handlers, key=lambda item: -item[0]):
            outputs.extend([value async for value in method(event)])
            if event.stopped:
                break
        return outputs

    async def test_plain_notification_is_saved_before_merger_or_regular_chat(self):
        self.context.llm_generate.return_value = types.SimpleNamespace(
            completion_text=automatic_extraction(
                title="完成四级词汇4作业", due_at="2026-11-07T21:00:00+08:00"
            )
        )
        merger = Mock()

        async def merge_and_chat(event):
            merger()
            yield "我记一下"

        event = Event("四级词汇4作业已发布在U校园，截止时间7号21点，请按时完成。")
        results = await self.dispatch(event, merge_and_chat)
        self.assertEqual(1, len(results))
        self.assertIn("已添加", results[0])
        self.assertIn("#001", results[0])
        self.assertIn("完成四级词汇4作业", await self.command("/待办"))
        self.assertTrue(event.stopped)
        merger.assert_not_called()
        self.assertEqual(1, self.context.llm_generate.await_count)
        self.assertTrue(any("已入库" in str(call) for call in adapter.logger.info.call_args_list))

    async def test_plain_image_is_captured_without_command(self):
        self.context.llm_generate.return_value = types.SimpleNamespace(
            completion_text=automatic_extraction()
        )
        event = Event("", components=[Image(url="https://qq.example/notice.png")])
        with patch.object(
            adapter, "image_data_uri", new=AsyncMock(return_value="data:image/png;base64,eA==")
        ):
            results = await self.automatic(event)
        self.assertIn("已添加", results[0])
        self.assertTrue(event.stopped)
        self.assertEqual(1, len(self.context.llm_generate.await_args.kwargs["image_urls"]))

    async def test_normal_chat_continues_without_creating_task_or_draft(self):
        self.context.llm_generate.return_value = types.SimpleNamespace(
            completion_text='{"is_task":false,"tasks":[],"questions":[]}'
        )
        event = Event("你好，今天过得怎么样？")

        async def regular_chat(_):
            yield "你好"

        self.assertEqual(["你好"], await self.dispatch(event, regular_chat))
        self.assertFalse(event.stopped)
        self.assertEqual([], self.plugin.store.list_tasks("123"))
        self.assertIsNone(self.plugin.store.get_meta(f"draft:123:{event.unified_msg_origin}"))

    async def test_ambiguous_plain_notification_prompts_instead_of_fake_saved_reply(self):
        self.context.llm_generate.return_value = types.SimpleNamespace(
            completion_text=automatic_extraction(
                title="完成四级词汇4作业",
                due_at=None,
                due_precision="none",
                needs_confirmation=True,
                question="7号晚上具体几点截止？",
            )
        )
        event = Event("四级词汇4作业已发布在U校园，截止时间7号晚上，请按时完成。")
        results = await self.automatic(event)
        self.assertIn("暂未保存", results[0])
        self.assertIn("7号晚上具体几点", results[0])
        self.assertTrue(event.stopped)
        self.assertEqual([], self.plugin.store.list_tasks("123"))
        draft = json.loads(self.plugin.store.get_meta(f"draft:123:{event.unified_msg_origin}"))
        self.assertEqual("create", draft["mode"])
        self.context.llm_generate.return_value = types.SimpleNamespace(completion_text=extraction())
        self.assertIn(
            "已添加", await self.command("/待办 补充 11月7日21点截止", message_id="answer")
        )

    async def test_auto_respects_disabled_flag_owner_and_platform(self):
        self.config["auto_capture_enabled"] = False
        self.assertEqual([], await self.automatic(Event("明天18点交材料")))
        self.config["auto_capture_enabled"] = True
        for event in (
            Event("明天18点交材料", sender="456"),
            Event("明天18点交材料", private=False),
        ):
            self.assertEqual([], await self.automatic(event))
            self.assertFalse(event.stopped)
        event = Event("明天18点交材料")
        event.get_platform_name = lambda: "webchat"
        self.assertEqual([], await self.automatic(event))
        self.context.llm_generate.assert_not_awaited()

    async def test_auto_leaves_commands_including_stripped_prefix_untouched(self):
        for text, raw in (("/待办", "/待办"), ("new", "/new"), ("其他插件命令", "其他插件命令")):
            event = Event(text, components=[Plain(raw)])
            if text == "其他插件命令":
                event.extras["activated_handlers"] = [
                    types.SimpleNamespace(event_filters=[type("CommandFilter", (), {})()])
                ]
            self.assertEqual([], await self.automatic(event))
            self.assertFalse(event.stopped)
        self.context.llm_generate.assert_not_awaited()

    async def test_list_command_is_not_reinterpreted_by_auto_or_merger(self):
        merger = Mock()

        async def merge_and_chat(_):
            merger()
            yield "错误：普通回复"

        results = await self.dispatch(Event("/待办"), merge_and_chat)
        self.assertEqual(1, len(results))
        self.assertIn("没有未完成待办", results[0])
        merger.assert_not_called()
        self.context.llm_generate.assert_not_awaited()

    async def test_auto_invalid_model_output_is_logged_without_false_save(self):
        self.context.llm_generate.return_value = types.SimpleNamespace(completion_text="我记一下")
        event = Event("明天18点交材料")
        result = await self.automatic(event)
        self.assertIn("没有保存", result[0])
        self.assertTrue(event.stopped)
        self.assertEqual([], self.plugin.store.list_tasks("123"))
        adapter.logger.warning.assert_called()

    async def test_status_reports_version_and_auto_default_for_existing_config(self):
        result = await self.command("/待办 状态")
        self.assertIn("v0.6.0", result)
        self.assertIn("私聊自动识别：开启", result)

    def add_due_task(
        self, *, title="交材料", owner="123", precision="datetime", times=None, source="s1"
    ):
        rows, _ = self.plugin.store.add_tasks(
            owner,
            f"qq:private:{owner}",
            source,
            [
                {
                    "title": title,
                    "due_at": stamp("2026-11-06T23:59:59+08:00"),
                    "due_precision": precision,
                    "importance": "normal",
                    "importance_reason": "测试",
                    "source_excerpt": "测试来源",
                    "reminder_times": [NOW] if times is None else times,
                }
            ],
            NOW - 60,
        )
        return rows[0]

    async def test_only_configured_owner_private_chat_can_use_plugin(self):
        for event in (
            Event("/记一下 交材料", sender="456"),
            Event("/记一下 交材料", private=False),
        ):
            text = await self.capture(event)
            self.assertTrue(event.stopped)
            self.assertNotIn("已添加", text)
        self.config["owner_qq"] = ""
        self.assertIn("owner_qq", await self.command("/待办"))
        self.context.llm_generate.assert_not_awaited()
        self.assertEqual([], self.plugin.store.list_tasks("123"))

    async def test_create_complete_and_cancel_stop_future_reminders(self):
        result = await self.capture(Event("/记一下 明天18点前提交报名材料"))
        self.assertIn("已添加", result)
        self.assertIn("#001", result)
        self.assertIn("2026-11-06 16:00", result)
        self.assertIn("已完成", await self.command("/待办 完成 1"))
        self.context.llm_generate.assert_awaited_once()
        await self.plugin._tick(stamp("2026-11-06T16:00:00+08:00"))
        self.context.send_message.assert_not_awaited()
        await self.capture(Event("/记一下 再交一份材料", message_id="m2"))
        self.assertIn("已取消", await self.command("/待办 取消 2"))
        await self.plugin._tick(stamp("2026-11-06T18:00:00+08:00"))
        self.context.send_message.assert_not_awaited()

    async def test_timeout_and_invalid_output_leave_no_task(self):
        async def slow_model(**kwargs):
            await asyncio.sleep(10)

        self.plugin.model_timeout = 0.001
        self.context.llm_generate.side_effect = slow_model
        text = await self.capture(Event("/记一下 交材料"))
        self.assertIn("超时", text)
        self.assertEqual([], self.plugin.store.list_tasks("123"))
        self.context.llm_generate.side_effect = None
        self.context.llm_generate.return_value = types.SimpleNamespace(completion_text="不是JSON")
        text = await self.capture(Event("/记一下 交材料", message_id="m2"))
        self.assertIn("没有保存", text)
        self.assertEqual([], self.plugin.store.list_tasks("123"))

    async def test_quote_and_image_evidence_are_sent_to_model_once(self):
        reference = "https://qq.example/image.png"
        event = Event(
            "/记一下",
            components=[
                Plain("/记一下"),
                Image(url=reference),
                Reply(
                    chain=[Plain("明天18点交材料"), Image(url=reference)],
                    time=NOW - 86400,
                ),
            ],
        )
        encoded = "data:image/png;base64,eA=="
        with patch.object(adapter, "image_data_uri", new=AsyncMock(return_value=encoded)) as reader:
            result = await self.capture(event)
        self.assertIn("已添加", result)
        reader.assert_awaited_once_with(reference, self.plugin.client, self.plugin.image_limit)
        args = self.context.llm_generate.await_args.kwargs
        self.assertEqual([encoded], args["image_urls"])
        self.assertEqual([], args["contexts"])
        payload = json.loads(args["prompt"])
        self.assertEqual("明天18点交材料", payload["quoted_messages"][0]["text"])
        self.assertEqual(NOW - 86400, payload["quoted_messages"][0]["sent_at_unix"])

    async def test_unreadable_quote_does_not_call_model(self):
        result = await self.capture(Event("/记一下", components=[Reply()]))
        self.assertIn("无法读取", result)
        self.context.llm_generate.assert_not_awaited()
        self.assertEqual([], self.plugin.store.list_tasks("123"))

    async def test_image_count_and_decoding_fail_before_model_or_save(self):
        too_many = Event(
            "/记一下",
            components=[Image(url=f"https://qq.example/{number}.png") for number in range(4)],
        )
        with patch.object(adapter, "image_data_uri", new=AsyncMock()) as reader:
            result = await self.capture(too_many)
            self.assertIn("最多识别3张", result)
            reader.assert_not_awaited()
        one_image = Event("/记一下", components=[Image(file="base64://not-an-image")])
        with patch.object(
            adapter,
            "image_data_uri",
            new=AsyncMock(side_effect=adapter.MediaError("图片太大或编码无效")),
        ) as reader:
            result = await self.capture(one_image)
            reader.assert_awaited_once_with(
                "base64://not-an-image", self.plugin.client, 8 * 1024**2
            )
        self.assertIn("没有保存", result)
        self.context.llm_generate.assert_not_awaited()
        self.assertEqual([], self.plugin.store.list_tasks("123"))

    async def test_replayed_platform_message_does_not_create_duplicate(self):
        event = Event("/记一下 明天18点交材料", message_id="same-platform-id")
        self.assertIn("已添加", await self.capture(event))
        result = await self.capture(event)
        self.assertIn("未重复添加", result)
        self.assertEqual(1, len(self.plugin.store.list_tasks("123")))

    async def test_clarification_is_saved_only_after_resolving_question(self):
        self.context.llm_generate.return_value = types.SimpleNamespace(
            completion_text=extraction(
                due_at=None,
                due_precision="none",
                needs_confirmation=True,
                question="截图中的明天是几号？",
            )
        )
        original = Event("/记一下 截图说明明天交材料", message_id="original")
        result = await self.capture(original)
        self.assertIn("暂未保存", result)
        self.assertEqual([], self.plugin.store.list_tasks("123"))
        # The draft is durable, not tied to an event object or image bytes.
        self.plugin.store.close()
        self.plugin.store = adapter.TaskStore(self.path)
        self.context.llm_generate.return_value = types.SimpleNamespace(completion_text=extraction())
        result = await self.command("/待办 补充 明天是11月6日，18点截止", message_id="answer")
        self.assertIn("已添加", result)
        self.assertEqual(1, len(self.plugin.store.list_tasks("123")))
        saved = self.plugin.store.list_tasks("123")[0]
        self.assertEqual(self.plugin._source_key(original, ""), saved["source_key"])
        payload = json.loads(self.context.llm_generate.await_args.kwargs["prompt"])
        self.assertIn("previous_submission", payload)
        self.assertEqual(["截图中的明天是几号？"], payload["questions_to_resolve"])

    async def test_due_jobs_group_and_retry_without_any_model_request(self):
        first = self.add_due_task(title="报名材料", precision="date", source="s1")
        second = self.add_due_task(title="会议记录", source="s2")
        self.context.send_message.return_value = False
        await self.plugin._tick(NOW)
        self.assertEqual(1, self.context.send_message.await_count)
        sent = self.context.send_message.await_args.args[1].text
        self.assertIn("报名材料", sent)
        self.assertIn("会议记录", sent)
        self.assertIn("2026-11-06（未指定具体时刻）", sent)
        self.assertEqual(1, self.plugin.store.list_reminders(first["id"], "123")[0]["attempts"])
        await self.plugin._tick(NOW + 29)
        self.assertEqual(1, self.context.send_message.await_count)
        self.context.send_message.return_value = True
        with patch.object(adapter.time, "time", return_value=NOW + 30):
            await self.plugin._tick(NOW + 30)
        self.assertEqual(2, self.context.send_message.await_count)
        self.assertEqual([], self.plugin.store.list_reminders(first["id"], "123"))
        self.assertEqual([], self.plugin.store.list_reminders(second["id"], "123"))
        await self.plugin._tick(NOW + 60)
        self.assertEqual(2, self.context.send_message.await_count)
        self.context.llm_generate.assert_not_awaited()

    async def test_daily_summary_is_once_per_local_day_across_restart(self):
        self.config["daily_summary_enabled"] = True
        self.add_due_task(times=[])
        await self.command("/待办 列表")
        evening = stamp("2026-11-05T21:00:00+08:00")
        await self.plugin._daily_summary(evening - 60)
        self.context.send_message.assert_not_awaited()
        await self.plugin._daily_summary(evening)
        self.assertEqual(1, self.context.send_message.await_count)
        self.plugin.store.close()
        self.plugin.store = adapter.TaskStore(self.path)
        await self.plugin._daily_summary(evening + 60)
        self.assertEqual(1, self.context.send_message.await_count)
        await self.plugin._daily_summary(evening + 86400)
        self.assertEqual(2, self.context.send_message.await_count)
        self.assertIn("未完成待办汇总", self.context.send_message.await_args.args[1].text)

    async def test_changed_owner_does_not_send_old_owner_tasks(self):
        task = self.add_due_task(owner="123")
        self.plugin.store.set_meta("origin:123", "qq:private:123")
        self.config["owner_qq"] = "456"
        self.config["daily_summary_enabled"] = True
        await self.plugin._tick(stamp("2026-11-05T21:00:00+08:00"))
        self.context.send_message.assert_not_awaited()
        reminders = self.plugin.store.list_reminders(task["id"], "123")
        self.assertEqual("failed", reminders[0]["state"])
        self.assertEqual("pending", self.plugin.store.get_task(task["id"], "123")["status"])

    async def test_owner_changed_during_model_request_cannot_reassign_submission(self):
        async def response_after_owner_changed(**kwargs):
            self.config["owner_qq"] = "456"
            return types.SimpleNamespace(completion_text=extraction())

        self.context.llm_generate.side_effect = response_after_owner_changed
        result = await self.capture(Event("/记一下 明天18点交材料"))
        self.assertNotIn("已添加", result)
        self.assertEqual([], self.plugin.store.list_tasks("123"))
        self.assertEqual([], self.plugin.store.list_tasks("456"))


if __name__ == "__main__":
    unittest.main()
