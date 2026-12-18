"""Exercise the registered private handler with a mock HTTP transport and real SQLite."""

import asyncio
import base64
import json
import unittest
from unittest.mock import AsyncMock, patch

import httpx
import test_plugin as fixtures
from test_plugin import Event, Plain, adapter

PNG = base64.b64decode(
    "iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAQAAAC1HAwCAAAAC0lEQVR42mP8/x8AAwMCAO+ip1sAAAAASUVORK5CYII="
)
ENCODED = base64.b64encode(PNG).decode()


class ImageEvent(Event):
    def chain_result(self, chain):
        return chain

    def set_result(self, value):
        self.stopped = False  # AstrBot assigns a fresh result with CONTINUE
        self.result = value


class ManualImageTests(unittest.IsolatedAsyncioTestCase):
    asyncTearDown = fixtures.PluginTests.asyncTearDown

    def setUp(self):
        fixtures.PluginTests.setUp(self)
        draft = self.plugin.enhancer.read()
        draft["settings"]["receipt"] = False
        self.plugin.store.set_meta(adapter.prompt_settings.KEY, draft)
        self.config["conversational_mode"] = True
        self.settings = self.config["image_generation"] = {
            "enabled": True,
            "base_url": "https://images.example/v1/",
            "api_key": "test-credential",
            "model": "demo",
            "custom_headers": '{"X-Project":"test"}',
        }
        self.calls = []
        self.response = {"data": [{"b64_json": "data:image/png;base64," + ENCODED}]}
        real_client = httpx.AsyncClient

        def serve(request):
            self.calls.append(request)
            if isinstance(self.response, Exception):
                raise self.response
            if request.method == "GET":
                return httpx.Response(200, content=PNG)
            return httpx.Response(200, json=self.response)

        def client(**kwargs):
            return real_client(transport=httpx.MockTransport(serve), **kwargs)

        for mock in (
            patch.object(httpx, "AsyncClient", client),
            patch.object(adapter.Comp.Image, "fromBytes", create=True, side_effect=lambda b: b),
        ):
            mock.start()
            self.addCleanup(mock.stop)

    async def dispatch(self, event):
        handlers = [self.plugin.manual_image, self.plugin.auto_capture]
        handlers.sort(key=lambda h: -h._test_registration[1]["priority"])
        self.assertEqual(self.plugin.manual_image, handlers[0])
        await handlers[0](event)
        if not event.stopped:
            self.assertEqual([], [result async for result in handlers[1](event)])
            return "merge/chat"
        return event.result

    async def test_original_slash_component_stops_merger_and_chat(self):
        self.settings.update(width=768, height=1024, quality="high", response_format="b64_json")
        event = ImageEvent("画图 合并", components=[Plain("/画图 原文  A\nB，/待办")])
        self.assertEqual([PNG], await self.dispatch(event))
        self.assertEqual(1, len(self.calls))
        request = self.calls[0]
        self.assertEqual("https://images.example/v1/images/generations", str(request.url))
        self.assertEqual("test", request.headers["X-Project"])
        self.assertEqual("Bearer test-credential", request.headers["Authorization"])
        self.assertEqual(
            {
                "model": "demo",
                "n": 1,
                "prompt": "原文  A\nB，/待办",
                "size": "768x1024",
                "quality": "high",
                "response_format": "b64_json",
            },
            json.loads(request.content),
        )
        self.context.llm_generate.assert_not_awaited()
        replay = ImageEvent("/画图 另一种文字")
        self.assertIn("已经处理", await self.dispatch(replay))
        merged = ImageEvent("/自拍 合并副本", message_id="merged")
        merged.set_extra("chat_merger_merged", True)
        self.assertIsNone(await self.dispatch(merged))
        self.assertEqual(1, len(self.calls))

    async def test_url_download_uses_validated_ip_without_credentials(self):
        self.response = {"data": [{"url": "https://cdn.example/image?signature=abc"}]}
        self.settings.update(
            base_url="https://api.openai.com/v1/images/generations",
            model="gpt-image-1",
            response_format="url",
        )
        with patch.object(
            asyncio.get_running_loop(),
            "getaddrinfo",
            AsyncMock(return_value=[(2, 1, 6, "", ("8.8.8.8", 443))]),
        ):
            self.assertEqual([PNG], await self.dispatch(ImageEvent("/自拍 海边")))
        post, get = self.calls
        self.assertNotIn("response_format", json.loads(post.content))
        self.assertEqual("海边", json.loads(post.content)["prompt"])
        self.assertEqual("cdn.example", get.headers["host"])
        self.assertEqual("8.8.8.8", get.url.host)
        self.assertEqual("cdn.example", get.extensions["sni_hostname"])
        self.assertNotIn("authorization", get.headers)
        self.assertNotIn("x-project", get.headers)

    async def test_permissions_commands_and_unrelated_chat(self):
        self.assertIn("主人", await self.dispatch(ImageEvent("/画图 x", sender="456")))
        self.settings["allow_owner"] = False
        self.assertIn("权限", await self.dispatch(ImageEvent("/自拍 x")))
        self.settings.update(allow_owner=True, commands=["/img"])
        for text in ("帮我画张图", "/画图 x", "img x", "/imgfoo x", "发个自拍吧"):
            self.assertEqual("merge/chat", await self.dispatch(ImageEvent(text)))
        self.assertIn("提示词", await self.dispatch(ImageEvent("/img")))
        self.assertEqual("merge/chat", await self.dispatch(ImageEvent("/img x", private=False)))
        self.assertFalse(self.calls)
        self.assertEqual([PNG], await self.dispatch(ImageEvent("/img 任意")))
        self.settings["enabled"] = False
        self.assertEqual("merge/chat", await self.dispatch(ImageEvent("/img x")))

    async def test_invalid_config_and_private_url_are_not_dispatched(self):
        self.settings.update(custom_headers='{"Host":"evil"}', daily_limit=1)
        self.assertIn("请求头", await self.dispatch(ImageEvent("/画图 x")))
        self.assertFalse(self.calls)
        self.settings["custom_headers"] = "{}"
        self.response = {"data": [{"url": "https://localhost/img"}]}
        with patch.object(
            asyncio.get_running_loop(),
            "getaddrinfo",
            AsyncMock(return_value=[(2, 1, 6, "", ("127.0.0.1", 443))]),
        ):
            self.assertIn("公网", await self.dispatch(ImageEvent("/画图 x")))
        self.assertEqual(1, len(self.calls))

    async def test_timeout_dedup_persists_and_resets_at_beijing_midnight(self):
        self.settings["daily_limit"] = 1
        clock = fixtures.stamp("2026-12-16T23:59:59+08:00")
        adapter.time.time.return_value = clock
        with patch.object(self, "response", httpx.ReadTimeout("test-credential")):
            result = await self.dispatch(ImageEvent("/画图 x"))
            self.assertIn("超时", result)
            self.assertNotIn("test-credential", result + str(adapter.logger.mock_calls))
            self.assertEqual(1, len(self.calls))
        self.plugin.store.close()
        self.plugin.store = adapter.TaskStore(self.path)
        self.assertIn("已经处理", await self.dispatch(ImageEvent("/画图 x")))
        self.assertEqual([PNG], await self.dispatch(ImageEvent("/画图 y", message_id="2")))
        adapter.time.time.return_value = clock + 1
        self.assertEqual([PNG], await self.dispatch(ImageEvent("/画图 y", message_id="3")))

    async def test_bad_payload_and_busy_do_not_retry(self):
        self.response = {"data": [{"b64_json": "dGVzdA=="}]}
        self.assertIn("失败", await self.dispatch(ImageEvent("/画图 x")))
        async with self.plugin.manual_images.lock:
            self.assertIn("还在生成", await self.dispatch(ImageEvent("/画图 y", message_id="2")))
        self.assertEqual(1, len(self.calls))
