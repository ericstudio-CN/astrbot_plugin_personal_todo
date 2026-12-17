"""Owner-only, single-shot Images API client. No chat model or agent tools."""

from __future__ import annotations

import asyncio
import base64
import ipaddress
import json
import re
import socket
import time
from datetime import datetime

import httpx

from .domain import LOCAL_TZ
from .media import image_mime

MAX_BYTES = 12 * 1024**2
DEFAULT_COMMANDS = ["/画图", "/自拍"]


class ImageError(Exception):
    """Only fixed, safe messages may be shown to the caller."""


def match_command(text, config):
    if not isinstance(config, dict) or config.get("enabled") is not True:
        return None
    parts = text.strip().split(maxsplit=1)
    if not parts or not parts[0].startswith("/"):
        return None
    commands = config.get("commands", DEFAULT_COMMANDS)
    if not isinstance(commands, list) or parts[0] in ("/待办", "/todo", "/记一下", "/记待办"):
        return None
    if not re.fullmatch(r"/[\w-]{1,32}", parts[0]) or parts[0] not in commands:
        return None
    return parts[1] if len(parts) == 2 else ""


def number(config, key, default, low, high):
    value = config.get(key, default)
    if type(value) is not int or not low <= value <= high:
        raise ImageError("请检查生图尺寸、每日额度和超时设置。")
    return value


def request_config(config, prompt):
    if not prompt or len(prompt) > 4000:
        raise ImageError("请在指令后加空格和提示词，最多 4000 字。")
    url = httpx.URL(config.get("base_url", "").strip())
    if url.scheme != "https" or not url.host or url.userinfo or url.query or url.fragment:
        raise ImageError("请使用不含凭据、查询参数和片段的 HTTPS 生图根地址。")
    path = url.path.rstrip("/") or "/v1"
    if not path.endswith("/images/generations"):
        path += "/images/generations"
    model = config.get("model", "").strip()
    key = config.get("api_key", "").strip()
    if not model or not re.fullmatch(r"[!-~]{1,2048}", key):
        raise ImageError("请检查生图模型 ID 和 API Key。")
    custom = json.loads(config.get("custom_headers", "").strip() or "{}")
    if not isinstance(custom, dict) or len(custom) > 32:
        raise ImageError("自定义请求头应为 JSON 对象，最多 32 项。")
    headers = {"Authorization": "Bearer " + key, "Accept-Encoding": "identity"}
    for name, value in custom.items():
        if (
            not re.fullmatch(r"[A-Za-z0-9_-]{1,80}", name)
            or name.lower()
            in {
                "authorization",
                "host",
                "content-length",
                "content-type",
                "transfer-encoding",
                "connection",
                "accept-encoding",
                "proxy-authorization",
            }
            or not isinstance(value, str)
            or not re.fullmatch(r"[ -~]{1,2000}", value)
            or value != value.strip()
        ):
            raise ImageError("自定义请求头格式无效或试图覆盖保留字段。")
        headers[name] = value
    width = number(config, "width", 1024, 64, 4096)
    height = number(config, "height", 1024, 64, 4096)
    body = {"model": model, "prompt": prompt, "n": 1, "size": f"{width}x{height}"}
    quality = config.get("quality", "")
    fmt = config.get("response_format", "")
    if quality not in ("", "auto", "low", "medium", "high", "standard", "hd") or fmt not in (
        "",
        "url",
        "b64_json",
    ):
        raise ImageError("请检查生图质量和返回格式。")
    gpt_image = model.lower().startswith("gpt-image")
    if quality and not (gpt_image and quality in ("standard", "hd")):
        body["quality"] = quality
    if fmt and not (gpt_image and url.host == "api.openai.com"):
        body["response_format"] = fmt
    return url.copy_with(path=path), headers, body


async def read_limited(response, limit):
    if not 200 <= response.status_code < 300:
        raise ImageError(f"生图服务或图片下载返回 HTTP {response.status_code}，未重试。")
    if response.headers.get("content-encoding", "identity").lower() != "identity":
        raise ImageError("服务返回了不支持的压缩内容。")
    size = response.headers.get("content-length", "")
    data = bytearray()
    if not size or (size.isdigit() and int(size) <= limit):
        async for chunk in response.aiter_bytes(65536):
            if len(data) + len(chunk) > limit:
                break
            data.extend(chunk)
        else:
            return bytes(data)
    raise ImageError("生图结果超过大小限制。")


def parse_result(raw):
    result = json.loads(raw)
    item = result["data"][0]
    value = item.get("b64_json") or item.get("url")
    if not isinstance(value, str) or not value.strip():
        raise ImageError("服务未返回有效图片。")
    value = value.strip()
    if value.startswith(("https://", "http://")):
        return httpx.URL(value)
    if value.startswith("data:"):
        prefix, _, value = value.partition(",")
        if not prefix.startswith("data:image/") or not prefix.endswith(";base64"):
            raise ImageError("图片数据格式无效。")
    encoded = b"".join(value.encode("ascii").split())
    return base64.b64decode(encoded + b"=" * (-len(encoded) % 4), validate=True)


async def download(url):
    if (
        url.scheme != "https"
        or not url.host
        or url.userinfo
        or url.fragment
        or url.port not in (None, 443)
    ):
        raise ImageError("图片地址须为公网 HTTPS 地址（443）。")
    # Connect to the validated address itself, retaining the hostname for TLS and Host.
    host = url.raw_host.decode("ascii")
    records = await asyncio.get_running_loop().getaddrinfo(host, 443, type=socket.SOCK_STREAM)
    addresses = [ipaddress.ip_address(record[4][0]) for record in records]
    if not addresses or any(
        not ip.is_global or ip.is_multicast or ip.is_reserved for ip in addresses
    ):
        raise ImageError("图片地址未通过公网地址检查。")
    target = url.copy_with(host=str(addresses[0]))
    async with httpx.AsyncClient(trust_env=False, timeout=None, follow_redirects=False) as client:
        async with client.stream(
            "GET",
            target,
            headers={"Host": url.netloc.decode(), "Accept-Encoding": "identity"},
            extensions={"sni_hostname": host},
        ) as response:
            return await read_limited(response, MAX_BYTES)


async def generate(url, headers, body, *, meter=None):
    async with httpx.AsyncClient(trust_env=False, timeout=None, follow_redirects=False) as client:
        async with client.stream("POST", url, headers=headers, json=body) as response:
            raw = await read_limited(response, MAX_BYTES * 4 // 3 + 65536)
    if meter is not None:
        from .billing import worker

        timing = (await asyncio.to_thread(json.loads, raw)).get("timing")
        if isinstance(timing, dict):
            worker(meter, timing.get("gpu_seconds"))
    result = await asyncio.to_thread(parse_result, raw)
    data = await download(result) if isinstance(result, httpx.URL) else result
    if not data or len(data) > MAX_BYTES:
        raise ImageError("生成图片为空或超过 12 MiB。")
    image_mime(data)
    return data


class ManualImages:
    def __init__(self):
        self.lock = asyncio.Lock()

    async def run(
        self, config, prompt, owner, store, message_key, now, *, optimize=None, meter=None
    ):
        if config.get("allow_owner", True) is not True:
            raise ImageError("主人手动生图权限已关闭。")
        if self.lock.locked():
            raise ImageError("上一张图还在生成，请等它完成。")
        async with self.lock:
            try:
                request = request_config(config, prompt)
                timeout = number(config, "timeout_seconds", 120, 5, 600)
                limit = number(config, "daily_limit", 5, 0, 100)
            except (ValueError, TypeError, AttributeError, httpx.InvalidURL):
                raise ImageError("请检查生图地址、模型和自定义请求头配置。") from None
            day = datetime.fromtimestamp(now, LOCAL_TZ).date().isoformat()
            quota_key = f"manual_images:{owner}"
            quota = store.get_meta(quota_key) or {}
            keys = quota.get("keys", []) if quota.get("day") == day else []
            if message_key in keys:
                raise ImageError("这条生图指令已经处理过了。")
            if len(keys) >= limit:
                raise ImageError("今天的手动生图额度已用完。")
            if optimize:
                request[2]["prompt"] = await optimize()
                submitted = datetime.fromtimestamp(time.time(), LOCAL_TZ).date().isoformat()
                if submitted != day:
                    day, keys = submitted, []
            store.set_meta(quota_key, {"day": day, "keys": [*keys, message_key]})
            try:
                return await asyncio.wait_for(generate(*request, meter=meter), timeout=timeout)
            except (asyncio.TimeoutError, httpx.TimeoutException):
                raise ImageError("生图请求超时，服务可能已计费，未自动重试。") from None
            except ImageError:
                raise
            except Exception:
                raise ImageError("生图请求或图片解析失败，未自动重试。") from None
