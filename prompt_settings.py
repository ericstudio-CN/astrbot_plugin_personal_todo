"""Owner-managed prompt templates. The single metadata record is replaced atomically."""

from __future__ import annotations

import re
from datetime import datetime

from .domain import LOCAL_TZ
from .manual_image import ImageError

KEY = "prompt_enhancement:v1"
GENERAL = """你是一名专业的 AI 图像生成提示词优化助手。将原始描述转化为准确、具体、连贯的画面提示词。
保留用户明确指定的主体、身份、发型、发色、服装、动作、表情、环境、构图和其他要求。将抽象描述转化为可见的形态、位置、方向和空间关系。
按需补充人体结构、身体比例、关节位置、姿势、重心、摄影机位、景别、拍摄距离、透视、光照和环境。保持人物身份，允许用户改变发型、发色、眼镜、妆容和衣着。自拍、镜面自拍和他拍应符合对应的空间和摄影逻辑。
避免重复、矛盾、无关细节和堆砌画质词。尊重原有风格，按需要决定长度，不做无意义扩写。
仅输出最终优化后的完整绘图提示词，不输出解释、分析、标题、代码块或额外说明。"""
FREE = "优化绘图提示词，保留用户明确指定的内容。仅输出最终提示词。"
SPREAD = "保留原意、氛围、角色身份、明确的动作服饰场景和所有技术标记。只变化未指定的视觉细节，每份独立完整，不得仅换同义词。"
DEFAULTS = dict(
    speed="均衡",
    streaming=False,
    thinking="default",
    target_chars=0,
    receipt=True,
    gpu_rate=0.000553,
    input_rate=-1.0,
    output_rate=-1.0,
    multi=True,
    group_limit=10,
    total_limit=20,
    queue_limit=10,
    default_count=1,
    echo=False,
    transport="auto",
    progress=True,
    variation=True,
    default_spread="关闭",
    spread_temp=0.8,
    spread_system=SPREAD,
    enabled=False,
    provider="",
    backup="",
    temperature=0.5,
    tokens=2048,
    timeout=30,
    failure="original",
    logging=True,
    details=False,
    mode="template",
    default_id="general",
    auto=False,
    auto_mode="default",
    auto_id="",
    role=False,
    scene=False,
)


def timestamp():
    return datetime.now(LOCAL_TZ).isoformat(timespec="microseconds")


def builtin():
    now = timestamp()
    return dict(
        id="general",
        name="通用",
        description="保留主体与风格，优化姿态、空间及构图",
        system=GENERAL,
        enabled=True,
        kind="builtin",
        created=now,
        updated=now,
    )


def read_settings(store):
    saved = store.get_meta(KEY)
    if saved is None:
        saved = dict(revision=0, settings=DEFAULTS.copy(), templates=[builtin()])
        store.set_meta(KEY, saved)
    saved["settings"] = {**DEFAULTS, **saved["settings"]}
    return saved


def validate(data, previous):
    if not isinstance(data, dict) or data.get("revision") != previous["revision"]:
        raise ImageError("设置已在其他页面更新，请保留草稿并刷新后重试。")
    cfg = data["settings"]
    if not isinstance(cfg, dict) or set(cfg) != set(DEFAULTS):
        raise ImageError("配置字段不完整，请刷新页面。")
    for key, value in DEFAULTS.items():
        if key in ("gpu_rate", "input_rate", "output_rate"):
            if type(cfg[key]) not in (int, float) or not (
                cfg[key] == -1 or 0 <= cfg[key] <= 100000
            ):
                raise ImageError("费率必须为非负数或 -1（未知）。")
        elif key in ("temperature", "spread_temp"):
            if type(cfg[key]) not in (int, float) or not 0 <= cfg[key] <= 2:
                raise ImageError("Temperature 应在 0～2 之间。")
        elif (
            type(cfg[key]) is not type(value)
            or isinstance(value, str)
            and len(cfg[key]) > (6000 if key == "spread_system" else 256)
        ):
            raise ImageError("设置类型或长度无效。")
    if (
        cfg["speed"] not in ("经济", "均衡", "极速")
        or cfg["thinking"] not in ("default", "off", "on")
        or not 0 <= cfg["target_chars"] <= 4000
    ):
        raise ImageError("请检查绘图模式、思考设置和目标长度。")
    if (
        not 1 <= cfg["default_count"] <= cfg["group_limit"] <= cfg["total_limit"] <= 20
        or not 1 <= cfg["queue_limit"] <= 50
    ):
        raise ImageError("默认张数 ≤ 单组上限 ≤ 总上限 ≤ 20，队列上限 1～50。")
    if (
        cfg["transport"] not in ("auto", "legacy", "batch")
        or cfg["default_spread"] not in ("关闭", "轻度扩散", "扩散", "强扩散")
        or not cfg["spread_system"].strip()
    ):
        raise ImageError("批量模式或扩散规则无效。")
    if not 1 <= cfg["tokens"] <= 32768 or not 1 <= cfg["timeout"] <= 180:
        raise ImageError("输出上限为 1～32768 Tokens，超时为 1～180 秒。")
    if (
        cfg["mode"] not in ("template", "free")
        or cfg["auto_mode"] not in ("default", "template", "free")
        or cfg["failure"] not in ("original", "stop")
    ):
        raise ImageError("增强模式或回退策略无效。")
    if cfg["provider"] and cfg["backup"] == cfg["provider"]:
        raise ImageError("主模型和备用模型必须不同。")
    if not isinstance(data["templates"], list) or not 1 <= len(data["templates"]) <= 64:
        raise ImageError("请保留 1～64 个模板。")
    old = {t["id"]: t for t in previous["templates"]}
    items, names = {}, set()
    for raw in data["templates"]:
        tid = raw["id"]
        name = raw["name"].strip()
        if not re.fullmatch(r"general|[a-f0-9]{32}", tid) or tid in items:
            raise ImageError("模板 ID 无效或重复。")
        if not re.fullmatch(r"[\w-]{1,40}", name) or name == "自由" or name.casefold() in names:
            raise ImageError(
                "模板名称须唯一，使用 1～40 个中文、字母、数字、下划线或短横线；自由为保留名。"
            )
        names.add(name.casefold())
        if (
            type(raw["enabled"]) is not bool
            or not isinstance(raw["description"], str)
            or len(raw["description"]) > 200
        ):
            raise ImageError("模板状态或描述无效。")
        if not isinstance(raw["system"], str) or not 1 <= len(raw["system"].strip()) <= 24000:
            raise ImageError("系统提示词应为 1～24000 字。")
        now = timestamp()
        prior = old.get(tid, {})
        item = dict(
            id=tid,
            name=name,
            description=raw["description"],
            system=raw["system"],
            enabled=raw["enabled"],
            kind="builtin" if tid == "general" else "custom",
            created=prior.get("created", now),
        )
        item["updated"] = (
            prior["updated"] if all(prior.get(k) == v for k, v in item.items()) else now
        )
        items[tid] = item
    if "general" not in items:
        raise ImageError("内置模板可禁用或恢复，不能删除。")
    for key in ("default_id", "auto_id"):
        if not items.get(cfg[key], {}).get("enabled"):
            if key == "auto_id" and cfg["auto_mode"] != "template":
                cfg[key] = ""
                continue
            raise ImageError("默认或自主绘图正在引用已禁用或删除的模板，请先改选。")
    return dict(revision=previous["revision"] + 1, settings=cfg, templates=list(items.values()))


def choose(data, mode, identifier="", name=""):
    cfg = data["settings"]
    if mode == "default":
        mode, identifier = cfg["mode"], cfg["default_id"]
    if mode == "free" or name == "自由":
        return dict(id="free", name="自由", system=FREE)
    if mode != "template":
        raise ImageError("请选择增强模式。")
    for item in data["templates"]:
        if item["name"].casefold() == name.casefold() if name else item["id"] == identifier:
            if not item["enabled"]:
                raise ImageError("这个模板已禁用，请查看 /提示词模板。")
            return item
    raise ImageError("模板不存在，请查看 /提示词模板。")


def command(text):
    parts = text.strip().split(maxsplit=1)
    if not parts:
        return None
    verb = parts[0]
    body = parts[1] if len(parts) > 1 else ""
    if verb == "/画图" and body == "帮助":
        return "help", "", ""
    if verb == "/提示词模板":
        return "list", "", ""
    if verb not in ("/增强画图", "/补充提示词"):
        return None
    match = re.match(r"^@([\w-]{1,40})(?:\s+|$)", body)
    name = match[1] if match else ""
    return ("draw" if verb == "/增强画图" else "text", name, body[match.end() :] if match else body)


def instructions(data, image, listing=False):
    cfg = data["settings"]
    current = choose(data, "default")
    if listing:
        lines = ["可用模板（仅主人）"]
        for item in [
            *data["templates"],
            dict(name="自由", id="free", enabled=True, description="不指定风格"),
        ]:
            if item["enabled"]:
                flag = " · 默认" if item["id"] == current["id"] else ""
                lines.append(f"@{item['name']}{flag}　{item['description']}")
        lines.append(f"示例：/补充提示词 @{current['name']} 雨后街道")
    else:
        aliases = image.get("commands", ["/画图", "/自拍"])
        lines = [
            "绘图帮助",
            "Modal v0.5：经济等全部，均衡首份启动，极速同步预加载。等词 30 秒自动释放，来词后续跑。",
            f"/绘图模式 经济 / 均衡 / 极速（当前{cfg['speed']}，分别允许 1/2/3 路增强）",
            "/绘图费用 开启 或 关闭　按设置的单价估算 LLM 和 GPU 费用",
            "原图指令：" + "、".join(aliases),
            f"{aliases[0]} 内容　原样绘图，例如 {aliases[0]} 雨后街道"
            if aliases
            else "未设置原图指令。",
            "/增强画图 内容　按默认设置绘图",
            "/增强画图 @模板名 内容　指定模板绘图",
            "/增强画图 @自由 内容　自由优化后绘图",
            "/补充提示词 内容　只返回优化文本",
            "/补充提示词 @模板名 内容　按指定模板优化",
            "/补充提示词 @自由 内容　自由优化",
            "/提示词模板　查看可用模板",
            "/画图 帮助　查看说明",
            f"连续绘图{'开启' if cfg['multi'] else '关闭'} · 每组最多{cfg['group_limit']}张，合计{cfg['total_limit']}张，按张扣额度",
            "/画图 3 雨景　同词多图，/自拍 也可用",
            "/增强画图 5 @通用 扩散 雨景 提示词返回 增强画图 2 星空",
            "可换行分组。返回提示词 / 提示词返回 只回本组，加「全部」回所有组。控制词需用空白分隔，正文可加双引号。",
            "/补充提示词 3 标准扩散 雨景　仅返回文本。轻度扩散 / 标准扩散（也可写扩散） / 强扩散 / 不扩散"
            if cfg["variation"]
            else "扩散已关闭",
            "/绘图进度 /绘图队列 /取消绘图 [任务编号] /清空绘图队列 /恢复绘图（新版 Modal 取图）",
            f"示例：/增强画图 @{current['name']} 黑色高马尾，躺在床上自拍",
        ]
    if not image.get("enabled"):
        lines.append("手动生图已关闭。")
    if not cfg["enabled"]:
        lines.append("增强已关闭，请在插件视图「提示词增强」开启。")
    return "\n".join(lines)
