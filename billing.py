"""Per-task estimates. Only use reported usage and worker timing."""

import math


def meter(cfg):
    return dict(
        mode=cfg["speed"],
        receipt=cfg["receipt"],
        gpu_rate=cfg["gpu_rate"],
        input_rate=cfg["input_rate"],
        output_rate=cfg["output_rate"],
        calls=0,
        inputs=0,
        outputs=0,
        unknown=False,
        seconds=0.0,
        measured=0,
    )


def usage(m, result):
    m["calls"] += 1
    if result.get("attempts") or not result["success"]:
        m["unknown"] = True
    for key, token in (("inputs", "input_tokens"), ("outputs", "output_tokens")):
        count = result.get(token)
        if type(count) is not int or count < 0:
            m["unknown"] = True
        else:
            m[key] += count


def worker(m, seconds, images=1):
    if type(seconds) in (int, float) and math.isfinite(seconds) and 0 < seconds <= 86400:
        m["seconds"] += seconds
        m["measured"] += images


def summary(m, count):
    if not m or not m["receipt"]:
        return ""
    parts = [f"本次 {count} 张 · {m['mode']} · 估算（USD）"]
    llm = gpu = None
    if not m["calls"]:
        llm = 0
        parts.append("LLM 未调用")
    elif m["unknown"]:
        parts.append("LLM 用量不完整，费用未知")
    else:
        info = f"LLM 输入 {m['inputs']} / 输出 {m['outputs']} tokens"
        if min(m["input_rate"], m["output_rate"]) >= 0:
            llm = (m["inputs"] * m["input_rate"] + m["outputs"] * m["output_rate"]) / 1e6
            info += f" · ${llm:.6f}"
        else:
            info += " · 未设单价"
        parts.append(info)
    if m["measured"] == count and m["gpu_rate"] >= 0:
        gpu = m["seconds"] * m["gpu_rate"]
        parts.append(f"GPU {m['seconds']:.2f}s · ${gpu:.6f}")
    else:
        parts.append("GPU 缺少运行计时或单价")
    if gpu is not None and llm is not None:
        parts.append(f"合计约 ${gpu + llm:.6f}")
    else:
        parts.append("数据不全，未合计")
    return "\n".join(parts)
