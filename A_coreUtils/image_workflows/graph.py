"""Typed image workflow nodes shared by the Studio editor and batch runner."""

from graphlib import TopologicalSorter, CycleError
import math
import re


def select(label, values):
    return {"label": label, "choices": values, "default": next(iter(values))}


def number(label, value, low, high, step=1):
    return {"label": label, "default": value, "min": low, "max": high, "step": step}


def text(label):
    return {"label": label, "default": ""}


def node(label, inputs, params=None, outputs=("image",)):
    return dict(label=label, inputs=inputs, params=params or {}, outputs=outputs)


SPEED = select(
    "采样模式", {"turbo8": "Turbo · 8 步", "pruna6": "Pruna · 6 步", "standard": "标准"}
)
SEED = number("种子（−1 随机）", 42, -1, 4294967295)
MODEL = dict(
    speed=SPEED,
    seed=SEED,
    steps=number("标准模式步数", 30, 1, 60),
    prompt=text("提示词"),
    negative=text("负面提示词（标准模式）"),
)
EDGES = select("推理长边", {"896": "896 px", "640": "640 px", "1280": "1280 px"})
IN = {"image": "image"}
CATALOG = {
    "generate": node(
        "Qwen 自由生图",
        {"reference": "image?"},
        {
            **MODEL,
            "width": number("画布宽度", 768, 256, 1536, 32),
            "height": number("画布高度", 768, 256, 1536, 32),
        },
    ),
    "denoise": node(
        "降噪与放大",
        IN,
        dict(
            **MODEL,
            method=select("降噪方式", {"profile": "平坦区采样（自动）",
                                    "qwen": "Qwen 2.1 直接降噪", "restore": "Qwen 2.1 + Restore LoRA",
                                    "none": "关闭降噪"}),
            scale=select("输出大小", {"1": "原尺寸", "2": "Real-ESRGAN 动画 2×"}),
            strength=number("强度", 0.75, 0, 1, 0.05),
            chroma=number("色度强度倍数", 1, 0, 2, 0.1),
            lora_weight=number("Restore LoRA 权重", 1, 0, 1.5, 0.05),
            edge=EDGES,
        ),
    ),
    "upscale": node("动画超分 2×", IN),
    "remove_lines": node("Qwen 去线去字（人物优先）", IN, {**MODEL, "edge": EDGES}),
    "cutout": node("主体抠图", IN, {**MODEL, "edge": EDGES}, ("image", "mask")),
    "mask": node(
        "提取遮罩",
        IN,
        dict(
            mode=select(
                "来源",
                {
                    "balloon": "Frame 气泡遮罩 / 自动识别",
                    "alpha": "图像透明度",
                    "full": "整张图",
                },
            )
        ),
        ("mask",),
    ),
    "descreen": node(
        "去半调网点",
        {"image": "image", "mask": "mask?"},
        dict(
            pattern=select(
                "网型", {"periodic": "规则网点 / 斜排线网", "grain": "砂目 / 颗粒"}
            ),
            size=select("尺度", {"medium": "中", "fine": "细", "coarse": "粗"}),
            strength=number("去网强度", 0.95, 0, 1, 0.05),
        ),
    ),
    "repair": node(
        "遮罩修补",
        {"image": "image", "mask": "mask"},
        {
            **MODEL,
            "method": select(
                "补画方式", {"qwen": "Qwen 遮罩补画", "local": "邻近像素修补"}
            ),
            "edge": EDGES,
        },
    ),
    "outpaint": node(
        "四向扩图",
        IN,
        {
            **MODEL,
            "edge": EDGES,
            **{
                k: number(s + "边（%）", 20 if k == "top" else 0, 0, 100)
                for k, s in zip(("left", "right", "top", "bottom"), "左右上下")
            },
        },
    ),
    "colorize": node(
        "参考图上色", {"image": "image", "reference": "image"}, {**MODEL, "edge": EDGES}
    ),
}
EXTERNAL = {"source": "image", "reference": "image", "mask": "mask"}


def compile_graph(raw, *, template=False):
    if (
        not isinstance(raw, dict)
        or not isinstance(raw.get("nodes"), list)
        or not raw["nodes"]
    ):
        raise ValueError("请先添加处理节点。")
    nodes = {}
    ports = EXTERNAL.copy()
    deps = {}
    for row in raw["nodes"]:
        if not isinstance(row, dict):
            raise ValueError("节点格式无效。")
        key = row.get("id")
        kind = row.get("type")
        if (
            not isinstance(key, str)
            or not re.fullmatch(r"n[0-9]{1,10}", key)
            or key in nodes
            or not isinstance(kind, str)
            or kind not in CATALOG
        ):
            raise ValueError("节点编号或类型无效。")
        spec = CATALOG[kind]
        supplied = row.get("params", {})
        links = row.get("inputs", {})
        if (
            not isinstance(supplied, dict)
            or not isinstance(links, dict)
            or set(links) - spec["inputs"].keys()
            or set(supplied) - spec["params"].keys()
        ):
            raise ValueError("节点包含未知的输入或参数。")
        params = {}
        for name, field in spec["params"].items():
            val = supplied.get(name, field["default"])
            if "choices" in field:
                valid = isinstance(val, str) and val in field["choices"]
            elif "min" in field:
                valid = (
                    type(val) in (int, float)
                    and math.isfinite(val)
                    and field["min"] <= val <= field["max"]
                    and (field["step"] < 1 or (val - field["min"]) % field["step"] == 0)
                )
                if valid and field["step"] >= 1:
                    val = int(val)
            else:
                valid = isinstance(val, str) and len(val) <= 1200
                if valid:
                    val = val.strip()
            if not valid:
                raise ValueError(f"{spec['label']}的{field['label']}无效。")
            params[name] = val
        if params.get("negative") and params.get("speed") != "standard":
            raise ValueError("负面提示词需要标准采样模式。")
        if not template and kind == "generate" and not params["prompt"] and not links.get("reference"):
            raise ValueError("自由生图需要提示词或参考图。")
        if not template and kind == "denoise" and params["method"] == "none" and params["scale"] == "1":
            raise ValueError("关闭降噪时请选择 2× 放大。")
        if kind == "generate" and params["width"] * params["height"] > 1536 * 1024:
            raise ValueError("生图画布最多支持 1536 × 1024 像素的面积。")
        if kind == "outpaint" and not any(
            params[k] for k in ("left", "right", "top", "bottom")
        ):
            raise ValueError("扩图至少选择一个方向。")
        nodes[key] = dict(id=key, type=kind, params=params, inputs={})
        for port in spec["outputs"]:
            ports[f"{key}.{port}"] = port
    external = set()
    for original in raw["nodes"]:
        key = original["id"]
        row = nodes[key]
        deps[key] = set()
        for name, typ in CATALOG[row["type"]]["inputs"].items():
            link = original.get("inputs", {}).get(name)
            if not link and (template or typ.endswith("?")):
                continue
            if not isinstance(link, str) or ports.get(link) != typ.rstrip("?"):
                raise ValueError(
                    f"{CATALOG[row['type']]['label']} 的 {name} 需要连接{'遮罩' if typ.startswith('mask') else '图像'}。"
                )
            row["inputs"][name] = link
            if link in EXTERNAL:
                external.add(link)
            else:
                deps[key].add(link.split(".")[0])
    output = raw.get("output")
    if not isinstance(output, str) or "." not in output or output not in ports:
        raise ValueError("请选择一个节点的输出。")
    try:
        order = list(TopologicalSorter(deps).static_order())
    except CycleError as exc:
        raise ValueError("节点之间形成循环，请调整连接。") from exc
    needed = {output.split(".")[0]}
    for key in reversed(order):
        if key in needed:
            needed.update(deps[key])
    if not template and len(needed) != len(nodes):
        raise ValueError("有节点没有连接到最终输出，请连接或移除它。")
    return {"nodes": [nodes[k] for k in order], "output": output}, external
