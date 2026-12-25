# ruff: noqa: N999
"""Ming Image 0.2 Design Layer settings."""

from .parts import role_plan

DEFAULTS = {"resolution": 512, "layers": 4, "seed": 42, "plan": ""}


def settings(data):
    if not isinstance(data, dict) or data.keys() - DEFAULTS.keys():
        raise ValueError("分层参数无效，请刷新页面后重试。")
    opts = DEFAULTS | data
    if any(type(opts[k]) is not int for k in ("resolution", "layers", "seed")):
        raise ValueError("分辨率、层数和种子必须为整数。")
    if opts["resolution"] not in (512, 1024):
        raise ValueError("请选择 512 或 1024 分辨率档。")
    if not 2 <= opts["layers"] <= 12 or not 0 <= opts["seed"] < 2**32:
        raise ValueError("层数应为 2–12，种子应为 0–4294967295。")
    if not isinstance(opts["plan"], str) or len(opts["plan"]) > 3200:
        raise ValueError("请将图层描述控制在 3200 字以内。")
    lines = [s.strip() for s in opts["plan"].splitlines() if s.strip()]
    if lines and len(lines) != opts["layers"]:
        raise ValueError(
            f"请按从前到后的顺序填写 {opts['layers']} 行图层描述，或全部留空。"
        )
    role_plan(lines)
    opts["plan"] = "\n".join(lines)
    return opts


def layer_request(data):
    opts = settings(data)
    layers = opts["layers"]
    prompt = f"Decompose this image into {layers} layers"
    if opts["plan"]:
        prompt += f" with the following specifications:\nNumber of layers: {layers}"
        lines = opts["plan"].splitlines()
        if roles := role_plan(lines):
            lines = [text for _, text in roles]
        for i, line in enumerate(lines, 1):
            prompt += f"\nLayer {i}: {line}"
    else:
        prompt += "."
    return {
        "kind": "layer",
        "size": opts["resolution"],
        "seed": opts["seed"],
        "layers": layers,
        "prompt": prompt,
    }
