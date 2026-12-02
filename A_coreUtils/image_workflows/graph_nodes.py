"""Executable operations for typed workflow ports. Model weights live for one job."""

import gc
import secrets
from PIL import Image
from collections import Counter
from .graph import CATALOG


class Runtime:
    def __init__(self):
        self.sampler = None

    def model(self, speed):
        from .sampling import QwenSampler

        if self.sampler is not None and self.sampler.speed != speed:
            from comfy import model_management

            self.sampler = None
            model_management.unload_all_models()
            gc.collect()
        if self.sampler is None:
            self.sampler = QwenSampler(speed)
        self.sampler.stages.clear()
        return self.sampler


def generate(runtime, inputs, p):
    from .sampling import opaque
    from .colorize import fit_grid
    import torch

    ref = inputs.get("reference")
    guide = Image.new("RGB", (p["width"], p["height"]))
    if ref is not None:
        ref = fit_grid(opaque(ref), guide.width * guide.height)
    prompt = (
        p["prompt"]
        or "Create a new illustration inspired by the reference image, retaining its visual style and subject."
    )
    with torch.no_grad():
        raw = runtime.model(p["speed"]).draw(
            "generate",
            guide,
            prompt,
            p["negative"],
            p["seed"],
            p["steps"],
            reference=ref,
        )
    return {"image": opaque(raw)}


def denoise(runtime, inputs, p):
    from .runner import enhance_image

    return {"image": enhance_image(inputs["image"], {**p, "edge": int(p["edge"])}, {}, runtime.model)}


def remove_lines(runtime, inputs, p):
    from .runner import generative

    return {"image": generative(inputs["image"], {**p, "edge": int(p["edge"])}, None,
                                "remove_lines", {}, sampler=runtime.model(p["speed"]))}


def upscale(runtime, inputs, p):
    from .enhance import process

    return {"image": process(inputs["image"], 2, 0)}


def cutout(runtime, inputs, p):
    import torch
    from .cutout import fit_grid, upscale_rgba, PROMPT
    from .sampling import opaque

    image = inputs["image"]
    guide = fit_grid(opaque(image), 640000, int(p["edge"]))
    with torch.no_grad():
        raw = runtime.model(p["speed"]).draw(
            "cutout",
            guide,
            PROMPT + " " + p["prompt"],
            p["negative"],
            p["seed"],
            p["steps"],
            reference=guide,
        )
    if raw.mode != "RGBA":
        raise ValueError("模型没有返回透明通道。")
    mask = upscale_rgba(raw, image.size).getchannel("A")
    result = image.convert("RGB")
    result.putalpha(mask)
    return {"image": result, "mask": mask}


def mask(runtime, inputs, p):
    image = inputs["image"]
    mode = p["mode"]
    if mode == "full":
        result = Image.new("L", image.size, 255)
    elif mode == "alpha":
        if "A" not in image.getbands():
            raise ValueError("图像没有透明通道，请连接抠图输出或上传遮罩。")
        result = image.getchannel("A")
    elif mode == "balloon":
        result = inputs.get("frame_mask")
        if result is None:
            from .panel import detect
            from .models import model_file

            result, _ = detect(
                image.convert("RGB"), model_file("balloon"), 0.25
            )
    else:
        raise ValueError("不支持此遮罩来源。")
    return {"mask": result}


def descreen(runtime, inputs, p):
    from .descreen import descreen as remove

    src = inputs["image"]
    area = inputs.get("mask") or Image.new("L", src.size, 255)
    return {"image": remove(src, area, p["pattern"], p["size"], p["strength"])}


def repair(runtime, inputs, p):
    src = inputs["image"]
    area = inputs["mask"]
    if area.size != src.size:
        raise ValueError("选区和待修补图像的尺寸不一致。")
    if not area.getbbox():
        return {"image": src}
    if p["method"] == "local":
        from .effect_lines import fill

        return {"image": fill(src, area, 3)}
    import torch
    from .sampling import opaque, padded
    from .repair import BODY, sampling_size
    from .panel import visible_reference
    from .resolution import limited

    work = limited(sampling_size(src.size), int(p["edge"]))
    guide = opaque(src).resize(work, Image.Resampling.LANCZOS)
    holes = area.resize(work, Image.Resampling.NEAREST)
    with torch.no_grad():
        raw = runtime.model(p["speed"]).draw(
            "inpaint",
            padded(guide),
            BODY + " " + p["prompt"],
            p["negative"],
            p["seed"],
            p["steps"],
            mask=padded(holes),
            reference=padded(visible_reference(guide, holes)),
        )
    restored = opaque(raw.crop((0, 0, *work))).resize(
        src.size, Image.Resampling.LANCZOS
    )
    if "A" in src.getbands():
        restored.putalpha(src.getchannel("A"))
    return {"image": Image.composite(restored, src, area)}


def outpaint(runtime, inputs, p):
    from .outpaint import extend, SIDES
    from .sampling import opaque

    result, *_ = extend(
        opaque(inputs["image"]),
        {k: p[k] for k in SIDES},
        runtime.model(p["speed"]),
        p["prompt"],
        p["negative"],
        p["seed"],
        p["steps"],
        int(p["edge"]),
    )
    return {"image": result}


def colorize(runtime, inputs, p):
    import torch
    from .sampling import opaque
    from .colorize import fit_grid, keep_ink, PROMPT

    src = inputs["image"]
    guide = fit_grid(opaque(src), 720000, int(p["edge"]))
    ref = fit_grid(opaque(inputs["reference"]), 350000, int(p["edge"]))
    with torch.no_grad():
        raw = runtime.model(p["speed"]).draw(
            "color",
            guide,
            PROMPT + " " + p["prompt"],
            p["negative"],
            p["seed"],
            p["steps"],
            reference=guide,
            palette_reference=ref,
        )
    result = keep_ink(src, opaque(raw).resize(src.size, Image.Resampling.LANCZOS))
    if "A" in src.getbands():
        result.putalpha(src.getchannel("A"))
    return {"image": result}


OPERATIONS = {
    fn.__name__: fn
    for fn in (
        generate,
        denoise,
        remove_lines,
        upscale,
        cutout,
        mask,
        descreen,
        repair,
        outpaint,
        colorize,
    )
}


def execute(graph, external, runtime, progress):
    values = external.copy()
    stages = []
    remaining = Counter(
        link for row in graph["nodes"] for link in row["inputs"].values()
    )
    remaining[graph["output"]] += 1
    for row in graph["nodes"]:
        kind = row["type"]
        key = row["id"]
        progress(CATALOG[kind]["label"])
        inputs = {port: values[link] for port, link in row["inputs"].items()}
        if (
            kind == "mask"
            and row["inputs"]["image"] == "source"
            and "frame_mask" in external
        ):
            inputs["frame_mask"] = external["frame_mask"]
        params = row["params"].copy()
        if params.get("seed") == -1:
            params["seed"] = secrets.randbelow(2**32)
        if runtime.sampler:
            runtime.sampler.stages.clear()
        try:
            outputs = OPERATIONS[kind](runtime, inputs, params)
        except Exception as exc:
            raise RuntimeError(f"{key} {CATALOG[kind]['label']}：{exc}") from exc
        stages.append(
            {
                "node": key,
                "type": kind,
                "seed": params.get("seed"),
                "sampling": list(runtime.sampler.stages) if runtime.sampler else [],
            }
        )
        for link in row["inputs"].values():
            remaining[link] -= 1
            if not remaining[link]:
                values.pop(link, None)
        for port, value in outputs.items():
            link = f"{key}.{port}"
            if remaining[link]:
                values[link] = value
        del inputs, outputs
    return values[graph["output"]], stages
