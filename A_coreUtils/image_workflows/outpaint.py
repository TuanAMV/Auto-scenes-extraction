"""Extend any combination of canvas edges with the local Qwen Image 2.1 outpaint LoRA."""

import argparse
import json
import math
from pathlib import Path
import sys
import time

from PIL import Image, ImageChops, ImageOps

from . import COMFYUI_DIR
from .resolution import EDGE_LIMITS, limited

SIDES = ("top", "bottom", "left", "right")
SCENE_PROMPT = (
    "Outpaint the image: replace the solid gray areas with a seamless continuation "
    "of the scene, keeping the existing picture unchanged. Continue what meets each "
    "edge, including the background, perspective lines, lighting, colors and texture. "
    "Connect adjacent edges naturally through the corners. Where a subject crosses "
    "the frame, follow its existing scale and silhouette."
)


def layout(size, percent):
    if any(type(percent[s]) is not int or not 0 <= percent[s] <= 100 for s in SIDES):
        raise ValueError("每边可填 0 到 100 的整数百分比。")
    if not any(percent.values()):
        raise ValueError("至少选择一个扩图方向。")
    w, h = size
    pad = {
        s: (max(1, (n * percent[s] + 50) // 100) if percent[s] else 0)
        for s, n in zip(SIDES, (h, h, w, w))
    }
    output = (w + pad["left"] + pad["right"], h + pad["top"] + pad["bottom"])
    if output[0] * output[1] > 24_000_000:
        raise ValueError("扩图结果超过 2400 万像素，请缩小输入或扩图比例。")
    return pad, output


def extend(
    source, percent, sampler, prompt, negative, seed, steps, max_edge, dest=None
):
    from .sampling import opaque, padded
    import torch

    pad, size = layout(source.size, percent)
    origin = (pad["left"], pad["top"])
    guide = Image.new("RGB", size, (128, 128, 128))
    guide.paste(source, origin)
    # Bound GPU work independently of export resolution and keep the source aspect ratio.
    scale = min(math.sqrt(768_000 / (size[0] * size[1])), 1792 / max(size), 3)
    work = limited(tuple(max(1, round(n * scale)) for n in size), max_edge)
    condition = padded(guide.resize(work, Image.Resampling.LANCZOS))
    if dest:
        condition.save(dest / "outpaint_reference.png")
        mask = Image.new("L", size, 255)
        mask.paste(0, (*origin, origin[0] + source.width, origin[1] + source.height))
        mask.save(dest / "edit_mask.png")
    prompt = " ".join(filter(None, (SCENE_PROMPT, prompt)))
    with torch.no_grad():
        raw = sampler.draw(
            "outpaint",
            condition,
            prompt,
            negative,
            seed,
            steps,
            reference=condition,
        )
        raw = raw.crop((0, 0, *work))
        if dest:
            raw.save(dest / "raw_outpaint.png")
        final = opaque(raw).resize(size, Image.Resampling.LANCZOS)
        r, g, b = source.split()
        mono = not (
            ImageChops.difference(r, g).getbbox()
            or ImageChops.difference(r, b).getbbox()
        )
        if mono:
            final = final.convert("L").convert("RGB")
        final.paste(source, origin)
        if dest:
            final.save(dest / "completed.png")
            source.save(dest / "source.png")
    return final, pad, origin, mono, condition.size, prompt


def generate(args, percent):
    from .sampling import QwenSampler
    import torch

    start = time.perf_counter()
    with Image.open(args.image) as opened:
        source = ImageOps.exif_transpose(opened).convert("RGB")
    dest = args.output
    dest.mkdir(parents=True, exist_ok=True)
    torch.cuda.reset_peak_memory_stats()
    sampler = QwenSampler(args.speed)
    final, pad, origin, mono, condition_size, prompt = extend(
        source,
        percent,
        sampler,
        " ".join(filter(None, (args.positive.strip(), args.scene_prompt.strip()))),
        args.negative.strip(),
        args.seed,
        getattr(args, "steps", 25),
        args.max_edge,
        dest,
    )
    size = final.size
    meta = dict(
        task="scene",
        workflow="split",
        speed=args.speed,
        seed=args.seed,
        input_size=source.size,
        output_size=size,
        edge_percent=percent,
        padding_pixels=pad,
        source_offset=origin,
        scene_prompt=args.scene_prompt,
        positive=args.positive,
        negative=args.negative,
        monochrome_export=mono,
        max_edge=args.max_edge,
        inference_size=condition_size,
        reference_image=True,
        stages=sampler.stages,
        performance=dict(
            gpu=torch.cuda.get_device_name(),
            pipeline_seconds=round(time.perf_counter() - start, 3),
            torch_peak_allocated_mib=round(
                torch.cuda.max_memory_allocated() / 2**20, 1
            ),
        ),
    )
    (dest / "run.json").write_text(
        json.dumps(meta, indent=2, ensure_ascii=False), encoding="utf8"
    )
    print(meta["performance"], flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("image", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    for side in SIDES:
        parser.add_argument(
            "--" + side, type=int, default=0, help="Percent of original axis length"
        )
    parser.add_argument("--positive", default="")
    parser.add_argument("--negative", default="")
    parser.add_argument("--scene-prompt", default="")
    parser.add_argument(
        "--speed", choices=("turbo8", "standard", "pruna6"), default="turbo8"
    )
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--steps", type=int, default=25)
    parser.add_argument("--max-edge", type=int, choices=EDGE_LIMITS, default=0)
    args = parser.parse_args()
    if args.negative.strip() and args.speed != "standard":
        parser.error("负面提示词需要标准模式。")
    sys.path.insert(0, str(COMFYUI_DIR))
    generate(args, {side: getattr(args, side) for side in SIDES})
