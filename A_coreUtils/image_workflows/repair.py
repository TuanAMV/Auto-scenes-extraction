"""Local Qwen Image 2.1 Base INT8 with Fun ControlNet Union mask conditioning."""

import argparse
import json
import logging
from pathlib import Path
import sys
import time
from PIL import Image, ImageChops, ImageOps
from . import COMFYUI_DIR
from .panel import (
    DEMO,
    MODELS,
    detect,
    panel_box,
    top_rule,
    visible_reference,
    paper_patches,
)
from .models import FILES, base_files, model_file, REV, OUTPAINT_REV
from . import inpaint_cache as cache
from .resolution import EDGE_LIMITS, limited

BODY = (
    "Restore the underlying illustration in the selected area of this manga panel. "
    "Follow the lines entering the selection from its edges. Continue the nearest visible surfaces, "
    "their proportions, overlap and texture. Where there is empty background, leave it empty. "
    "Match the surrounding line weight, paper and shading. The restored area is free of lettering and balloons."
)
TRIGGER = (
    "Outpaint the image: replace the solid gray areas with a seamless continuation of the scene, "
    "keeping the existing picture unchanged."
)
HAIR = (
    "Extend this manga panel above its cropped upper edge. Where the edge cuts through a head, "
    "continue its visible silhouette using the face scale and head tilt. Follow the existing hair length, "
    "direction and line texture. Continue the surrounding background and leave room above the silhouette."
)


def sampling_size(size):
    """Give small scans enough latent tokens, keeping source coordinates for compositing."""
    w, h = size
    scale = min(3.0, max(1.0, (640_000 / (w * h)) ** 0.5))
    return round(w * scale), round(h * scale)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("image", type=Path, nargs="?", default=DEMO)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--mask", type=Path)
    p.add_argument("--task", choices=["both", "clean", "head"], default="both")
    p.add_argument("--crown-ratio", type=float, default=0.32)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--max-edge", type=int, choices=EDGE_LIMITS, default=0)
    p.add_argument("--steps", type=int, default=40)
    p.add_argument("--positive", default="")
    p.add_argument("--negative", default="")
    p.add_argument("--character", default="")
    p.add_argument("--outfit", default="")
    p.add_argument("--full-bleed", action="store_true")
    p.add_argument("--workflow", choices=["split", "joint"], default="split")
    p.add_argument(
        "--speed", choices=["standard", "turbo8", "pruna6"], default="standard"
    )
    refs = p.add_mutually_exclusive_group()
    refs.add_argument(
        "--reference",
        action="store_true",
        help="Encode the unmodified original as an extra reference in the Fun stage",
    )
    refs.add_argument(
        "--visible-reference",
        action="store_true",
        help="Hide lettering before encoding the extra reference",
    )
    p.add_argument(
        "--head-prompt",
        default="",
        help="Extra hair-only direction for split outpainting",
    )
    p.add_argument(
        "--body-prompt", default="", help="Extra direction for the masked interior"
    )
    p.add_argument(
        "--cache-inpaint",
        type=Path,
        help="Reuse identical inpaint conditioning when adjusting the extension",
    )
    p.add_argument(
        "--outpaint-kv",
        choices=["auto", "int8", "off"],
        default="auto",
        help="Prefix KV cache on the dedicated outpaint stage",
    )
    a = p.parse_args()
    if not 0 < a.crown_ratio <= 1 or a.steps < 1:
        p.error("Invalid ratio or steps")
    if a.speed != "standard" and a.negative.strip():
        p.error("Distilled profiles use CFG 1. Clear --negative or use standard.")
    start = time.perf_counter()
    dest = a.output
    dest.mkdir(parents=True, exist_ok=True)
    src = ImageOps.exif_transpose(Image.open(a.image)).convert("RGB")
    box = (0, 0, *src.size) if a.full_bleed else panel_box(src)
    panel = src.crop(box)
    rule = (
        top_rule(panel)
        if a.workflow == "split" and a.task != "clean"
        else Image.new("L", panel.size)
    )
    rule_box = rule.getbbox()
    x, y, r, b = box
    top = (
        max(32, round(panel.width * (a.crown_ratio + 0.045)))
        if a.task != "clean"
        else 0
    )
    roi = Image.new("L", panel.size)
    if a.task != "head":
        mask = (
            Image.open(a.mask).convert("L")
            if a.mask
            else detect(src, model_file("balloon"), 0.25)[0]
        )
        if mask.size != src.size:
            raise ValueError("Mask must match the input scan")
        roi = mask.crop(box).point(lambda v: 255 if v >= 128 else 0)
        if not roi.getbbox():
            raise ValueError("Select an area inside the panel or use --full-bleed")
        mask = Image.new("L", src.size)
        mask.paste(roi, box[:2])
        mask.save(dest / "balloon_mask.png")
    canvas = Image.new("RGB", (panel.width, panel.height + top), "white")
    canvas.paste(panel, (0, top))
    target = Image.new("L", canvas.size, 255)
    target.paste(roi, (0, top))
    target.save(dest / "edit_mask.png")
    if not target.getbbox():
        raise ValueError("Select an area to repair")
    paths = base_files()
    if any(not f.is_file() for f in paths):
        raise FileNotFoundError(
            "Run python -m A_coreUtils.image_workflows.install_qwen first"
        )
    sys.path.insert(0, str(COMFYUI_DIR))
    import torch
    from .sampling import QwenSampler, padded, opaque

    logging.basicConfig(level=logging.INFO)
    cache_file = hit = None
    body_prompt = " ".join(
        filter(None, [BODY, a.positive, a.character, a.outfit, a.body_prompt])
    )
    reference = (
        visible_reference(panel, roi)
        if a.visible_reference
        else panel
        if a.reference
        else None
    )
    ref_mode = "visible" if a.visible_reference else "original" if a.reference else None
    ref_resolution = 640
    if reference is not None and a.max_edge:
        ref_scale = min(
            (640**2 / (reference.width * reference.height)) ** 0.5,
            a.max_edge / max(reference.size),
        )
        reference = reference.resize(
            tuple(max(1, round(v * ref_scale)) for v in reference.size),
            Image.Resampling.LANCZOS,
        )
        ref_resolution = 0
    patches = (
        paper_patches(panel, roi) if a.workflow == "split" and roi.getbbox() else []
    )
    if a.cache_inpaint and a.workflow == "split" and a.task != "head":
        cache_file = cache.cache_path(
            a.cache_inpaint,
            panel,
            roi,
            body_prompt,
            a.negative,
            a.speed,
            a.seed,
            a.steps,
            ref_mode,
            a.max_edge,
        )
        hit = cache.read(cache_file)
    with torch.no_grad():
        sampler = None if hit and not top else QwenSampler(a.speed)
        stages = sampler.stages if sampler else []
        clean = src.copy()
        if a.workflow == "joint":
            work_size = limited(canvas.size, a.max_edge)
            size = tuple(((n + 31) // 32) * 32 for n in work_size)
            guide = Image.new("RGB", size, "white")
            guide.paste(canvas.resize(work_size, Image.Resampling.LANCZOS))
            edit = Image.new("L", size, 255)
            edit.paste(target.resize(work_size, Image.Resampling.NEAREST))
            instructions = [
                "A single black-and-white printed manga panel. Keep the visible pose, expression, clothes and hatching."
            ]
            if a.task != "head":
                instructions.append(
                    "Continue the clothing seams, pattern and background through the covered areas. The finished illustration is free of speech bubbles and lettering."
                )
            if top:
                instructions.append(
                    "Complete the upper part of the hair above the cut. The same hair parts and fine strands follow the scalp, with a narrow clear paper margin above the head."
                )
            prompt = " ".join(
                filter(
                    None,
                    [
                        *instructions,
                        a.positive,
                        a.character,
                        a.outfit,
                        a.body_prompt if a.task != "head" else "",
                        a.head_prompt if top else "",
                    ],
                )
            )
            raw = sampler.draw(
                "joint",
                guide,
                prompt,
                a.negative,
                a.seed,
                a.steps,
                edit,
                reference,
                ref_resolution,
            )
            raw = raw.crop((0, 0, *work_size)).resize(
                canvas.size, Image.Resampling.LANCZOS
            )
            raw.save(dest / "raw_panel.png")
            rgb = opaque(raw)
            if a.task != "head":
                clean.paste(
                    rgb.crop((0, top, panel.width, top + panel.height)), (x, y), roi
                )
            cap = rgb.crop((0, 0, panel.width, top)) if top else None
        else:
            if a.task != "head" and roi.getbbox():
                work_size = limited(sampling_size(panel.size), a.max_edge)
                if hit:
                    raw, stage = hit
                    stages.append(
                        dict(
                            stage,
                            cached=True,
                            original_steps=stage["steps"],
                            steps=0,
                            sample_seconds=0.0,
                            stage_seconds=0.0,
                        )
                    )
                else:
                    raw = sampler.draw(
                        "inpaint",
                        padded(panel.resize(work_size, Image.Resampling.LANCZOS)),
                        body_prompt,
                        a.negative,
                        a.seed,
                        a.steps,
                        padded(roi.resize(work_size, Image.Resampling.NEAREST)),
                        reference,
                        ref_resolution,
                    )
                    if cache_file is not None:
                        cache.write(cache_file, raw, stages[-1])
                raw = raw.crop((0, 0, *work_size)).resize(
                    panel.size, Image.Resampling.LANCZOS
                )
                raw.save(dest / "raw_inpaint.png")
                clean.paste(opaque(raw), (x, y), roi)
                for alpha, color in patches:
                    clean.paste(Image.new("RGB", panel.size, color), (x, y), alpha)
            if top:
                guide = Image.new("RGB", canvas.size, (128, 128, 128))
                guide.paste(clean.crop(box), (0, top))
                if rule_box:
                    depth = rule_box[3]
                    guide.paste((128, 128, 128), (0, top, panel.width, top + depth))
                work_size = limited(sampling_size(canvas.size), a.max_edge)
                guide = padded(guide.resize(work_size, Image.Resampling.LANCZOS))
                guide.save(dest / "outpaint_reference.png")
                prompt = " ".join(
                    filter(
                        None, [TRIGGER, HAIR, a.positive, a.character, a.head_prompt]
                    )
                )
                raw = sampler.draw(
                    "outpaint",
                    guide,
                    prompt,
                    a.negative,
                    a.seed,
                    a.steps,
                    reference=guide,
                    kv=a.outpaint_kv,
                )
                raw = raw.crop((0, 0, *work_size)).resize(
                    canvas.size, Image.Resampling.LANCZOS
                )
                raw.save(dest / "raw_outpaint.png")
                cap = opaque(raw).crop((0, 0, panel.width, top))
                if rule_box:
                    # Also cover any newly generated stroke in the speech mask touching the rule.
                    seam_mask = ImageChops.lighter(
                        rule.crop((0, 0, panel.width, depth)),
                        roi.crop((0, 0, panel.width, depth)),
                    )
                    seam = opaque(raw).crop((0, top, panel.width, top + depth))
        red, green, blue = src.split()
        monochrome = (
            ImageChops.difference(red, green).getbbox() is None
            and ImageChops.difference(red, blue).getbbox() is None
        )
        if monochrome:
            clean = clean.convert("L").convert("RGB")
            if top:
                cap = cap.convert("L").convert("RGB")
        if a.task != "head":
            clean.save(dest / "clean.png")
        if top:
            final = Image.new("RGB", (src.width, src.height + top), "white")
            final.paste(clean, (0, top))
            final.paste(cap, (x, y))
            if rule_box:
                if monochrome:
                    seam = seam.convert("L").convert("RGB")
                final.paste(seam, (x, y + top), seam_mask)
            final.save(dest / "completed.png")
            topmask = Image.new("L", final.size)
            topmask.paste(255, (x, y, r, y + top))
            if rule_box:
                topmask.paste(seam_mask, (x, y + top))
            topmask.save(dest / "top_mask.png")
    torch.cuda.synchronize()
    perf = dict(
        gpu=torch.cuda.get_device_name(),
        pipeline_seconds=round(time.perf_counter() - start, 3),
        torch_peak_allocated_mib=round(torch.cuda.max_memory_allocated() / 2**20, 1),
        torch_peak_reserved_mib=round(torch.cuda.max_memory_reserved() / 2**20, 1),
    )
    meta = dict(
        task=a.task,
        engine="qwen21_fun",
        image=str(a.image.resolve()),
        panel_box=box,
        input_size=src.size,
        max_edge=a.max_edge,
        output_size=[src.width, src.height + top],
        crown_ratio=a.crown_ratio,
        top_pixels=top,
        relocated_rule_depth=rule_box[3] if rule_box else 0,
        flat_paper_regions=len(patches),
        monochrome_export=monochrome,
        seed=a.seed,
        workflow=a.workflow,
        speed=a.speed,
        stages=stages,
        reference_image=ref_mode is not None,
        inpaint_reference_mode=ref_mode,
        checkpoint_revision=REV,
        weights=FILES,
        outpaint_revision=OUTPAINT_REV if a.workflow == "split" and top else None,
        positive=a.positive,
        negative=a.negative,
        performance=perf,
    )
    (dest / "run.json").write_text(
        json.dumps(meta, indent=2, ensure_ascii=False), encoding="utf8"
    )
    print(perf, flush=True)


if __name__ == "__main__":
    main()
