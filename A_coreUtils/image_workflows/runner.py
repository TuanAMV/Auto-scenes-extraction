"""Execute one Studio image graph in the isolated Qwen interpreter."""

import json
import sys
import time
from pathlib import Path

from PIL import Image, ImageChops
from . import COMFYUI_DIR

DENOISE = (
    "Remove sensor noise and JPEG artifacts from image 1. Preserve the original "
    "linework, halftone dots, facial features, grain of the artwork, geometry, "
    "color palette and lighting. Do not redraw details or add texture."
)
DIRECT_LINES = (
    "Edit image 1 in place. Remove manga motion effects: repeated parallel speed "
    "streaks and radiating emphasis rays. Identify them from the scene. Erase these "
    "marks completely and continue the underlying paper, screentone or drawing across "
    "each removed stroke. Erase printed dialogue, captions and sound-effect lettering as well. "
    "Leave cleaned speech balloons blank. Where letters cross a figure, continue the person's "
    "contours, clothing and shading underneath. Do not invent replacement lettering. "
    "The priority is to keep every person exactly as drawn: "
    "same identity, facial proportions, expression, gaze, hairstyle, pose, anatomy, "
    "fingers, clothing and silhouette. Keep their ink contours and ordinary shading "
    "even where thin strokes resemble motion lines. Preserve the original framing and drawing style."
)


def generative(image, options, folder, task, report, sampler=None):
    import torch
    from .sampling import QwenSampler, opaque, with_lora
    from .models import model_file
    from .colorize import fit_grid, keep_ink, PROMPT

    guide = fit_grid(image.convert("RGB"), 720000, options["edge"])
    sampler = sampler or QwenSampler(options["speed"])
    if task == "denoise" and options["method"] == "restore" and options["lora_weight"] > 0:
        # A graph can reuse this sampler for later nodes without the restoration adapter.
        from copy import copy
        sampler = copy(sampler)
        sampler.adapters = list(sampler.adapters)
        sampler.model, adapter = with_lora(
            sampler.model, model_file("restore"), options["lora_weight"]
        )
        sampler.adapters.append(adapter)
    reference = None
    if task == "color":
        with Image.open(folder / "reference.png") as ref:
            reference = fit_grid(ref.convert("RGB"), 350000, options["edge"])
    prompt = {"color": PROMPT, "denoise": DENOISE, "remove_lines": DIRECT_LINES}[task] + " " + options["prompt"]
    # Comfy mutates and offloads model parameters between batch inputs. Inference
    # tensors do not carry the version counters required by those operations.
    with torch.no_grad():
        raw = sampler.draw(
            task,
            guide,
            prompt,
            options["negative"],
            options["seed"],
            options["steps"],
            reference=guide,
            palette_reference=reference,
        )
    color = opaque(raw).resize(image.size, Image.Resampling.BICUBIC)
    if task == "color":
        color = keep_ink(image, color)
    elif task == "denoise":
        color = Image.blend(image.convert("RGB"), color, options["strength"])
    elif task == "remove_lines":
        red, green, blue = image.convert("RGB").split()
        if not ImageChops.difference(red, green).getbbox() and not ImageChops.difference(red, blue).getbbox():
            color = color.convert("L").convert("RGB")
    if "A" in image.getbands():
        color.putalpha(image.getchannel("A"))
    report.update(
        stages=sampler.stages, peak_mib=round(torch.cuda.max_memory_allocated() / 2**20)
    )
    return color


def enhance_image(image, opts, report, model=None):
    from .enhance import process
    from .denoise import profiled

    scale = int(opts["scale"])
    if scale == 2 and image.width * image.height * 4 > 48_000_000:
        raise ValueError("2× 导出超过 4800 万像素。")
    method = opts["method"]
    result = image.copy()
    if method == "profile":
        result = profiled(image, opts["strength"], opts.get("sample"), opts["chroma"], report)
    elif method in ("qwen", "restore") and opts["strength"] > 0:
        result = generative(image, opts, None, "denoise", report,
                            sampler=model(opts["speed"]) if model else None)
    elif method not in ("qwen", "restore", "none"):
        raise ValueError("未知降噪方法，请重新选择。")
    return process(result, 2, 0) if scale == 2 else result


def run(folder):

    opts = json.loads((folder / "options.json").read_text("utf8"))
    task = opts["task"]
    image = Image.open(folder / "source.png")
    start = time.perf_counter()
    report = {}
    sys.path.insert(0, str(COMFYUI_DIR))
    if task == "descreen":
        from .descreen import descreen

        with Image.open(folder / "mask.png") as mask:
            result = descreen(
                image,
                mask,
                opts["screen_pattern"],
                opts["screen_size"],
                opts["screen_strength"],
            )
    elif task == "enhance":
        result = enhance_image(image, opts, report)
    elif task == "colorize":
        result = generative(image, opts, folder, "color", report)
    elif task == "lines":
        result = generative(image, opts, None, "remove_lines", report)
    else:
        common = [
            "--output",
            str(folder),
            "--speed",
            opts["speed"],
            "--seed",
            str(opts["seed"]),
            "--max-edge",
            str(opts["edge"]),
        ]
        sys.argv = [task, str(folder / "source.png"), *common]
        if task == "scene":
            from .outpaint import generate
            from types import SimpleNamespace

            generate(
                SimpleNamespace(
                    image=folder / "source.png",
                    output=folder,
                    speed=opts["speed"],
                    steps=opts["steps"],
                    max_edge=opts["edge"],
                    positive=opts["prompt"],
                    negative=opts["negative"],
                    scene_prompt="",
                    seed=opts["seed"],
                ),
                {side: opts[side] for side in ("left", "right", "top", "bottom")},
            )
            if opts["edge_restore"]:
                from .edge_restore import enhance_scene

                enhance_scene(folder, opts["edge_noise"])
            name = "enhanced.png" if opts["edge_restore"] else "completed.png"
        elif task == "cutout":
            from .cutout import main

            sys.argv.extend(["--prompt=" + opts["prompt"], "--negative=" + opts["negative"],
                             "--steps", str(opts["steps"])])
            main()
            name = "source/" + (
                "source_cutout.png" if opts["cut_original"] else "cutout.png"
            )
            (folder / "alpha.png").write_bytes(
                (folder / "source/alpha.png").read_bytes()
            )
        else:
            from .repair import main

            sys.argv.extend(
                [
                    "--task",
                    "clean" if task == "lines" else task,
                    "--workflow",
                    opts["workflow"],
                    "--crown-ratio",
                    str(opts["ratio"] / 100),
                    "--steps",
                    str(opts["steps"]),
                    "--positive=" + opts["prompt"],
                    "--negative=" + opts["negative"],
                    "--body-prompt=" + (LINES if task == "lines" else opts["body"]),
                    "--head-prompt=" + opts["head"],
                    "--outpaint-kv",
                    opts.get("kv", "auto"),
                    "--cache-inpaint",
                    str(folder.parent / ".inpaint-cache"),
                ]
            )
            if opts["reference"] != "off":
                sys.argv.append(
                    "--reference"
                    if opts["reference"] == "original"
                    else "--visible-reference"
                )
            if task != "head":
                sys.argv.extend(["--mask", str(folder / "mask.png")])
            full_frame = opts["full_bleed"] or task in ("clean", "lines")
            if task == "both" and not full_frame:
                from .panel import panel_box

                with Image.open(folder / "mask.png") as selection:
                    left, top, right, bottom = selection.getbbox()
                x, y, r, b = panel_box(image.convert("RGB"))
                full_frame = left < x or top < y or right > r or bottom > b
            if full_frame:
                sys.argv.append("--full-bleed")
            main()
            name = "clean.png" if task in ("clean", "lines") else "completed.png"
        with Image.open(folder / name) as opened:
            result = opened.copy()
        meta_path = folder / ("source/run.json" if task == "cutout" else "run.json")
        report.update(json.loads(meta_path.read_text("utf8")))
        if opts.get("swatch") and task in {"clean", "both"}:
            from .fabric import transfer

            with (
                Image.open(folder / "mask.png") as mask,
                Image.open(folder / "clean.png") as base,
            ):
                tile, alpha = transfer(image, base, mask, opts["swatch"], opts["point"])
                result.paste(tile, (0, report.get("top_pixels", 0)), alpha)
    result.save(folder / "result.png")
    report.update(
        options=opts, seconds=round(time.perf_counter() - start, 2), size=result.size
    )
    (folder / "report.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2), "utf8"
    )


if __name__ == "__main__":
    run(Path(sys.argv[1]).resolve())
