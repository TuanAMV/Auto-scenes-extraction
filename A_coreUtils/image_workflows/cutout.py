"""Extract foreground subjects as native Qwen Image 2.1 RGBA cutouts."""

import argparse
import json
import logging
import sys
import time
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont, ImageOps

from . import COMFYUI_DIR
from .resolution import EDGE_LIMITS, limited

PROMPT = (
    "This is an RGBA image with transparency. Extract all clearly visible foreground characters "
    "in image 1 as a single isolated foreground layer. Keep their original identity, face, pose, "
    "clothes, colors, fine outlines, individual hair strands, and exact positions. Remove the "
    "background scene completely, including scenery, furniture, effects, and distant objects. "
    "The background is fully transparent and encoded in the alpha channel. Do not paint white, "
    "black, colored, gradient, or checkerboard background pixels."
)


def fit_grid(im, max_area, edge=0):
    scale = min((max_area / (im.width * im.height)) ** 0.5, 1.0)
    dims = limited(tuple(max(1, round(n * scale)) for n in im.size), edge)
    size = tuple(max(32, round(n / 32) * 32) for n in dims)
    return im.resize(size, Image.Resampling.LANCZOS)


def upscale_rgba(im, size):
    """Resize RGBA in premultiplied-alpha space to avoid a pale fringe."""
    rgba = np.asarray(im.convert("RGBA"), dtype=np.float32)
    alpha = rgba[:, :, 3:4] / 255
    premult = np.concatenate([rgba[:, :, :3] * alpha, rgba[:, :, 3:4]], axis=2)
    premult = np.stack(
        [
            np.asarray(
                Image.fromarray(premult[:, :, i]).resize(size, Image.Resampling.LANCZOS)
            )
            for i in range(4)
        ],
        axis=2,
    )
    a = np.clip(premult[:, :, 3:4] / 255, 0, 1)
    rgb = np.divide(
        premult[:, :, :3], a, out=np.zeros_like(premult[:, :, :3]), where=a > 1e-5
    )
    return Image.fromarray(
        np.uint8(np.rint(np.clip(np.concatenate([rgb, a * 255], axis=2), 0, 255)))
    )


def checkerboard(size, cell=24):
    yy, xx = np.indices((size[1], size[0]))
    checker = ((xx // cell + yy // cell) % 2).astype(np.uint8)
    value = np.where(checker[..., None] == 0, 238, 205).astype(np.uint8)
    return Image.fromarray(np.repeat(value, 3, axis=2), "RGB")


def composite(im, background):
    out = background.copy()
    out.paste(im.convert("RGBA"), (0, 0), im.convert("RGBA").getchannel("A"))
    return out


def save_contact_sheet(rows, destination):
    font_path = "C:/Windows/Fonts/msyh.ttc"
    try:
        font = ImageFont.truetype(font_path, 20)
    except OSError:
        font = ImageFont.load_default()
    cell_w, cell_h, gutter = 560, 348, 14
    canvas = Image.new(
        "RGB",
        (3 * cell_w + 4 * gutter, len(rows) * cell_h + (len(rows) + 1) * gutter),
        "#f2f4f0",
    )
    draw = ImageDraw.Draw(canvas)
    for index, (name, source, cutout) in enumerate(rows):
        x, y = gutter, gutter + index * (cell_h + gutter)
        image_y = y + 28
        src = source.copy()
        src.thumbnail((cell_w, cell_h - 34), Image.Resampling.LANCZOS)
        preview = composite(cutout, checkerboard(cutout.size))
        preview.thumbnail((cell_w, cell_h - 34), Image.Resampling.LANCZOS)
        white = composite(cutout, Image.new("RGB", cutout.size, "white"))
        white.thumbnail((cell_w, cell_h - 34), Image.Resampling.LANCZOS)
        for col, im in enumerate((src, white, preview)):
            pos = (x + col * (cell_w + gutter), image_y)
            canvas.paste(im, pos)
            label = (f"{name}  原图", "白底检查", "透明格预览")[col]
            draw.text((pos[0], y), label, font=font, fill="#172b25")
    canvas.save(destination)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "input", type=Path, help="A single image or a folder of source images"
    )
    p.add_argument("--output", required=True, type=Path)
    p.add_argument(
        "--speed", choices=["turbo8", "pruna6", "standard"], default="turbo8"
    )
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--prompt", default="")
    p.add_argument("--negative", default="")
    p.add_argument("--steps", type=int, default=30)
    p.add_argument("--max-area", type=int, default=640_000)
    p.add_argument("--max-edge", type=int, choices=EDGE_LIMITS, default=0)
    a = p.parse_args()
    files = (
        [a.input]
        if a.input.is_file()
        else sorted(
            f
            for f in a.input.iterdir()
            if f.is_file() and f.suffix.lower() in {".png", ".jpg", ".jpeg", ".webp"}
        )
    )
    if not files:
        p.error("No supported input images found")
    a.output.mkdir(parents=True, exist_ok=True)
    sys.path.insert(0, str(COMFYUI_DIR))
    import torch
    from .sampling import QwenSampler

    logging.basicConfig(level=logging.INFO)
    runs, previews = [], []
    start = time.perf_counter()
    torch.cuda.reset_peak_memory_stats()
    with torch.no_grad():
        sampler = QwenSampler(a.speed)
        batch_peak = torch.cuda.max_memory_allocated()
        for index, path in enumerate(files):
            torch.cuda.reset_peak_memory_stats()
            with Image.open(path) as opened:
                source = ImageOps.exif_transpose(opened).convert("RGB")
            guide = fit_grid(source, a.max_area, a.max_edge)
            prompt = PROMPT + ((" " + a.prompt.strip()) if a.prompt.strip() else "")
            raw = sampler.draw(
                "cutout",
                guide,
                prompt,
                a.negative,
                a.seed + index,
                a.steps,
                reference=guide,
                ref_edge=0,
            )
            if raw.mode != "RGBA":
                raise RuntimeError(
                    f"Native decoder returned {raw.mode}, not RGBA for {path.name}"
                )
            image_peak = torch.cuda.max_memory_allocated()
            batch_peak = max(batch_peak, image_peak)
            model_rgba = raw
            cutout = upscale_rgba(model_rgba, source.size)
            stem = Path(path.name).stem
            folder = a.output / stem
            folder.mkdir(exist_ok=True)
            source.save(folder / "source.png")
            model_rgba.save(folder / "model_rgba.png")
            cutout.save(folder / "cutout.png")
            cutout.getchannel("A").save(folder / "alpha.png")
            original_color = source.copy()
            original_color.putalpha(cutout.getchannel("A"))
            original_color.save(folder / "source_cutout.png")
            white = composite(cutout, Image.new("RGB", source.size, "white"))
            checker = composite(cutout, checkerboard(source.size))
            white.save(folder / "white_preview.jpg", quality=94)
            checker.save(folder / "checker_preview.jpg", quality=94)
            stage = sampler.stages[-1]
            row = {
                "file": path.name,
                "input_size": list(source.size),
                "model_size": list(model_rgba.size),
                "output_size": list(cutout.size),
                "speed": a.speed,
                "seed": a.seed + index,
                "positive": prompt,
                "stage": stage,
                "torch_peak_allocated_mib": round(image_peak / 2**20, 1),
                "alpha": {
                    "transparent_pixels": int(
                        np.count_nonzero(np.asarray(cutout.getchannel("A")) == 0)
                    ),
                    "visible_pixels": int(
                        np.count_nonzero(np.asarray(cutout.getchannel("A")) >= 250)
                    ),
                    "mean": round(float(np.asarray(cutout.getchannel("A")).mean()), 2),
                    "bbox": list(cutout.getchannel("A").getbbox() or (0, 0, 0, 0)),
                },
                "elapsed_seconds": round(time.perf_counter() - start, 3),
            }
            (folder / "run.json").write_text(
                json.dumps(row, indent=2, ensure_ascii=False), "utf8"
            )
            runs.append(row)
            previews.append((path.name, source, cutout))
            print(
                json.dumps(
                    {
                        "file": path.name,
                        "size": cutout.size,
                        "mode": cutout.mode,
                        "sample_seconds": stage["sample_seconds"],
                        "elapsed": row["elapsed_seconds"],
                        "alpha": row["alpha"],
                    },
                    ensure_ascii=False,
                ),
                flush=True,
            )
    torch.cuda.synchronize()
    report = {
        "input": str(a.input.resolve()),
        "output": str(a.output.resolve()),
        "count": len(runs),
        "speed": a.speed,
        "seed": a.seed,
        "max_edge": a.max_edge,
        "performance": {
            "gpu": torch.cuda.get_device_name(),
            "process_seconds": round(time.perf_counter() - start, 3),
            "torch_peak_allocated_mib": round(batch_peak / 2**20, 1),
        },
        "results": runs,
    }
    (a.output / "run.json").write_text(
        json.dumps(report, indent=2, ensure_ascii=False), "utf8"
    )
    save_contact_sheet(previews, a.output / "contact_sheet.jpg")
    print(json.dumps(report["performance"], ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
