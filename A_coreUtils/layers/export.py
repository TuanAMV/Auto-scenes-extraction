"""Export Ming's ordered RGBA layers and a pixel-exact visible-source edition."""

import json
from pathlib import Path

import numpy as np
from PIL import Image
from psd_tools import PSDImage

from A_coreUtils.path_resolver import PROJECT_ROOT as ROOT

from .visible_parts import split_visible


def relative(path):
    return Path(path).relative_to(ROOT).as_posix()


def save_psd(path, parts, size):
    doc = PSDImage.new(mode="RGBA", size=size, depth=8)
    for part in parts:
        x, y, right, bottom = part["bbox"]
        tile = Image.fromarray(part["crop_canvas"][y:bottom, x:right])
        # The constructor writes the legacy MacRoman field verbatim. The setter
        # also writes the Unicode name block used by Photoshop.
        layer = doc.create_pixel_layer(tile, name="Layer", left=x, top=y)
        layer.name = part["tag"]
    # A negative count marks the merged fourth channel as transparency in PSD readers.
    doc.background_color = None
    info = doc._record.layer_and_mask_information.layer_info
    info.layer_count = -abs(info.layer_count)
    doc.save(path)


def model_parts(render, size, options):
    # Ming numbers the foreground first. Both the PSD writer and Studio stack back to front.
    lines = options["plan"].splitlines()
    for index in range(options["layers"], 0, -1):
        path = render / f"layer_{index:02}.png"
        with Image.open(path) as image:
            rgba = image.convert("RGBA").resize(size, Image.Resampling.LANCZOS)
        label = f"图层 {index:02}"
        if lines:
            label += " · " + lines[index - 1][:60]
        # Keep even a fully transparent requested layer editable in the generated PSD.
        yield {
            "tag": label,
            "crop_canvas": np.asarray(rgba),
            "file": relative(path),
            "bbox": rgba.getbbox() or (0, 0, *size),
        }


def export(folder, options, report):
    render = folder / "ming"
    with Image.open(render / "input.png") as image:
        size = image.size
        source = np.asarray(image.convert("RGBA"))
    generated = list(model_parts(render, size, options))
    files = {
        "original": relative(render / "input.png"),
        "composite": relative(folder / "composite.png"),
        "model_preview": relative(render / "composite.png"),
        "zip": relative(render / "layers.zip"),
        "layers_json": relative(folder / "layers.json"),
    }
    errors = []

    def psd(key, name, parts):
        try:
            save_psd(folder / name, parts, size)
            files[key] = relative(folder / name)
        except Exception as exc:  # noqa: BLE001 - show failures alongside the usable PNGs
            errors.append(f"{name}: {exc}")

    report(88, "导出 Ming 补全图层")
    psd("model_psd", "ming.psd", generated)
    model_layers = [
        {"name": p["tag"], "z": z, "file": p["file"], "bbox": p["bbox"]}
        for z, p in enumerate(generated)
    ]
    report(92, "将可见像素分配到原图尺寸的图层")
    visible = split_visible(source, generated)
    del generated
    report(96, "导出原像素 PSD 并校验回合成")
    psd("psd", "original.psd", visible)
    layers = []
    composite = Image.new("RGBA", size)
    for z, part in enumerate(visible):
        path = folder / f"visible_{z:02}.png"
        rgba = Image.fromarray(part["crop_canvas"])
        rgba.save(path)
        composite.alpha_composite(rgba)
        layers.append(
            {"name": part["tag"], "z": z, "file": relative(path), "bbox": part["bbox"]}
        )
    merged = np.asarray(composite)
    nonzero = source[..., 3] > 0
    if not (
        np.array_equal(merged[..., 3], source[..., 3])
        and np.array_equal(merged[nonzero], source[nonzero])
    ):
        raise RuntimeError("原像素分层回合成校验失败。")
    composite.save(folder / "composite.png")
    data = {
        "source_size": size,
        "layers": layers,
        "model_layers": model_layers,
        "layer_count": len(model_layers),
        "outputs": files,
        "psd_error": "；".join(errors) or None,
    }
    (folder / "layers.json").write_text(
        json.dumps(
            dict(**data, options=options, order="back-to-front"),
            ensure_ascii=False,
            indent=2,
        ),
        encoding="utf-8",
    )
    return data
