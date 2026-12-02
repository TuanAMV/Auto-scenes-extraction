"""Reuse the registered inpaint pixels when trying a different extension."""

import hashlib
import json
import os
from pathlib import Path
import tempfile

from PIL import Image, PngImagePlugin

from .models import base_files, model_file, SPEED_FILES


def cache_path(
    folder, panel, mask, prompt, negative, speed, seed, steps, reference, max_edge=0
):
    digest = hashlib.sha256()
    files = base_files()
    if speed in SPEED_FILES:
        files.append(model_file(speed))
    versions = [(p.name, p.stat().st_size, p.stat().st_mtime_ns) for p in files]
    for name in ("sampling.py", "repair.py", "panel.py", "resolution.py"):
        digest.update(Path(__file__).with_name(name).read_bytes())
    digest.update(
        json.dumps(
            [
                panel.size,
                prompt,
                negative,
                speed,
                seed,
                steps,
                reference,
                max_edge,
                versions,
            ]
        ).encode()
    )
    digest.update(panel.tobytes())
    digest.update(mask.tobytes())
    return folder / (digest.hexdigest() + ".png")


def read(path):
    if path is None or not path.is_file():
        return None
    try:
        with Image.open(path) as image:
            stage = json.loads(image.info["qwen_stage"])
            return image.copy(), stage
    except (OSError, KeyError, ValueError):
        return None


def write(path, raw, stage):
    path.parent.mkdir(parents=True, exist_ok=True)
    info = PngImagePlugin.PngInfo()
    info.add_text("qwen_stage", json.dumps(stage))
    with tempfile.NamedTemporaryFile(
        dir=path.parent, suffix=".png", delete=False
    ) as temp:
        name = Path(temp.name)
    try:
        raw.save(name, pnginfo=info)
        os.replace(name, path)
    finally:
        name.unlink(missing_ok=True)
