import time
import json
from PIL import Image
from .enhance import process


def enhance_scene(folder, noise):
    """Use the native decoded border as SR input, before compositing the original."""
    start = time.perf_counter()
    data = json.loads((folder / "run.json").read_text(encoding="utf8"))
    with Image.open(folder / "raw_outpaint.png") as raw:
        rgba = raw.convert("RGBA")
        flat = Image.new("RGB", raw.size, "white")
        flat.paste(rgba, mask=rgba.getchannel("A"))
        final = process(flat, 2, noise).resize(
            data["output_size"], Image.Resampling.LANCZOS
        )
    if data["monochrome_export"]:
        final = final.convert("L").convert("RGB")
    with Image.open(folder / "source.png") as original:
        final.paste(original, tuple(data["source_offset"]))
    final.save(folder / "enhanced.png")
    data["edge_restore"] = True
    data["edge_noise"] = noise
    data["performance"]["edge_restore_seconds"] = round(time.perf_counter() - start, 3)
    (folder / "run.json").write_text(
        json.dumps(data, ensure_ascii=False, indent=2), encoding="utf8"
    )
    return data
