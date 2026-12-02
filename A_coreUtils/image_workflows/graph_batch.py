"""Execute a frozen graph and input list. Commit each successful PNG independently."""

import json
import os
from pathlib import Path
import re
import sys
import time
import traceback

from PIL import Image, ImageOps
from . import COMFYUI_DIR
from .graph import compile_graph
from .graph_nodes import Runtime, execute


def output_name(index, label):
    stem = re.sub(r'[<>:"/\\|?*\x00-\x1f]', "_", Path(label).stem)[:64]
    return f"{index + 1:06d}-{stem}.png"


def read_source(path, mask=False):
    with Image.open(path) as im:
        if im.width * im.height > 16_000_000:
            raise ValueError("输入超过 1600 万像素。")
        im = ImageOps.exif_transpose(im)
        return im.convert(
            "L"
            if mask
            else (
                "RGBA" if "A" in im.getbands() or "transparency" in im.info else "RGB"
            )
        )


def write_json(path, value):
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(value, ensure_ascii=False), "utf8")
    os.replace(tmp, path)


def run(folder):
    sys.path.insert(0, str(COMFYUI_DIR))
    graph, required = compile_graph(
        json.loads((folder / "graph.json").read_text("utf8"))
    )
    items = json.loads((folder / "inputs.json").read_text("utf8"))
    fixed = {}
    for port in ("reference", "mask"):
        if port in required:
            fixed[port] = read_source(folder / (port + ".png"), port == "mask")
    runtime = Runtime()
    started = time.perf_counter()
    ok = 0
    for i, item in enumerate(items):
        t = time.perf_counter()
        record = {"index": i, "label": item["label"]}

        def progress(stage):
            write_json(
                folder / "progress.json",
                dict(done=i, total=len(items), stage=stage, name=item["label"]),
            )

        try:
            progress("读取输入")
            if item.get("error"):
                raise ValueError(item["error"])
            values = fixed.copy()
            if "source" in required:
                values["source"] = read_source(item["path"])
                if item.get("frame_mask"):
                    area = read_source(item["frame_mask"], True)
                    if area.size == values["source"].size:
                        values["frame_mask"] = area
            result, stages = execute(graph, values, runtime, progress)
            target = folder / "images" / output_name(i, item["label"])
            tmp = target.with_suffix(".part")
            result.save(tmp, format="PNG")
            os.replace(tmp, target)
            record.update(status="complete", size=result.size, stages=stages)
            ok += 1
        except Exception as exc:
            record.update(status="error", error=str(exc))
            print(f"[image workflow] {i + 1}/{len(items)} {item['label']}", file=sys.stderr, flush=True)
            traceback.print_exc()
        record["seconds"] = round(time.perf_counter() - t, 3)
        write_json(folder / "items" / f"{i}.json", record)
    summary = dict(
        total=len(items),
        completed=ok,
        failed=len(items) - ok,
        directory=str(folder / "images"),
        seconds=round(time.perf_counter() - started, 2),
    )
    write_json(folder / "report.json", summary)
    if not ok:
        raise RuntimeError(
            "全部图片处理失败：" + record.get("error", "请查看逐图结果。")
        )


if __name__ == "__main__":
    run(Path(sys.argv[1]).resolve())
