"""Cancellable Ming inference in the pinned Comfy environment, then CPU-only export."""

import subprocess
import time

from PIL import Image, ImageOps

from A_coreUtils.comfy_studio import PYTHON
from A_coreUtils.layers import layer_request, settings

from .config import OUTPUT_ROOT, ROOT
from .storage import atomic_write_json, read_json
from .workers import JobStopped


def infer(render, report, stop_event):
    cmd = [
        str(PYTHON),
        "-B",
        "-X",
        "utf8",
        "-u",
        "-m",
        "A_coreUtils.comfy_studio.worker",
        str(render),
    ]
    log = render / "worker.log"
    with log.open("wb") as stream:
        proc = subprocess.Popen(
            cmd,
            cwd=ROOT,
            stdout=stream,
            stderr=subprocess.STDOUT,
            creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
        )
        last, then = None, 0
        try:
            while proc.poll() is None:
                if stop_event.wait(0.25):
                    raise JobStopped()
                progress = read_json(render / "progress.json")
                if progress and (progress != last or time.monotonic() - then >= 10):
                    report(progress["percent"], progress["stage"])
                    last, then = progress, time.monotonic()
        finally:
            if proc.poll() is None:
                proc.kill()
            proc.wait()
    if proc.returncode:
        error = read_json(render / "error.json", {})
        raise RuntimeError(
            error.get("error")
            or f"Ming 推理进程退出（{proc.returncode}），请查看 {log}"
        )
    return read_json(render / "result.json")


def execute(config, logger, stop_event):
    from A_coreUtils.layers.export import export

    started = time.monotonic()
    folder = OUTPUT_ROOT / "layers/runs" / config["run"]
    render = folder / "ming"
    opts = settings(config["options"])

    def report(percent, message):
        if stop_event.is_set():
            raise JobStopped()
        logger.progress(
            percent, f"{message} · 已用 {time.monotonic() - started:.0f} 秒"
        )

    report(1, "准备 Ming Layer 输入图")
    render.mkdir(parents=True)
    with Image.open(config["source"]) as raw:
        if raw.width * raw.height > 16_000_000 or max(raw.size) > 6 * min(raw.size):
            raise ValueError("图片需在 1600 万像素以内，长宽比不超过 6:1。")
        image = ImageOps.exif_transpose(raw).convert("RGBA")
        if image.getbbox() is None:
            raise ValueError("输入图完全透明，没有可见像素可以分层。")
        image.save(render / "input.png")
    atomic_write_json(render / "request.json", layer_request(opts))
    report(3, "启动 Ming Layer")
    result = infer(render, report, stop_event)
    data = export(folder, opts, report)
    report(99, "保存分层记录")
    data.update(
        label=config["label"],
        basket=config.get("basket", "default"),
        elapsed_seconds=round(time.monotonic() - started, 2),
        model="ming_layer",
        options=opts,
        inference=result,
    )
    atomic_write_json(folder / "result.json", data)
    return {
        "run": config["run"],
        "layers": data["layer_count"],
        "peak_gib": result["peak_gib"],
    }
