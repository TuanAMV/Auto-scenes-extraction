"""See-through runs inside Studio's independent, cancellable job process."""

import threading
import time

from .config import OUTPUT_ROOT
from .storage import atomic_write_json


def execute(config, logger, stop_event):
    from A_coreUtils.layers import SeeThroughLayerService

    from .workers import JobStopped

    folder = OUTPUT_ROOT / "layers/runs" / config["run"]
    percent = {
        "prepare": 3,
        "input": 6,
        "load": 10,
        "layerdiff": 16,
        "depth": 62,
        "assemble": 86,
        "export": 94,
    }
    started = time.monotonic()
    lock = threading.Lock()
    finished = threading.Event()
    last = (0, "初始化分层", started)

    def update(value, message):
        nonlocal last
        if stop_event.is_set():
            raise JobStopped()
        with lock:
            now = time.monotonic()
            last = value, message, now
            logger.progress(value, f"{message} · 已用 {now - started:.0f} 秒")

    def heartbeat():
        while not finished.wait(5):
            with lock:
                value, message, when = last
                now = time.monotonic()
                if now - when >= 10 and not stop_event.is_set():
                    logger.progress(value, f"{message} · 距上次进展 {now - when:.0f} 秒 · 已用 {now - started:.0f} 秒")

    def progress(stage, message):
        update(percent[stage], message)

    def step_progress(stage, step, total):
        if stage == "depth":
            value = 62 + 22 * step / max(1, total)
            message = f"Marigold 深度推断 step {step}/{total}"
        elif stage == "head":
            value = 37 + 21 * step / max(1, total)
            message = f"LayerDiff 头部图层 step {step}/{total}"
        elif stage == "body":
            value = 16 + 21 * step / max(1, total)
            message = f"LayerDiff 主体图层 step {step}/{total}"
        else:
            value = 16 + 42 * step / max(1, total)
            message = f"LayerDiff 图层 step {step}/{total}"
        if step == total:
            message += " · 解码输出"
        update(value, message)

    thread = threading.Thread(target=heartbeat, daemon=True)
    update(0, "初始化分层")
    thread.start()
    try:
        service = SeeThroughLayerService()
        data = service.decompose(
            config["source"],
            **config["options"],
            save_to_output_dir=True,
            output_dir=str(folder),
            progress=progress,
            step_progress=step_progress,
        )
    finally:
        finished.set()
        thread.join()
    data["label"] = config["label"]
    data["basket"] = config.get("basket", "default")
    atomic_write_json(folder / "result.json", data)
    return {"run": config["run"], "layers": data["layer_count"]}
