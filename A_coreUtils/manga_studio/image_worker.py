"""Run image workflows with the same offline runtime as Ming Layer."""

import json
import os
import subprocess

from A_coreUtils.comfy_studio import OFFLINE, PYTHON, gpu_slot

from .config import OUTPUT_ROOT, ROOT
from .workers import JobStopped


def execute(config, logger, stop_event):
    folder = OUTPUT_ROOT / "image_workflows/runs" / config["run"]
    logger.progress(5, "正在处理图片")
    log = folder / "inference.log"
    graph = config.get("graph", False)
    module = (
        "A_coreUtils.image_workflows.graph_batch"
        if graph
        else "A_coreUtils.image_workflows.runner"
    )
    last = None
    with gpu_slot(), log.open("wb") as stream:
        proc = subprocess.Popen(
            [str(PYTHON), "-B", "-m", module, str(folder)],
            cwd=ROOT,
            stdout=stream,
            stderr=subprocess.STDOUT,
            env={**os.environ, **OFFLINE, "PYTHONUTF8": "1"},
            creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
        )
        try:
            while proc.poll() is None:
                if graph:
                    from .storage import read_json

                    progress = read_json(folder / "progress.json")
                    if progress and progress != last:
                        last = progress
                        logger.progress(
                            100 * progress["done"] / progress["total"],
                            f"{progress['done'] + 1}/{progress['total']} · {progress['name']} · {progress['stage']}",
                        )
                if stop_event.wait(0.25):
                    if os.name == "nt":
                        subprocess.run(
                            ["taskkill", "/pid", str(proc.pid), "/t", "/f"],
                            check=False,
                            capture_output=True,
                        )
                    else:
                        proc.terminate()
                    raise JobStopped()
        finally:
            if proc.poll() is None:
                proc.kill()
            proc.wait()
    if proc.returncode:
        tail = log.read_text("utf8", errors="replace").splitlines()[-3:]
        raise RuntimeError(
            " ".join(tail)[-500:] or "图片处理失败，请检查 inference.log。"
        )
    report = json.loads((folder / "report.json").read_text("utf8"))
    if graph:
        return dict(run=folder.name, **report)
    return {"run": folder.name, "size": report["size"], "seconds": report["seconds"]}
