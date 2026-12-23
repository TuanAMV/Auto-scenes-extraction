# ruff: noqa: N999
"""Pinned offline image engine. Only model check may install or repair it."""

import os
import sys
from contextlib import contextmanager
from pathlib import Path

from A_coreUtils.manga_studio.model_registry import MANIFEST, MODELS, inventory

ENGINE = MODELS / MANIFEST["comfy_runtime"]["directory"] / "engine"
PYTHON = Path(sys.executable)
OFFLINE = {
    "HF_HUB_OFFLINE": "1",
    "TRANSFORMERS_OFFLINE": "1",
    "HF_HUB_DISABLE_TELEMETRY": "1",
    "TOKENIZERS_PARALLELISM": "false",
    "DO_NOT_TRACK": "1",
}
INSTALL_HINT = "请打开「启动模型检查.bat」，选择 ComfyUI 0.49.3，点击「下载或修复」。"


def activate():
    """Run before importing Comfy modules in the inference child, never in Flask."""
    os.environ.update(OFFLINE)
    if not inventory("comfy_runtime", deep=True)["ready"]:
        raise RuntimeError(INSTALL_HINT)
    sys.path.insert(0, str(ENGINE))
    import comfyui_version

    if (
        Path(comfyui_version.__file__).parent != ENGINE
        or comfyui_version.__version__ != "0.49.3"
    ):
        raise RuntimeError(INSTALL_HINT)


@contextmanager
def gpu_slot():
    from filelock import FileLock, Timeout

    path = MODELS.parent / "temp" / "comfy-studio.lock"
    path.parent.mkdir(parents=True, exist_ok=True)
    lock = FileLock(path)
    try:
        lock.acquire(timeout=0)
    except Timeout as exc:
        raise RuntimeError("图像引擎正在使用显卡，请在任务完成后重试。") from exc
    try:
        yield
    finally:
        lock.release()
