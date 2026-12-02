"""Qwen weight paths use the same upstream-to-local mapping as the installer."""
from ..manga_studio.model_registry import MANIFEST, model_dir, model_file

ROOT = model_dir("qwen")
REPO = MANIFEST["qwen"]["repo"]
REV = MANIFEST["qwen"]["revision"]
FILES = tuple(f["remote"] for key in ("qwen", "control") for f in MANIFEST[key]["files"])
OUTPAINT_REPO = MANIFEST["outpaint"]["repo"]
OUTPAINT_REV = MANIFEST["outpaint"]["revision"]
OUTPAINT_NAME = MANIFEST["outpaint"]["files"][0]["remote"]
RESTORE_NAME = MANIFEST["restore"]["files"][0]["remote"]
SPEED_FILES = {key: MANIFEST[key]["files"][0]["remote"] for key in ("turbo8", "pruna6")}


def base_files():
    return [model_file("qwen", i) for i in range(len(FILES) - 1)] + [model_file("control")]
