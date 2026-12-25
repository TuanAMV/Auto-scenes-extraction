"""Manga Studio 配置与模型目录。"""

from __future__ import annotations

import os
import sys

from pathlib import Path

from .model_registry import inventory, model_dir, model_file

ROOT = Path(__file__).resolve().parents[2]
OUTPUT_ROOT = ROOT / "output" / "manga_studio"
WORKSPACE_ROOT = OUTPUT_ROOT / "workspaces"
JOB_ROOT = OUTPUT_ROOT / "jobs"
BASKET_ROOT = OUTPUT_ROOT / "baskets"
EXPORT_ROOT = OUTPUT_ROOT / "exports"
TEMP_BASE = ROOT / "temp" / "manga_studio"
TEMP_ROOT = TEMP_BASE / "tmp"
INDEX_ROOT = ROOT / "indexes"
CROP_ROOT = OUTPUT_ROOT / "crops"
PRESET_ROOT = ROOT / "preset" / "manga_studio"
MODEL_ROOT = ROOT / "models"

IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".webp"}
MAX_IMAGE_SIDE = 1024
CLIP_BATCH_SIZE = 128
CLIP_IO_WORKERS = 8
GALLERY_PAGE_SIZE = 40
MIN_FREE_BYTES = 2 * 1024**3

HARUKA_THRESHOLDS = {
    "general": 0.35,
    "character": 0.35,
    "copyright": 0.35,
    "artist": 0.25,
    "year": 0.25,
    "rating": 0.50,
}
MANGA_TAG_CATEGORIES = {"general", "character", "copyright", "artist"}


HARUKA_ONNX = model_file("haruka")
HARUKA_META = model_file("haruka", 1)
CLIP_VISION_ONNX = model_file("clip")
CLIP_HF_DIR = model_dir("clip_query")
EVIE_SNAPSHOT = model_dir("evie")
OMNIEVIE_SNAPSHOT = model_dir("omnievie")
RTDETR_ONNX = model_file("rtdetr")
YOLO_BALLOON_MODEL = model_file("balloon")
HAYAI_OCR_DIR = model_dir("ocr")
TRT_ROOT = ROOT / "templates" / "tensorrt_cache"

MODEL_LABELS = {
    "haruka": "Haruka Tagger",
    "clip": "OpenAI CLIP ViT-L/14",
    "evie": "EVIE-4.5B",
    "omnievie": "OmniEVIE-4B",
}

MODEL_PATHS = {
    "haruka": HARUKA_ONNX,
    "clip": CLIP_VISION_ONNX,
    "evie": EVIE_SNAPSHOT,
    "omnievie": OMNIEVIE_SNAPSHOT,
}

OMNI_QUERY_TEXT = "Find this character in the image."

SEARCH_CAPABILITIES = {
    "haruka": {"tags"},
    "clip": {"text", "image"},
    "evie": {"text"},
    "omnievie": {"text", "image"},
}


def ensure_dirs() -> None:
    for path in (
        OUTPUT_ROOT,
        WORKSPACE_ROOT,
        JOB_ROOT,
        BASKET_ROOT,
        EXPORT_ROOT,
        PRESET_ROOT,
        TEMP_ROOT,
        INDEX_ROOT,
        CROP_ROOT,
        TRT_ROOT,
    ):
        path.mkdir(parents=True, exist_ok=True)


_dll_handles = {}


def setup_dll_paths() -> None:
    """让 ONNX Runtime CUDA/TensorRT 使用 torch 的 CUDA 12 DLL。"""
    runtime_dir = "ase" if (Path(sys.prefix) / "ase-lite.txt").is_file() else "site-packages"
    site = Path(sys.prefix) / "Lib" / runtime_dir
    paths = [
        site / "torch" / "lib",
        site / "tensorrt_libs",
    ]
    for path in paths:
        if not path.exists() or path in _dll_handles:
            continue
        os.environ["PATH"] = str(path) + os.pathsep + os.environ.get("PATH", "")
        if hasattr(os, "add_dll_directory"):
            try:
                _dll_handles[path] = os.add_dll_directory(str(path))
            except OSError:
                pass


def model_available(key: str) -> bool:
    return key in MODEL_PATHS and inventory(key)["ready"] and (key != "clip" or inventory("clip_query")["ready"])


ensure_dirs()
setup_dll_paths()
