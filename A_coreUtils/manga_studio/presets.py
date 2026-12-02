"""Manga Studio 参数预设。"""

from __future__ import annotations

import re
import time
from pathlib import Path

from .config import PRESET_ROOT
from .storage import atomic_write_json, read_json

META_PATH = PRESET_ROOT / "_meta.json"
_INVALID = re.compile(r'[<>:"/\\|?*\x00-\x1f]')


def sanitize_name(name: str) -> str:
    cleaned = _INVALID.sub("_", (name or "").strip()).rstrip(". ")[:120]
    return cleaned


def ensure_dir() -> None:
    PRESET_ROOT.mkdir(parents=True, exist_ok=True)


def preset_path(name: str) -> Path:
    safe = sanitize_name(name)
    if not safe:
        raise ValueError("预设名称为空")
    return PRESET_ROOT / f"{safe}.json"


def list_presets() -> dict:
    ensure_dir()
    names = []
    for path in sorted(PRESET_ROOT.glob("*.json")):
        if path.name == "_meta.json":
            continue
        names.append(path.stem)
    meta = read_json(META_PATH, {}) or {}
    default = meta.get("default_preset")
    if default not in names:
        default = None
    return {"presets": names, "default_preset": default}


def load_preset(name: str) -> dict:
    path = preset_path(name)
    if not path.exists():
        raise FileNotFoundError(f"预设不存在: {name}")
    payload = read_json(path, {})
    if isinstance(payload, dict) and "data" in payload:
        payload = payload.get("data", {})
    return payload if isinstance(payload, dict) else {}


def save_preset(name: str, data: dict, make_default: bool = False) -> dict:
    safe = sanitize_name(name)
    if not safe:
        raise ValueError("预设名称为空")
    if not isinstance(data, dict):
        raise TypeError("预设数据必须是对象")
    ensure_dir()
    payload = {
        "name": safe,
        "updated_at": time.strftime("%Y-%m-%d %H:%M:%S"),
        "data": data,
    }
    atomic_write_json(preset_path(safe), payload)
    meta = read_json(META_PATH, {}) or {}
    if make_default or not meta.get("default_preset"):
        meta["default_preset"] = safe
        atomic_write_json(META_PATH, meta)
    return {"name": safe, "default_preset": meta.get("default_preset")}


def set_default(name: str | None) -> dict:
    ensure_dir()
    meta = read_json(META_PATH, {}) or {}
    if not name:
        meta.pop("default_preset", None)
    else:
        safe = sanitize_name(name)
        if not preset_path(safe).exists():
            raise FileNotFoundError(f"预设不存在: {safe}")
        meta["default_preset"] = safe
    atomic_write_json(META_PATH, meta)
    return meta


def delete_preset(name: str) -> None:
    path = preset_path(name)
    if path.exists():
        path.unlink()
    meta = read_json(META_PATH, {}) or {}
    if meta.get("default_preset") == path.stem:
        meta.pop("default_preset", None)
        atomic_write_json(META_PATH, meta)
