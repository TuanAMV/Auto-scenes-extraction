"""工作区、数据集、索引元数据、候选片单和磁盘工具。"""

from __future__ import annotations

import hashlib
import json
import math
import os
import re
import shutil
import time
from pathlib import Path
from urllib.parse import quote

from PIL import Image

from .config import (
    BASKET_ROOT,
    CROP_ROOT,
    EXPORT_ROOT,
    IMAGE_EXTS,
    INDEX_ROOT,
    JOB_ROOT,
    OUTPUT_ROOT,
    TEMP_BASE,
    TEMP_ROOT,
    TRT_ROOT,
    WORKSPACE_ROOT,
)

_ID_RE = re.compile(r"[^A-Za-z0-9_.-]+")
_PATH_INVALID_RE = re.compile(r'[<>:"/\\|?*\x00-\x1f]')


def _short_hash(value: str, size: int = 10) -> str:
    return hashlib.sha1(value.encode("utf-8")).hexdigest()[:size]


def _safe_name(value: str, fallback: str = "dataset") -> str:
    cleaned = _ID_RE.sub("_", value.strip())[:60].strip("_. ")
    return cleaned or fallback


def safe_index_name(value: str) -> str:
    cleaned = _PATH_INVALID_RE.sub("_", str(value or "").strip())[:80].strip(" .")
    return cleaned or "manga"


def atomic_write_json(path: Path, payload) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(path.suffix + f".tmp{os.getpid()}")
    temp.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    last_error = None
    for attempt in range(40):
        try:
            os.replace(temp, path)
            return
        except PermissionError as exc:
            last_error = exc
            time.sleep(0.02 + attempt * 0.005)
    raise last_error


def read_json(path: Path, default=None):
    if not path.exists():
        return default
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return default


def workspace_dir(workspace_id: str) -> Path:
    return WORKSPACE_ROOT / workspace_id


def workspace_meta_path(workspace_id: str) -> Path:
    return workspace_dir(workspace_id) / "workspace.json"


def dataset_dir(workspace_id: str, dataset_id: str) -> Path:
    return workspace_dir(workspace_id) / "datasets" / dataset_id


def manifest_path(workspace_id: str, dataset_id: str) -> Path:
    return dataset_dir(workspace_id, dataset_id) / "manifest.json"


def index_parent_for(workspace_id: str, dataset_id: str) -> str:
    dataset = get_dataset(workspace_id, dataset_id)
    if dataset and dataset.get("index_parent"):
        return _index_name(dataset["index_parent"], Path(dataset["root"]), dataset_id)
    if dataset:
        return safe_index_name(Path(dataset.get("root", "")).name or dataset_id)
    return safe_index_name(dataset_id)


def _index_name(name, root, dataset_id):
    name = safe_index_name(name)
    owner = read_json(INDEX_ROOT / name / "source.json", {}) or {}
    if owner and owner.get("dataset_id") != dataset_id and Path(owner.get("source_root", "")).resolve() != root.resolve():
        return f"{name}__{_short_hash(str(root.resolve()))}"
    return name


def index_dir(workspace_id: str, dataset_id: str, model: str) -> Path:
    return INDEX_ROOT / index_parent_for(workspace_id, dataset_id) / model


def write_index_source(workspace_id: str, dataset_id: str) -> str:
    dataset = get_dataset(workspace_id, dataset_id)
    if dataset is None:
        raise FileNotFoundError(f"数据集不存在: {dataset_id}")
    parent = index_parent_for(workspace_id, dataset_id)
    atomic_write_json(
        INDEX_ROOT / parent / "source.json",
        {
            "index_parent": parent,
            "workspace_id": workspace_id,
            "dataset_id": dataset_id,
            "source_root": dataset.get("root", ""),
            "label": dataset.get("label", ""),
            "type": dataset.get("type", ""),
            "image_count": dataset.get("image_count", 0),
            "updated_at": time.strftime("%Y-%m-%d %H:%M:%S"),
        },
    )
    return parent


def _index_models(parent_dir: Path) -> list[str]:
    models = []
    for model in ("haruka", "clip", "evie", "omnievie"):
        model_dir = parent_dir / model
        if any((model_dir / file).exists() for file in ("vectors.lance", "tags.json", "image_embeddings.npy", "embeddings.npz")):
            models.append(model)
    return models


def list_index_parents() -> list[dict]:
    result = []
    if not INDEX_ROOT.exists():
        return result
    for parent_dir in sorted(INDEX_ROOT.iterdir()):
        if not parent_dir.is_dir():
            continue
        source = read_json(parent_dir / "source.json")
        if not source:
            continue
        result.append(
            {
                "name": parent_dir.name,
                "models": _index_models(parent_dir),
                "source_exists": Path(source.get("source_root", "")).is_dir(),
                "source": source,
            }
        )
    return result


def index_meta_path(workspace_id: str, dataset_id: str, model: str) -> Path:
    return index_dir(workspace_id, dataset_id, model) / "meta.json"


def load_workspace(workspace_id: str) -> dict | None:
    return read_json(workspace_meta_path(workspace_id))


def save_workspace(workspace: dict) -> None:
    workspace["updated_at"] = time.strftime("%Y-%m-%d %H:%M:%S")
    atomic_write_json(workspace_meta_path(workspace["id"]), workspace)


def list_workspaces() -> list[dict]:
    result = []
    if not WORKSPACE_ROOT.exists():
        return result
    for path in sorted(WORKSPACE_ROOT.iterdir()):
        if not path.is_dir():
            continue
        workspace = read_json(path / "workspace.json")
        if workspace:
            result.append(workspace)
    return result


def get_dataset(workspace_id: str, dataset_id: str) -> dict | None:
    manifest = read_json(manifest_path(workspace_id, dataset_id))
    if manifest is None:
        return None
    return manifest


def file_stamp(path: Path) -> list[int]:
    stat = path.stat()
    return [stat.st_size, stat.st_mtime_ns]


def mask_matches(source: Path, mask: Path, item: dict) -> bool:
    if not source.is_file() or not mask.is_file():
        return False
    stamp = file_stamp(source)
    if "source_stamp" in item:
        return item["source_stamp"] == stamp
    # Old manifests lack a source stamp. Never reuse them for a newer crop.
    return stamp[1] <= mask.stat().st_mtime_ns


def _collect_images(root: Path) -> list[Path]:
    if not root.exists():
        raise FileNotFoundError(f"目录不存在: {root}")
    images = []
    for path in sorted(root.rglob("*")):
        if not path.is_file() or path.suffix.lower() not in IMAGE_EXTS:
            continue
        if any(part.startswith(".") or part == "__pycache__" for part in path.relative_to(root).parts):
            continue
        images.append(path)
    return images


def _build_manifest(
    workspace_id: str,
    dataset_id: str,
    root: Path,
    kind: str,
    label: str,
    existing: dict | None = None,
    index_parent: str | None = None,
) -> dict:
    root = root.resolve()
    images = []
    frame_manifest = read_json(root / "frames_manifest.json") if kind == "frames" else None
    if frame_manifest is not None and "images" in frame_manifest:
        paths = sorted({(root / f["crop"]).resolve() for group in frame_manifest["images"]
                        for f in group["frames"]})
        if any(not p.is_relative_to(root) for p in paths):
            raise ValueError("Frame 清单包含输出目录之外的文件")
    else:
        paths = _collect_images(root)
    for path in paths:
        rel = path.relative_to(root).as_posix()
        image_id = _short_hash(rel, 16)
        stat = path.stat()
        try:
            with Image.open(path) as image:
                width, height = image.size
        except OSError as exc:
            raise OSError(f"无法读取图片: {path}") from exc
        images.append(
            {
                "id": image_id,
                "rel_path": rel,
                "width": width,
                "height": height,
                "size": stat.st_size,
                "mtime_ns": stat.st_mtime_ns,
            }
        )
    if not images and frame_manifest is None:
        raise ValueError(f"文件夹内没有图片: {root}")

    fingerprint = hashlib.sha1()
    for image in images:
        fingerprint.update(
            f"{image['rel_path']}|{image['size']}|{image['mtime_ns']}".encode()
        )
    return {
        "workspace_id": workspace_id,
        "dataset_id": dataset_id,
        "type": kind,
        "label": label,
        "root": str(root),
        "index_parent": _index_name(index_parent or root.name or dataset_id, root, dataset_id),
        "fingerprint": fingerprint.hexdigest(),
        "image_count": len(images),
        "created_at": (existing or {}).get("created_at", time.strftime("%Y-%m-%d %H:%M:%S")),
        "updated_at": time.strftime("%Y-%m-%d %H:%M:%S"),
        "images": images,
    }


def _upsert_workspace_dataset(workspace: dict, dataset: dict) -> None:
    datasets = [item for item in workspace.get("datasets", []) if item["id"] != dataset["dataset_id"]]
    datasets.append(
        {
            "id": dataset["dataset_id"],
            "type": dataset["type"],
            "label": dataset["label"],
            "root": dataset["root"],
            "index_parent": dataset.get("index_parent", ""),
            "image_count": dataset["image_count"],
        }
    )
    workspace["datasets"] = datasets


def _find_relocatable_source(root: Path):
    for workspace in list_workspaces():
        for summary in workspace.get("datasets", []):
            if summary.get("type") != "source":
                continue
            dataset = get_dataset(workspace["id"], summary["id"])
            if not dataset:
                continue
            old_root = Path(dataset.get("root", ""))
            if old_root.name != root.name or old_root.exists():
                continue
            if all((root / record["rel_path"]).is_file() for record in dataset.get("images", [])):
                return workspace, dataset
    return None


def _find_relocatable_frames(workspace: dict, root: Path, index_parent: str):
    for summary in workspace.get("datasets", []):
        if summary.get("type") != "frames" or summary.get("index_parent") != index_parent:
            continue
        dataset = get_dataset(workspace["id"], summary["id"])
        if not dataset:
            continue
        old_root = Path(dataset.get("root", ""))
        if old_root.exists():
            continue
        if all((root / record["rel_path"]).is_file() for record in dataset.get("images", [])):
            return dataset
    return None


def scan_source(source_root: str, name: str | None = None, label: str | None = None) -> dict:
    root = Path(source_root).expanduser().resolve()
    if not root.exists() or not root.is_dir():
        raise FileNotFoundError(f"源目录不存在: {root}")
    relocated = _find_relocatable_source(root)
    if relocated:
        workspace, dataset = relocated
        dataset["root"] = str(root)
        dataset["index_parent"] = safe_index_name(root.name)
        if label:
            dataset["label"] = label
        atomic_write_json(manifest_path(workspace["id"], dataset["dataset_id"]), dataset)
        workspace["source_root"] = str(root)
        _upsert_workspace_dataset(workspace, dataset)
        save_workspace(workspace)
        write_index_source(workspace["id"], dataset["dataset_id"])
        return {"workspace": workspace, "dataset": dataset}
    workspace_id = f"ws_{_short_hash(str(root))}"
    dataset_id = f"src_{_short_hash(str(root))}"
    workspace = load_workspace(workspace_id)
    if workspace is None:
        workspace = {
            "id": workspace_id,
            "name": name or _safe_name(root.name, "workspace"),
            "source_root": str(root),
            "created_at": time.strftime("%Y-%m-%d %H:%M:%S"),
            "datasets": [],
        }
    elif name:
        workspace["name"] = name
    dataset = _build_manifest(
        workspace_id,
        dataset_id,
        root,
        "source",
        label or "原图",
        get_dataset(workspace_id, dataset_id),
        safe_index_name(root.name),
    )
    atomic_write_json(manifest_path(workspace_id, dataset_id), dataset)
    _upsert_workspace_dataset(workspace, dataset)
    save_workspace(workspace)
    write_index_source(workspace_id, dataset_id)
    return {"workspace": workspace, "dataset": dataset}


def scan_multi_source(parent_root: str, name: str | None = None) -> dict:
    parent = Path(parent_root).expanduser().resolve()
    if not parent.is_dir():
        raise FileNotFoundError(f"目录不存在: {parent}")
    if (parent / "frames" / "frames_manifest.json").exists() or (parent / "frames_manifest.json").exists():
        raise ValueError("这是漫画输出父目录，不是多个漫画的父目录")
    workspace_id = f"ws_multi_{_short_hash(str(parent))}"
    workspace = load_workspace(workspace_id)
    if workspace is None:
        workspace = {
            "id": workspace_id,
            "name": name or _safe_name(parent.name, "multi_manga"),
            "source_root": str(parent),
            "created_at": time.strftime("%Y-%m-%d %H:%M:%S"),
            "datasets": [],
        }
    datasets = []
    for child in sorted(parent.iterdir()):
        if not child.is_dir() or child.name.startswith(".") or child.name == "__pycache__":
            continue
        try:
            _collect_images(child)
        except (FileNotFoundError, OSError):
            continue
        dataset_id = f"src_{_short_hash(str(child))}"
        dataset = _build_manifest(
            workspace_id,
            dataset_id,
            child,
            "source",
            child.name,
            get_dataset(workspace_id, dataset_id),
            safe_index_name(child.name),
        )
        atomic_write_json(manifest_path(workspace_id, dataset_id), dataset)
        _upsert_workspace_dataset(workspace, dataset)
        write_index_source(workspace_id, dataset_id)
        datasets.append(dataset)
    if not datasets:
        raise ValueError(f"输入目录下没有一级漫画文件夹: {parent}")
    save_workspace(workspace)
    return {"workspace": workspace, "dataset": datasets[0], "datasets": datasets}


def register_dataset(
    workspace_id: str,
    root: str,
    kind: str = "frames",
    label: str = "Frame 拆分",
    index_parent: str | None = None,
) -> dict:
    workspace = load_workspace(workspace_id)
    if workspace is None:
        raise FileNotFoundError(f"工作区不存在: {workspace_id}")
    root_path = Path(root).expanduser().resolve()
    parent = index_parent or safe_index_name(root_path.name or f"{kind}_{_short_hash(str(root_path))}")
    if kind == "frames":
        existing = _find_relocatable_frames(workspace, root_path, parent)
        if existing:
            existing["root"] = str(root_path)
            existing["index_parent"] = safe_index_name(parent)
            atomic_write_json(manifest_path(workspace_id, existing["dataset_id"]), existing)
            _upsert_workspace_dataset(workspace, existing)
            save_workspace(workspace)
            write_index_source(workspace_id, existing["dataset_id"])
            return existing
    dataset_id = f"{kind}_{_short_hash(str(root_path))}"
    dataset = _build_manifest(
        workspace_id,
        dataset_id,
        root_path,
        kind,
        label,
        get_dataset(workspace_id, dataset_id),
        parent,
    )
    atomic_write_json(manifest_path(workspace_id, dataset_id), dataset)
    _upsert_workspace_dataset(workspace, dataset)
    save_workspace(workspace)
    write_index_source(workspace_id, dataset_id)
    return dataset


def image_abs(dataset: dict, record: dict) -> Path:
    return Path(dataset["root"]) / Path(record["rel_path"])


def dataset_files(workspace_id: str, dataset_id: str) -> tuple[dict, list[dict]]:
    dataset = get_dataset(workspace_id, dataset_id)
    if dataset is None:
        raise FileNotFoundError(f"数据集不存在: {dataset_id}")
    return dataset, dataset.get("images", [])


def dataset_index_status(workspace_id: str, dataset_id: str) -> dict:
    result = {}
    for model in ("haruka", "clip", "evie", "omnievie"):
        meta = read_json(index_meta_path(workspace_id, dataset_id, model))
        if meta:
            result[model] = meta
    return result


def save_index_meta(workspace_id: str, dataset_id: str, model: str, meta: dict) -> None:
    atomic_write_json(index_meta_path(workspace_id, dataset_id, model), meta)


def is_index_current(workspace_id: str, dataset_id: str, model: str) -> bool:
    dataset = get_dataset(workspace_id, dataset_id)
    meta = read_json(index_meta_path(workspace_id, dataset_id, model))
    if not dataset or not meta or meta.get("fingerprint") != dataset.get("fingerprint"):
        return False
    folder = index_dir(workspace_id, dataset_id, model)
    if model == "haruka":
        return (folder / "tags.json").is_file()
    return (folder / "vectors.lance").exists() or (folder / ("image_embeddings.npy" if model == "clip" else "embeddings.npz")).is_file()


def dir_size(path: Path) -> int:
    if not path.exists():
        return 0
    total = 0
    for item in path.rglob("*"):
        if item.is_file():
            try:
                total += item.stat().st_size
            except OSError:
                pass
    return total


def _crop_relative_path(name: str) -> Path:
    raw = str(name or "").replace("\\", "/").strip("/")
    rel = Path(raw)
    if rel.is_absolute() or ".." in rel.parts:
        raise ValueError(f"非法 text 输出名: {name}")
    return rel


def text_output_dir(name: str) -> Path:
    if name.startswith("@frames/"):
        parts = name.split("/")
        if len(parts) != 3 or any(not re.fullmatch(r"[A-Za-z0-9_.-]+", key) or key in (".", "..") for key in parts[1:]):
            raise ValueError("无效的 Frame 输出编号")
        dataset = get_dataset(parts[1], parts[2])
        if not dataset or dataset.get("type") != "frames":
            raise ValueError("找不到已登记的 Frame 输出目录")
        return Path(dataset["root"]).resolve().parent / "text"
    root = CROP_ROOT.resolve()
    candidate = (CROP_ROOT / _crop_relative_path(name)).resolve()
    if not candidate.is_relative_to(root):
        raise ValueError(f"text 输出越界: {name}")
    return candidate


def text_manifest_path(name: str) -> Path:
    return text_output_dir(name) / "text_manifest.json"


def list_text_outputs() -> list[dict]:
    root = CROP_ROOT.resolve()
    directories = {p.parent: p.parent.relative_to(root).as_posix()
                   for p in root.rglob("text_manifest.json") if p.parent.name == "text"}
    for workspace in list_workspaces():
        for ds in workspace.get("datasets", []):
            if ds["type"] != "frames" or not ds.get("root"):
                continue
            directory = Path(ds["root"]).resolve().parent / "text"
            if not directory.is_relative_to(root) and (directory / "text_manifest.json").is_file():
                directories[directory] = f"@frames/{workspace['id']}/{ds['id']}"
    outputs = []
    for text_dir, name in directories.items():
        manifest = text_dir / "text_manifest.json"
        data = read_json(manifest)
        if not data:
            continue
        script = script_path_for_text(name)
        outputs.append(
            {
                "name": name,
                "label": str(text_dir) if name.startswith("@frames/") else name,
                "path": str(text_dir),
                "source_dataset_id": data.get("source_dataset_id", ""),
                "workspace_id": data.get("workspace_id", ""),
                "image_count": data.get("image_count", 0),
                "text_count": data.get("text_count", 0),
                "script_exists": script.exists(),
                "script_url": f"/api/manga/scripts/{quote(name, safe='')}" if script.exists() else "",
                "updated_at": time.strftime("%Y-%m-%d %H:%M:%S", time.localtime(manifest.stat().st_mtime)),
            }
        )
    outputs.sort(key=lambda item: item["updated_at"], reverse=True)
    return outputs


def script_path_for_text(name: str) -> Path:
    text_dir = text_output_dir(name)
    return text_dir.parent / "script" / "script.json"


def load_script(name: str):
    return read_json(script_path_for_text(name))


def script_preview(name: str) -> dict | None:
    """Return only a short sample in the reading order already saved by OCR."""
    path = script_path_for_text(name)
    if not path.is_file():
        return None
    with path.open(encoding="utf-8") as handle:
        script = json.load(handle)
    excerpts = []
    for page in script.get("images", []):
        rows = page.get("texts") or ({"text": text} for text in (page.get("plain_text") or "").splitlines())
        width, height = page.get("source_width") or 0, page.get("source_height") or 0
        lines, boxes = [], []
        for row in rows:
            line = " ".join((row.get("text") or "").split())
            if line:
                lines.append(line if len(line) <= 140 else line[:139] + "…")
                box = row.get("box")
                region = None
                if (width > 0 and height > 0 and isinstance(box, list) and len(box) == 4
                        and all(isinstance(n, (int, float)) and math.isfinite(n) for n in box)):
                    x, y, r, b = (max(0, min(n, edge)) for n, edge in zip(box, (width, height, width, height)))
                    if r > x and b > y:
                        region = [x, y, r, b]
                boxes.append(region)
            if len(lines) == 2:
                break
        if lines:
            ids = (script.get("workspace_id"), script.get("source_dataset_id"), page.get("image_id"))
            url = "/media/" + "/".join(quote(key, safe="") for key in ids) + "/preview" if all(ids) else ""
            excerpts.append({"source": page.get("source_rel_path", ""), "lines": lines, "boxes": boxes,
                             "width": width, "height": height, "preview_url": url})
        if len(excerpts) == 3:
            break
    return {"path": str(path.resolve()), "image_count": script.get("image_count", 0),
            "text_count": script.get("text_count", 0), "excerpts": excerpts}


def _manga_index_size() -> int:
    total = 0
    seen = set()
    for workspace in list_workspaces():
        for dataset in workspace.get("datasets", []):
            dataset_id = dataset.get("id")
            if not dataset_id or dataset_id in seen:
                continue
            seen.add(dataset_id)
            total += dir_size(INDEX_ROOT / index_parent_for(workspace.get("id", ""), dataset_id))
    return total


def disk_info() -> dict:
    usage = shutil.disk_usage(OUTPUT_ROOT)
    return {
        "total": usage.total,
        "used": usage.used,
        "free": usage.free,
        "output_size": dir_size(OUTPUT_ROOT),
        "workspace_size": dir_size(WORKSPACE_ROOT),
        "job_size": dir_size(JOB_ROOT),
        "export_size": dir_size(EXPORT_ROOT),
        "temp_size": dir_size(TEMP_BASE),
        "index_size": _manga_index_size(),
        "trt_size": dir_size(TRT_ROOT),
    }


def cleanup_temp() -> int:
    if not TEMP_ROOT.exists():
        return 0
    freed = dir_size(TEMP_ROOT)
    for item in TEMP_ROOT.glob("*"):
        if item.is_dir():
            shutil.rmtree(item, ignore_errors=True)
        else:
            item.unlink(missing_ok=True)
    return freed


def cleanup_jobs() -> int:
    if not JOB_ROOT.exists():
        return 0
    freed = 0
    now = time.time()
    for item in JOB_ROOT.glob("*"):
        try:
            if now - item.stat().st_mtime > 7 * 86400:
                if item.is_dir():
                    freed += dir_size(item)
                    shutil.rmtree(item, ignore_errors=True)
                else:
                    freed += item.stat().st_size
                    item.unlink(missing_ok=True)
        except OSError:
            pass
    return freed


def cleanup_workspace(workspace_id: str) -> int:
    if not workspace_id or not re.fullmatch(r"[A-Za-z0-9_-]+", workspace_id):
        raise ValueError("工作区编号无效")
    path = workspace_dir(workspace_id)
    if not path.exists():
        return 0
    freed = dir_size(path)
    workspace = load_workspace(workspace_id) or {}
    parents = {
        index_parent_for(workspace_id, dataset["id"])
        for dataset in workspace.get("datasets", [])
    }
    shutil.rmtree(path, ignore_errors=True)
    for parent in parents:
        freed += _release_index(parent)
    return freed


def _release_index(parent):
    # The same source can be registered in both individual and multi-manga workspaces.
    for ws in list_workspaces():
        for ds in ws.get("datasets", []):
            if index_parent_for(ws["id"], ds["id"]) == parent:
                write_index_source(ws["id"], ds["id"])
                return 0
    path = (INDEX_ROOT / parent).resolve()
    if path.parent != INDEX_ROOT.resolve():
        raise ValueError("索引目录无效")
    size = dir_size(path)
    shutil.rmtree(path, ignore_errors=True)
    return size


def relocate_dataset(workspace_id: str, dataset_id: str, new_root: str) -> dict:
    dataset = get_dataset(workspace_id, dataset_id)
    if dataset is None:
        raise FileNotFoundError(f"数据集不存在: {dataset_id}")
    root = Path(new_root).expanduser().resolve()
    if not root.is_dir():
        raise FileNotFoundError(f"新目录不存在: {root}")
    missing = [record["rel_path"] for record in dataset.get("images", []) if not (root / record["rel_path"]).is_file()]
    if missing:
        raise FileNotFoundError(f"新目录缺少 {len(missing)} 个原图，例如: {missing[0]}")
    dataset["root"] = str(root)
    dataset["updated_at"] = time.strftime("%Y-%m-%d %H:%M:%S")
    atomic_write_json(manifest_path(workspace_id, dataset_id), dataset)
    workspace = load_workspace(workspace_id) or {}
    if dataset.get("type") == "source":
        workspace["source_root"] = str(root)
    _upsert_workspace_dataset(workspace, dataset)
    save_workspace(workspace)
    write_index_source(workspace_id, dataset_id)
    return dataset


def delete_dataset(workspace_id: str, dataset_id: str) -> int:
    if not all(isinstance(key, str) and re.fullmatch(r"[A-Za-z0-9_-]+", key) for key in (workspace_id, dataset_id)):
        raise ValueError("工作区或数据集编号无效")
    if not get_dataset(workspace_id, dataset_id):
        return 0
    path = dataset_dir(workspace_id, dataset_id)
    parent = index_parent_for(workspace_id, dataset_id)
    freed = dir_size(path)
    shutil.rmtree(path, ignore_errors=True)
    workspace = load_workspace(workspace_id)
    if workspace:
        workspace["datasets"] = [d for d in workspace.get("datasets", []) if d["id"] != dataset_id]
        save_workspace(workspace)
    return freed + _release_index(parent)


def basket_path(basket_id: str) -> Path:
    safe = _safe_name(basket_id, "default")
    return BASKET_ROOT / f"{safe}.json"


def load_basket(basket_id: str) -> dict:
    payload = read_json(basket_path(basket_id), None)
    if payload is None:
        payload = {
            "basket_id": _safe_name(basket_id, "default"),
            "created_at": time.strftime("%Y-%m-%d %H:%M:%S"),
            "updated_at": time.strftime("%Y-%m-%d %H:%M:%S"),
            "items": [],
        }
    return payload


def save_basket(basket: dict) -> None:
    basket["updated_at"] = time.strftime("%Y-%m-%d %H:%M:%S")
    atomic_write_json(basket_path(basket["basket_id"]), basket)


def add_candidate(
    basket_id: str,
    workspace_id: str,
    dataset_id: str,
    image_id: str,
    rel_path: str,
    context: dict,
    preview_url: str = "",
) -> dict:
    basket = load_basket(basket_id)
    item = next(
        (entry for entry in basket["items"] if (entry["workspace_id"], entry["dataset_id"], entry["image_id"])
         == (workspace_id, dataset_id, image_id)),
        None,
    )
    if item is None:
        item = {
            "workspace_id": workspace_id,
            "dataset_id": dataset_id,
            "image_id": image_id,
            "rel_path": rel_path,
            "preview": preview_url,
            "contexts": [],
        }
        basket["items"].append(item)
    item["contexts"].append(context)
    save_basket(basket)
    return basket


def remove_candidate(basket_id: str, dataset_id: str, image_id: str, workspace_id: str | None = None) -> dict:
    basket = load_basket(basket_id)
    basket["items"] = [
        item
        for item in basket["items"]
        if not (item["dataset_id"] == dataset_id and item["image_id"] == image_id
                and (workspace_id is None or item["workspace_id"] == workspace_id))
    ]
    save_basket(basket)
    return basket


def clear_basket(basket_id: str) -> dict:
    basket = load_basket(basket_id)
    basket["items"] = []
    save_basket(basket)
    return basket


def export_basket(basket_id: str, workspace_lookup, output_dir: str | None = None) -> dict:
    basket = load_basket(basket_id)
    if output_dir:
        export_dir = Path(output_dir).expanduser().resolve()
        if export_dir.exists() and not export_dir.is_dir():
            raise NotADirectoryError(f"导出目标不是文件夹: {export_dir}")
    else:
        export_dir = EXPORT_ROOT / _safe_name(basket_id, "default") / time.strftime("%Y%m%d_%H%M%S")
    export_dir.mkdir(parents=True, exist_ok=True)
    exported = []
    used = set()
    for item in basket["items"]:
        workspace = workspace_lookup(item.get("workspace_id"))
        dataset = get_dataset(item["workspace_id"], item["dataset_id"]) if workspace else None
        if not dataset:
            continue
        record = next((r for r in dataset["images"] if r["id"] == item["image_id"]), None)
        if not record:
            continue
        source = image_abs(dataset, record)
        if not source.exists():
            continue
        target = export_dir / Path(record["rel_path"])
        if target in used:
            target = export_dir / item["workspace_id"] / item["dataset_id"] / record["rel_path"]
        while target in used:
            target = target.with_name("_" + target.name)
        used.add(target)
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(source, target)
        exported.append(
            {
                "source": str(source),
                "exported": str(target),
                "workspace_id": item["workspace_id"],
                "dataset_id": item["dataset_id"],
                "image_id": item["image_id"],
                "contexts": item.get("contexts", []),
            }
        )
    manifest = {
        "basket_id": basket["basket_id"],
        "exported_at": time.strftime("%Y-%m-%d %H:%M:%S"),
        "count": len(exported),
        "directory": str(export_dir),
        "items": exported,
    }
    atomic_write_json(export_dir / "manifest.json", manifest)
    return manifest
