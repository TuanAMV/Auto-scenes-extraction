"""Input discovery, enqueue and paged results for editable image workflows."""

import json
import math
import shutil
from pathlib import Path, PureWindowsPath
from threading import Lock
from uuid import uuid4
from flask import Blueprint, request, jsonify, abort, send_file
from . import storage
from .config import PRESET_ROOT
from .presets import sanitize_name
from .image_routes import RUNS, asset, checked_id, read_image
from ..image_workflows.graph import CATALOG, compile_graph
from ..image_workflows.graph_batch import output_name

bp = Blueprint("studio_graphs", __name__, url_prefix="/api/manga/image/graph")
EXTENSIONS = {".png", ".jpg", ".jpeg", ".webp", ".bmp", ".tif", ".tiff"}
_preset_lock = Lock()


def workflow_file(name):
    if (not isinstance(name, str) or not name or name != sanitize_name(name)
            or PureWindowsPath(name + ".json").is_reserved()):
        raise ValueError("请输入有效的工作流名称，不能包含路径或文件名保留字符。")
    return PRESET_ROOT / "workflows" / (name + ".json")


def workflow_template(raw):
    # Older saved graphs keep their wiring when a retired denoiser is re-opened.
    if isinstance(raw, dict) and isinstance(raw.get("nodes"), list):
        for node in raw["nodes"]:
            if (isinstance(node, dict) and node.get("type") == "denoise"
                    and isinstance(node.get("params"), dict) and node["params"].get("method") == "bilateral"):
                node["params"]["method"] = "profile"
    graph, _ = compile_graph(raw, template=True)
    positions = raw.get("positions", {})
    cards = {"external", "output", *(n["id"] for n in graph["nodes"])}
    if not isinstance(positions, dict):
        raise ValueError("节点布局无效。")
    layout = {}
    for key, point in positions.items():
        if key not in cards:
            continue
        if not isinstance(point, dict) or not all(
            type(point.get(axis)) in (int, float) and math.isfinite(point[axis])
            and abs(point[axis]) <= 1_000_000 for axis in ("x", "y")
        ):
            raise ValueError("节点坐标无效。")
        layout[key] = {axis: point[axis] for axis in ("x", "y")}
    # Compilation orders nodes for execution. Retain the user's editor order on disk.
    nodes = {n["id"]: n for n in graph["nodes"]}
    return {**graph, "nodes": [nodes[n["id"]] for n in raw["nodes"]], "positions": layout}


@bp.get("/presets")
def list_workflows():
    folder = PRESET_ROOT / "workflows"
    folder.mkdir(parents=True, exist_ok=True)
    return jsonify(names=sorted((p.stem for p in folder.glob("*.json") if p.is_file()), key=str.casefold))


@bp.get("/presets/<name>")
def read_workflow(name):
    path = workflow_file(name)
    if not path.is_file():
        return jsonify(error="找不到该工作流预设。"), 404
    return jsonify(graph=workflow_template(storage.read_json(path)))


@bp.post("/presets")
def export_workflow():
    data = request.get_json()
    if not isinstance(data, dict):
        raise ValueError("工作流预设格式无效。")
    path = workflow_file(data.get("name"))
    graph = workflow_template(data.get("graph"))
    with _preset_lock:
        if path.exists() and data.get("overwrite") is not True:
            return jsonify(error="已有同名工作流。"), 409
        storage.atomic_write_json(path, graph)
    return jsonify(name=path.stem, path=str(path))


@bp.errorhandler(ValueError)
def invalid(exc):
    return jsonify(error=str(exc)), 400


def registered_masks(root, ws=None, ds=None):
    folder = root.parent / "masks"
    meta = storage.read_json(folder / "manifest.json") or {}
    if not meta:
        return {}
    if ws is None:
        ws, ds = meta.get("workspace_id"), meta.get("dataset_id")
        if not ws or not ds:
            return {}
        data = storage.get_dataset(checked_id(ws), checked_id(ds)) or {}
        if data.get("type") != "frames" or Path(data.get("root", "")).resolve() != root:
            return {}
    if (ws, ds) != (meta.get("workspace_id"), meta.get("dataset_id")):
        return {}
    result = {}
    for item in meta.get("items", []):
        mask = (folder / item["mask"]).resolve()
        source = (root / item["source"]).resolve()
        if (source.is_relative_to(root.resolve()) and mask.is_relative_to(folder.resolve())
                and storage.mask_matches(source, mask, item)):
            result[source] = mask
    return result


def candidate_inputs(spec):
    basket = storage.load_basket(checked_id(spec.get("basket", "default")))
    selected = spec.get("selected")
    if selected is not None and (
        not isinstance(selected, list)
        or not all(
            isinstance(k, list) and len(k) == 3 and all(isinstance(v, str) for v in k)
            for k in selected
        )
    ):
        raise ValueError("候选选择无效。")
    keys = None if selected is None else {tuple(k) for k in selected}
    datasets = {}
    rows = []
    for item in basket.get("items", []):
        ws, ds, im = (item.get(k) for k in ("workspace_id", "dataset_id", "image_id"))
        if keys is not None and (ws, ds, im) not in keys:
            continue
        if (ws, ds) not in datasets:
            data = storage.get_dataset(checked_id(ws), checked_id(ds)) or {}
            root = Path(data.get("root", "")).resolve()
            mapped = (
                registered_masks(root, ws, ds) if data.get("type") == "frames" else {}
            )
            datasets[ws, ds] = (
                root,
                {r["id"]: r["rel_path"] for r in data.get("images", [])},
                mapped,
            )
        root, records, masks = datasets[ws, ds]
        rel = records.get(im)
        row = {
            "label": rel or item.get("rel_path") or str(im),
            "candidate": [ws, ds, im],
        }
        if not rel:
            row["error"] = "候选对应的原图记录已不存在。"
        else:
            path = (root / rel).resolve()
            if not path.is_relative_to(root):
                raise ValueError("候选路径超出数据集。")
            row["path"] = str(path)
            mask = masks.get(path)
            if mask and mask.is_file():
                row["frame_mask"] = str(mask)
        rows.append(row)
    if keys is not None and keys != {tuple(r["candidate"]) for r in rows}:
        raise ValueError("候选片单已变化，请重新选择。")
    if not rows:
        raise ValueError("请先加入或选择候选图片。")
    return rows


def batch_inputs(spec):
    mode = spec.get("mode")
    if mode == "candidates":
        return candidate_inputs(spec)
    if mode != "folder":
        raise ValueError("批量输入来源无效。")
    raw = spec.get("path")
    if not isinstance(raw, str) or not raw.strip():
        raise ValueError("请选择输入文件夹。")
    root = Path(raw.strip()).expanduser().resolve()
    if not root.is_dir():
        raise ValueError("找不到输入文件夹。")
    recursive = spec.get("recursive", True)
    if type(recursive) is not bool:
        raise ValueError("recursive 必须为布尔值。")
    files = root.rglob("*") if recursive else root.iterdir()
    rows = [
        {"label": p.relative_to(root).as_posix(), "path": str(p)}
        for p in files
        if p.suffix.lower() in EXTENSIONS
        and p.is_file()
        and (root.is_relative_to(RUNS) or not p.is_relative_to(RUNS))
    ]
    for parent in (root, *root.parents):
        if (parent.parent / "masks/manifest.json").is_file():
            masks = registered_masks(parent)
            if masks:
                for row in rows:
                    mask = masks.get(Path(row["path"]))
                    if mask and mask.is_file():
                        row["frame_mask"] = str(mask)
                break
    if not rows:
        raise ValueError("文件夹内没有支持的图像。")
    return sorted(rows, key=lambda r: r["label"].casefold())


@bp.get("/catalog")
def catalog():
    return jsonify(CATALOG)


@bp.post("/presets/validate")
def validate_template():
    return jsonify(graph=workflow_template(request.get_json() or {}))


@bp.post("/validate")
def validate():
    graph, _ = compile_graph(request.get_json() or {})
    return jsonify(graph=graph)


@bp.post("/inputs")
def preview_inputs():
    spec = request.get_json() or {}
    if not isinstance(spec, dict):
        raise ValueError("输入来源无效。")
    rows = batch_inputs(spec)
    return jsonify(total=len(rows), examples=[r["label"] for r in rows[:8]])


@bp.post("/run")
def submit():
    from .app import _jobs, _search

    graph, required = compile_graph(json.loads(request.form.get("graph", "{}")))
    spec = json.loads(request.form.get("input_spec", "{}"))
    if not isinstance(spec, dict):
        raise ValueError("输入来源格式无效。")
    if _jobs.current():
        return jsonify(error="已有任务在运行。"), 409
    uploads = {}
    if spec.get("mode") == "single":
        item = {"label": "generation"}
        if "source" in required:
            if "source" in request.files:
                file = request.files["source"]
                uploads["source"] = read_image(file)
                item["label"] = Path(file.filename or "image").name
            elif spec.get("asset"):
                src = asset(spec["asset"])
                item.update(path=str(src / "source.png"), label="source")
                if (src / "frame_mask.png").exists():
                    item["frame_mask"] = str(src / "frame_mask.png")
            else:
                raise ValueError("请给原图输入选择一张图片。")
        rows = [item]
    else:
        if "source" not in required:
            raise ValueError("批处理需要把批次原图连接到一个节点。")
        rows = batch_inputs(spec)
    for port, label in (("reference", "参考图"), ("mask", "黑白遮罩")):
        if port in required:
            if port not in request.files:
                raise ValueError(f"请上传{label}。")
            uploads[port] = read_image(
                request.files[port], "L" if port == "mask" else None
            )
    folder = RUNS / uuid4().hex
    (folder / "items").mkdir(parents=True)
    try:
        (folder / "images").mkdir()
        for port, img in uploads.items():
            path = folder / (port + ".png")
            img.save(path)
            if port == "source":
                rows[0]["path"] = str(path)
        storage.atomic_write_json(folder / "graph.json", graph)
        storage.atomic_write_json(folder / "inputs.json", rows)
        _search.unload()
        job = _jobs.start("image_workflow", {"run": folder.name, "graph": True})
    except RuntimeError as exc:
        shutil.rmtree(folder)
        return jsonify(error=str(exc)), 409
    except Exception:
        shutil.rmtree(folder)
        raise
    return jsonify(job=job, run=folder.name, total=len(rows))


def run_folder(key):
    import re

    if (
        not re.fullmatch("[0-9a-f]{32}", key)
        or not (RUNS / key / "graph.json").is_file()
    ):
        abort(404)
    return RUNS / key


@bp.get("/<key>/results")
def results(key):
    folder = run_folder(key)
    inputs = storage.read_json(folder / "inputs.json", [])
    page = max(0, request.args.get("page", 0, type=int))
    rows = []
    for i in range(page * 24, min((page + 1) * 24, len(inputs))):
        record = storage.read_json(folder / "items" / f"{i}.json") or dict(
            index=i, label=inputs[i]["label"], status="pending"
        )
        rows.append(
            {
                k: record[k]
                for k in ("index", "label", "status", "size", "seconds", "error")
                if k in record
            }
        )
    return jsonify(
        items=rows,
        total=len(inputs),
        summary=storage.read_json(folder / "report.json"),
        directory=str(folder / "images"),
    )


@bp.get("/<key>/recipe")
def recipe(key):
    return send_file(
        run_folder(key) / "graph.json",
        as_attachment=True,
        download_name="workflow.json",
    )


@bp.get("/<key>/file/<int:index>")
def result(key, index):
    folder = run_folder(key)
    row = storage.read_json(folder / "items" / f"{index}.json")
    if not row or row["status"] != "complete":
        abort(404)
    return send_file(folder / "images" / output_name(index, row["label"]))
