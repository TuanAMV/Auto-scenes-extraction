"""Studio layer candidates and scoped See-through exports."""

import re
from pathlib import Path
from uuid import uuid4

from flask import Blueprint, abort, jsonify, request, send_file

from . import storage
from .config import OUTPUT_ROOT, ROOT
from .image_graph_routes import candidate_inputs, output_name
from .image_routes import RUNS, asset, checked_id

bp = Blueprint("studio_layers", __name__, url_prefix="/api/manga/layers")
BASE = OUTPUT_ROOT / "layers"
DEFAULTS = {
    "resolution": 768,
    "depth_resolution": 768,
    "inference_steps": 30,
    "seed": 42,
    "tblr_split": False,
    "low_vram": False,
}


@bp.errorhandler(ValueError)
def invalid(exc):
    return jsonify(error=str(exc)), 400


def workflow_output(run, index=None):
    if not isinstance(run, str) or not re.fullmatch(r"[0-9a-f]{32}", run):
        raise ValueError("工作流结果编号无效。")
    folder = RUNS / run
    if index is None:
        path = folder / "result.png"
        task = storage.read_json(folder / "options.json", {}).get("task", "")
        label = {
            "colorize": "上色",
            "cutout": "抠图",
            "enhance": "超分降噪",
            "scene": "扩图",
            "clean": "修补",
            "head": "补头顶",
            "both": "修补扩图",
            "lines": "去效果线",
            "descreen": "去网点",
        }.get(task, "图像工作流")
        key, label = run, f"{label} · {run[:8]}"
        preview = f"/api/manga/image/result/{run}/result.png"
    else:
        if type(index) is not int or index < 0:
            raise ValueError("批次图片编号无效。")
        row = storage.read_json(folder / "items" / f"{index}.json", {})
        if row.get("status") != "complete":
            raise ValueError("该批次图片尚未完成。")
        label = row["label"]
        path = folder / "images" / output_name(index, label)
        key = f"{run}-{index}"
        preview = f"/api/manga/image/graph/{run}/file/{index}"
    if not path.is_file():
        raise ValueError("找不到工作流成图。")
    return path, {
        "key": key,
        "label": label,
        "preview": preview,
        "run": run,
        "index": index,
    }


def candidate_dir():
    basket = checked_id(request.args.get("basket", "default"))
    return BASE / "candidates" / basket


@bp.get("/candidates")
def list_candidates():
    files = sorted(
        candidate_dir().glob("*.json"), key=lambda p: p.stat().st_mtime, reverse=True
    )
    return jsonify(items=[storage.read_json(p) for p in files])


@bp.post("/candidates")
def add_candidate():
    data = request.get_json()
    _, item = workflow_output(data.get("run"), data.get("index"))
    storage.atomic_write_json(candidate_dir() / (item["key"] + ".json"), item)
    return jsonify(item=item)


@bp.delete("/candidates/<key>")
def remove(key):
    (candidate_dir() / (checked_id(key) + ".json")).unlink(missing_ok=True)
    return jsonify(ok=True)


def settings(data):
    if not isinstance(data, dict) or data.keys() - DEFAULTS.keys():
        raise ValueError("分层参数无效。")
    opts = DEFAULTS | {k: v for k, v in data.items() if k in DEFAULTS}
    for key in ("resolution", "depth_resolution", "inference_steps", "seed"):
        if type(opts[key]) is not int:
            raise ValueError("分辨率、步数和种子必须为整数。")
    if opts["resolution"] not in (512, 768, 1024, 1280) or opts[
        "depth_resolution"
    ] not in (-1, 512, 768, 1024, 1280):
        raise ValueError("分辨率无效。")
    if not 4 <= opts["inference_steps"] <= 80 or not 0 <= opts["seed"] < 2**32:
        raise ValueError("步数或种子超出可用范围。")
    if any(type(opts[k]) is not bool for k in ("tblr_split", "low_vram")):
        raise ValueError("分层选项无效。")
    return opts


@bp.post("/run")
def submit():
    from .app import _jobs, _search

    data = request.get_json()
    opts = settings(data.get("options", {}))
    if "asset" in data:
        path = asset(checked_id(data["asset"])) / "source.png"
        label = str(data.get("label") or "本地图片")[:180]
    elif "candidate" in data:
        row = candidate_inputs(
            {"basket": candidate_dir().name, "selected": [data["candidate"]]}
        )[0]
        if not row.get("path") or not Path(row["path"]).is_file():
            raise ValueError("候选原图已不存在。")
        path, label = Path(row["path"]), row["label"]
    else:
        item = storage.read_json(
            candidate_dir() / (checked_id(data.get("key")) + ".json")
        )
        if not item:
            raise ValueError("请选择分层候选。")
        path, item = workflow_output(item["run"], item["index"])
        label = item["label"]
    run = uuid4().hex
    _search.unload()
    try:
        job = _jobs.start(
            "layers",
            {
                "run": run,
                "source": str(path),
                "label": label,
                "options": opts,
                "basket": candidate_dir().name,
            },
        )
    except RuntimeError as exc:
        return jsonify(error=str(exc)), 409
    return jsonify(run=run, job=job)


def manifest(run):
    if not re.fullmatch("[0-9a-f]{32}", run):
        abort(404)
    folder = BASE / "runs" / run
    data = storage.read_json(folder / "result.json")
    if not data:
        abort(404)
    return folder, data


@bp.get("/result/<run>")
def result(run):
    _, data = manifest(run)
    return jsonify(
        label=data["label"],
        size=data["source_size"],
        seconds=data["elapsed_seconds"],
        layers=[
            {"name": l["name"], "z": l["z"], "url": f"{request.path}/layer-{i}"}
            for i, l in enumerate(data["layers"])
        ],
        files={
            k: f"{request.path}/{k}"
            for k in ("original", "composite", "psd", "model_psd", "metadata", "layers_json")
            if data["outputs"].get(k)
        },
        psd_error=data.get("psd_error"),
    )


@bp.get("/recent")
def recent():
    basket = candidate_dir().name
    records = sorted(
        (BASE / "runs").glob("*/result.json"),
        key=lambda p: p.stat().st_mtime,
        reverse=True,
    )
    items = []
    for record in records:
        data = storage.read_json(record)
        if data and data.get("basket", "default") == basket:
            items.append({"run": record.parent.name, "label": data["label"]})
        if len(items) == 30:
            break
    return jsonify(items=items)


@bp.get("/result/<run>/<name>")
def download(run, name):
    folder, data = manifest(run)
    if match := re.fullmatch(r"layer-(\d{1,5})", name):
        index = int(match[1])
        if index >= len(data["layers"]):
            abort(404)
        target = data["layers"][index]["file"]
    elif name in ("original", "composite", "psd", "model_psd", "metadata", "layers_json"):
        target = data["outputs"].get(name)
    else:
        abort(404)
    path = (ROOT / target).resolve() if target else None
    if not path or not path.is_relative_to(folder.resolve()) or not path.is_file():
        abort(404)
    return send_file(path, as_attachment=name in ("psd", "model_psd", "metadata", "layers_json"))
