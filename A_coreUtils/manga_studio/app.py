"""Manga Studio Flask 应用。"""

from __future__ import annotations

import os
from pathlib import Path

from flask import (
    Flask,
    Response,
    jsonify,
    redirect,
    render_template,
    request,
    send_file,
)

from A_coreUtils import runtime
from A_coreUtils.path_resolver import PROJECT_ROOT as ROOT, STATIC_DIR, TEMPLATES_DIR

from . import presets, storage
from .parameters import ParameterError, flag, mapping, numeric, pick, vector_options
from .config import (
    MANGA_TAG_CATEGORIES,
    MIN_FREE_BYTES,
    MODEL_LABELS,
    RTDETR_ONNX,
    SEARCH_CAPABILITIES,
    YOLO_BALLOON_MODEL,
    model_available,
)
from .image_graph_routes import bp as image_graph_routes
from .image_routes import bp as image_workflow_routes
from .layer_routes import bp as layer_routes
from .jobs import get_job_manager
from .search_engine import SearchEngine, SearchError

app = Flask(__name__, template_folder=str(TEMPLATES_DIR), static_folder=str(STATIC_DIR), static_url_path="/static")
app.config["JSON_AS_ASCII"] = False

app.register_blueprint(image_workflow_routes)
app.register_blueprint(image_graph_routes)
app.register_blueprint(layer_routes)

_jobs = get_job_manager()
_search = SearchEngine()


def _err(message: str, status: int = 400):
    return jsonify({"success": False, "error": str(message)}), status


@app.errorhandler(ParameterError)
def invalid_parameter(error):
    return _err(str(error))


def _job_running() -> bool:
    return _jobs.current() is not None


def _workspace_lookup(workspace_id: str | None):
    if not workspace_id:
        return None
    return storage.load_workspace(workspace_id)


def _dataset_payload(workspace_id: str, dataset: dict) -> dict:
    return {
        **dataset,
        "indexes": storage.dataset_index_status(workspace_id, dataset["dataset_id"]),
    }


# ---------------------------------------------------------------------------
# Pages / lazy partials
# ---------------------------------------------------------------------------

@app.get("/")
def root():
    return redirect("/manga-studio")


@app.get("/manga-studio")
def manga_studio():
    return render_template("Manga_studio.html")


@app.get("/api/manga/ui/page/<name>")
def ui_page(name: str):
    allowed = {"vectorize", "search", "frames", "script", "image", "layers", "storage"}
    if name not in allowed:
        return _err("未知页面", 404)
    prefer_cuda = runtime.enabled(runtime.MODELS) and not runtime.inventory("py_trt", runtime.MODELS)["ready"]
    return render_template(f"manga_studio/_{name}.html", prefer_cuda=prefer_cuda)


# ---------------------------------------------------------------------------
# Browse / pick
# ---------------------------------------------------------------------------

@app.get("/browse")
def browse():
    path = request.args.get("path") or str(ROOT)
    current = Path(path).expanduser().resolve()
    if not current.exists():
        current = ROOT
    dirs = []
    files = []
    try:
        for item in sorted(current.iterdir(), key=lambda p: p.name.lower()):
            if item.name.startswith("."):
                continue
            if item.is_dir():
                dirs.append({"name": item.name, "path": str(item)})
            elif item.suffix.lower() in {".jpg", ".jpeg", ".png", ".webp"}:
                files.append({"name": item.name, "path": str(item)})
    except OSError as exc:
        return _err(str(exc), 500)
    parent = str(current.parent) if current.parent != current else None
    return jsonify({"success": True, "path": str(current), "parent": parent, "dirs": dirs, "files": files})


@app.post("/pick_directory")
@app.post("/api/pick_directory")
def pick_directory():
    try:
        import tkinter as tk
        from tkinter import filedialog

        root = tk.Tk()
        root.withdraw()
        root.attributes("-topmost", True)
        selected = filedialog.askdirectory(title="选择漫画文件夹")
        root.destroy()
        if selected:
            return jsonify({"success": True, "path": os.path.normpath(selected)})
        return jsonify({"success": False, "message": "未选择目录"})
    except Exception as exc:  # noqa: BLE001
        return _err(str(exc), 500)


@app.post("/pick_file")
@app.post("/api/pick_file")
def pick_file():
    try:
        import tkinter as tk
        from tkinter import filedialog

        root = tk.Tk()
        root.withdraw()
        root.attributes("-topmost", True)
        selected = filedialog.askopenfilename(
            title="选择查询图片",
            filetypes=[("Images", "*.jpg *.jpeg *.png *.webp"), ("All files", "*.*")],
        )
        root.destroy()
        if selected:
            return jsonify({"success": True, "path": os.path.normpath(selected)})
        return jsonify({"success": False, "message": "未选择图片"})
    except Exception as exc:  # noqa: BLE001
        return _err(str(exc), 500)


# ---------------------------------------------------------------------------
# Workspaces / datasets
# ---------------------------------------------------------------------------

@app.get("/api/manga/workspaces")
def list_workspaces():
    workspaces = storage.list_workspaces()
    for workspace in workspaces:
        workspace["datasets"] = [
            _dataset_payload(workspace["id"], storage.get_dataset(workspace["id"], item["id"]))
            for item in workspace.get("datasets", [])
            if storage.get_dataset(workspace["id"], item["id"]) is not None
        ]
    return jsonify({"success": True, "workspaces": workspaces})


@app.post("/api/manga/scan")
def scan_workspace():
    payload = request.get_json(silent=True) or {}
    source = (payload.get("path") or "").strip()
    if not source:
        return _err("缺少目录路径")
    try:
        root = Path(source).expanduser().resolve()
        if not root.exists() or not root.is_dir():
            raise FileNotFoundError(f"目录不存在: {root}")
        frames_root = root
        frame_manifest = storage.read_json(root / "frames_manifest.json")
        if not frame_manifest:
            candidate = root / "frames"
            candidate_manifest = storage.read_json(candidate / "frames_manifest.json")
            if candidate_manifest:
                frames_root = candidate
                frame_manifest = candidate_manifest
        if frame_manifest:
            workspace_id = frame_manifest.get("workspace_id")
            workspace = storage.load_workspace(workspace_id)
            if workspace is None:
                raise FileNotFoundError(f"Frame 输出对应的文件夹记录不存在: {workspace_id}")
            source_id = frame_manifest.get("source_dataset_id")
            source_ds = storage.get_dataset(workspace_id, source_id) if source_id else None
            base_parent = (
                storage.index_parent_for(workspace_id, source_id)
                if source_ds
                else storage.safe_index_name(Path(workspace.get("source_root", workspace_id)).name or workspace_id)
            )
            dataset = storage.register_dataset(
                workspace_id,
                str(frames_root),
                "frames",
                f"Frame 拆分（裁切格子） · {source_ds.get('label', workspace_id) if source_ds else workspace_id}",
                index_parent=storage.safe_index_name(f"{base_parent}__frames"),
            )
            workspace = storage.load_workspace(workspace_id)
            detected_type = "frames"
        else:
            if any((root / name).exists() for name in ("frames", "text", "masks", "script")):
                raise ValueError("这是漫画输出父目录，不是原图目录；请选择 frames 输出目录，或选择真正的漫画文件夹")
            result = storage.scan_source(source, payload.get("name"), payload.get("label"))
            workspace = result["workspace"]
            dataset = result["dataset"]
            detected_type = "source"
        return jsonify(
            {
                "success": True,
                "detected_type": detected_type,
                "workspace": workspace,
                "dataset": _dataset_payload(workspace["id"], dataset),
            }
        )
    except Exception as exc:  # noqa: BLE001
        return _err(str(exc), 500)


@app.get("/api/manga/workspace/<workspace_id>")
def get_workspace(workspace_id: str):
    workspace = storage.load_workspace(workspace_id)
    if workspace is None:
        return _err("工作区不存在", 404)
    datasets = []
    for item in workspace.get("datasets", []):
        dataset = storage.get_dataset(workspace_id, item["id"])
        if dataset:
            datasets.append(_dataset_payload(workspace_id, dataset))
    workspace = dict(workspace)
    workspace["datasets"] = datasets
    return jsonify({"success": True, "workspace": workspace})


@app.post("/api/manga/datasets/register")
def register_dataset():
    payload = request.get_json(silent=True) or {}
    workspace_id = payload.get("workspace_id")
    root = (payload.get("root") or "").strip()
    if not workspace_id or not root:
        return _err("缺少工作区或目录")
    try:
        dataset = storage.register_dataset(
            workspace_id, root, payload.get("type", "frames"), payload.get("label", "Frame 拆分")
        )
        return jsonify({"success": True, "dataset": dataset})
    except Exception as exc:  # noqa: BLE001
        return _err(str(exc), 500)


# ---------------------------------------------------------------------------
# Jobs
# ---------------------------------------------------------------------------

def _start_job(job_type: str, config: dict):
    if _job_running():
        return _err("已有任务在运行，请等待完成或先停止", 409)
    if runtime.enabled(runtime.MODELS):
        keys = {"script_ocr": ["ocr"], "balloon_masks": ["balloon"], "crop_frames": ["rtdetr"]}
        needed = keys.get(job_type, list(config.get("models", [])))
        options = [config, *[v for v in config.get("options", {}).values() if isinstance(v, dict)]]
        if any(opt.get("provider") == "tensorrt" for opt in options):
            needed.append("py_trt")
        if missing := runtime.missing_for(*needed):
            return _err(f"请关闭工作台，在「启动模型检查.bat」中下载或修复：{'、'.join(missing)}。", 503)
    try:
        import torch

        if not torch.cuda.is_available():
            return _err("所有模型仅允许 GPU 推理，当前 CUDA 不可用", 503)
    except Exception as exc:  # noqa: BLE001
        return _err(f"无法检查 CUDA：{exc}", 503)
    if storage.disk_info()["free"] < MIN_FREE_BYTES:
        return _err("磁盘剩余空间不足 2GB，请先清理后再运行")
    _search.unload()
    try:
        job = _jobs.start(job_type, config)
        return jsonify({"success": True, "job": job})
    except Exception as exc:  # noqa: BLE001
        return _err(str(exc), 500)


@app.post("/api/manga/scan_multi")
def scan_multi():
    payload = request.get_json(silent=True) or {}
    source = (payload.get("path") or "").strip()
    if not source:
        return _err("缺少漫画父目录路径")
    try:
        result = storage.scan_multi_source(source, payload.get("name"))
        datasets = [_dataset_payload(result["workspace"]["id"], item) for item in result["datasets"]]
        return jsonify(
            {
                "success": True,
                "detected_type": "multi",
                "workspace": result["workspace"],
                "dataset": datasets[0] if datasets else None,
                "datasets": datasets,
            }
        )
    except Exception as exc:  # noqa: BLE001
        return _err(str(exc), 500)


@app.post("/api/manga/relocate")
def relocate():
    payload = request.get_json(silent=True) or {}
    workspace_id = payload.get("workspace_id")
    dataset_id = payload.get("dataset_id")
    new_root = (payload.get("new_root") or "").strip()
    if not workspace_id or not dataset_id or not new_root:
        return _err("缺少工作区、数据集或新目录")
    try:
        dataset = storage.relocate_dataset(workspace_id, dataset_id, new_root)
        return jsonify({"success": True, "dataset": _dataset_payload(workspace_id, dataset)})
    except Exception as exc:  # noqa: BLE001
        return _err(str(exc), 500)


@app.post("/api/manga/vectorize")
def vectorize():
    payload = request.get_json(silent=True) or {}
    workspace_id = payload.get("workspace_id")
    dataset_id = payload.get("dataset_id")
    models = payload.get("models") or []
    if not workspace_id or not dataset_id:
        return _err("缺少工作区或数据集")
    if not isinstance(models, list) or not models or not all(isinstance(m, str) and m in MODEL_LABELS for m in models):
        return _err("至少选择一个模型")
    missing = [key for key in models if not model_available(key)]
    if missing:
        return _err(f"模型不可用: {missing}")
    return _start_job(
        "vectorize",
        {
            "workspace_id": workspace_id,
            "dataset_id": dataset_id,
            "models": models,
            "options": vector_options(models, payload.get("options", {})),
        },
    )


@app.post("/api/manga/frames")
def frames():
    payload = request.get_json(silent=True) or {}
    workspace_id = payload.get("workspace_id")
    dataset_id = payload.get("dataset_id")
    if not workspace_id or not dataset_id:
        return _err("缺少工作区或数据集")
    dataset = storage.get_dataset(workspace_id, dataset_id)
    if dataset is None:
        return _err("数据集不存在", 404)
    if dataset.get("type") != "source":
        return _err("Frame 拆分只能在原图上执行，请先选择原图文件夹")
    if not RTDETR_ONNX or not Path(RTDETR_ONNX).exists():
        return _err("RT-DETR 模型缺失")
    return _start_job(
        "crop_frames",
        {
            "workspace_id": workspace_id,
            "dataset_id": dataset_id,
            "output_dir": payload.get("output_dir") or "",
            "provider": pick(payload, "provider", "cuda", "tensorrt"),
            "conf": numeric(payload, "conf", 0.5, 0, 1),
            "margin": numeric(payload, "margin", 0.04, 0),
            "max_pad": numeric(payload, "max_pad", 48, 0),
            "crop_text": flag(payload, "crop_text", False),
            "incremental": flag(payload, "incremental", True),
        },
    )


@app.post("/api/manga/masks")
def masks():
    payload = request.get_json(silent=True) or {}
    workspace_id = payload.get("workspace_id")
    dataset_id = payload.get("dataset_id")
    if not workspace_id or not dataset_id:
        return _err("缺少工作区或 Frame 拆分数据集")
    dataset = storage.get_dataset(workspace_id, dataset_id)
    if dataset is None:
        return _err("数据集不存在", 404)
    if dataset.get("type") != "frames":
        return _err("YOLO 遮罩只能处理 Frame 拆分结果，请先执行 Frame 拆分并选择该 Frame 输出文件夹")
    if not YOLO_BALLOON_MODEL.exists():
        return _err("YOLO balloon 模型缺失")

    return _start_job(
        "balloon_masks",
        {
            "workspace_id": workspace_id,
            "dataset_id": dataset_id,
            "conf": numeric(payload, "conf", 0.25, 0, 1),
            "iou": numeric(payload, "iou", 0.7, 0, 1),
            "overlay": flag(payload, "overlay", False),
        },
    )


@app.get("/api/manga/jobs/<job_id>")
def job_status(job_id: str):
    try:
        return jsonify({"success": True, "status": _jobs.status(job_id)})
    except Exception as exc:  # noqa: BLE001
        return _err(str(exc), 404)


@app.get("/api/manga/jobs/<job_id>/stream")
def job_stream(job_id: str):
    try:
        return Response(
            _jobs.stream(job_id),
            mimetype="text/event-stream",
            headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
        )
    except Exception as exc:  # noqa: BLE001
        return _err(str(exc), 404)


@app.post("/api/manga/jobs/<job_id>/stop")
def job_stop(job_id: str):
    try:
        return jsonify(_jobs.stop(job_id))
    except Exception as exc:  # noqa: BLE001
        return _err(str(exc), 404)


# ---------------------------------------------------------------------------
# Search
# ---------------------------------------------------------------------------

def _search_targets(targets, params):
    page = max(1, int(params.get("page", 1)))
    page_size = max(1, min(200, int(params.get("page_size", 50))))
    merged = []
    total = 0
    source_counts = {key: 0 for key in ("haruka", "clip", "evie", "omnievie")}
    last_error = None
    for target in targets:
        workspace_id = target.get("workspace_id")
        dataset_id = target.get("dataset_id")
        if not workspace_id or not dataset_id:
            continue
        status = storage.dataset_index_status(workspace_id, dataset_id)
        source_params = params.get("sources") or {}
        sources = {}
        for key in source_counts:
            item = dict(source_params.get(key) or {})
            available = bool(status.get(key))
            item["enabled"] = bool(item.get("enabled", key in ("haruka", "clip"))) and available
            sources[key] = item
        if not any(item.get("enabled") for item in sources.values()):
            continue
        local = dict(params)
        local["sources"] = sources
        local["page"] = 1
        try:
            result = _search.search(workspace_id, dataset_id, local, merge_limit=page * page_size)
        except SearchError as exc:
            last_error = exc
            continue
        total += int(result.get("total", 0))
        for key, value in (result.get("sources") or {}).items():
            source_counts[key] = source_counts.get(key, 0) + int(value.get("count", 0))
        for item in result.get("items", []):
            item["workspace_id"] = workspace_id
            item["dataset_id"] = dataset_id
            item["index_parent"] = target.get("name", "")
            merged.append(item)
    if not merged and last_error is not None:
        raise last_error
    merged.sort(key=lambda item: float(item.get("fused_score", 0)), reverse=True)
    start = (page - 1) * page_size
    return {
        "total": total,
        "page": page,
        "page_size": page_size,
        "pages": max(1, (total + page_size - 1) // page_size),
        "items": merged[start:start + page_size],
        "sources": {
            key: {"label": MODEL_LABELS[key], "count": source_counts.get(key, 0)}
            for key in source_counts
        },
        "target_count": len(targets),
    }


@app.post("/api/manga/search")
def search():
    if _job_running():
        return _err("任务正在运行中，暂不搜索", 409)
    payload = request.get_json(silent=True) or {}
    targets = payload.pop("targets", None)
    payload["tag_min_score"] = numeric(payload, "tag_min_score", 0.0, 0, 1)
    payload["fusion"] = pick(payload, "fusion", "rrf", "weighted")
    for key, item in mapping(payload.get("sources", {}), "sources").items():
        mapping(item, key)
        item["enabled"] = flag(item, "enabled", key in ("haruka", "clip"))
        item["weight"] = numeric(item, "weight", 1.0, 0)
    if targets:
        try:
            return jsonify({"success": True, **_search_targets(targets, payload)})
        except SearchError as exc:
            return _err(str(exc), 400)
        except Exception as exc:  # noqa: BLE001
            return _err(f"{type(exc).__name__}: {exc}", 500)
    workspace_id = payload.pop("workspace_id", None)
    dataset_id = payload.pop("dataset_id", None)
    if not workspace_id or not dataset_id:
        return _err("缺少工作区或数据集")
    try:
        result = _search.search(workspace_id, dataset_id, payload)
        return jsonify({"success": True, **result})
    except SearchError as exc:
        return _err(str(exc), 400)
    except Exception as exc:  # noqa: BLE001
        return _err(f"{type(exc).__name__}: {exc}", 500)


@app.get("/api/manga/indexes")
def manga_indexes():
    try:
        return jsonify({"success": True, "parents": storage.list_index_parents()})
    except Exception as exc:  # noqa: BLE001
        return _err(f"{type(exc).__name__}: {exc}", 500)


@app.get("/api/manga/scripts/text-manifests")
def script_text_manifests():
    return jsonify({"success": True, "texts": storage.list_text_outputs()})


@app.get("/api/manga/scripts/<path:name>")
def script_get(name: str):
    script = storage.load_script(name)
    if not script:
        return _err("剧本 JSON 不存在", 404)
    return jsonify(script)


@app.get("/api/manga/script-preview")
def script_preview():
    name = request.args.get("name", "").strip()
    if not name:
        return _err("缺少文字裁切集名称")
    try:
        preview = storage.script_preview(name)
    except ValueError as exc:
        return _err(str(exc))
    if preview is None:
        return _err("未找到保存的剧本", 404)
    return jsonify(preview)


@app.post("/api/manga/scripts")
def script_start():
    payload = request.get_json(silent=True) or {}
    if not isinstance(payload, dict):
        return _err("需要包含文字裁切集的对象")
    names = payload.get("text_outputs", [payload.get("text_output")])
    if not isinstance(names, list) or not names or any(not isinstance(n, str) or not n.strip() for n in names):
        return _err("text_outputs：请至少选择一个文字裁切集")
    names = list(dict.fromkeys(n.strip() for n in names))
    available = {item["name"] for item in storage.list_text_outputs()}
    missing = [n for n in names if n not in available]
    if missing:
        return _err("文字裁切集不存在：" + "、".join(missing))
    return _start_job(
        "script_ocr",
        {
            "text_outputs": names,
            "provider": pick(payload, "provider", "tensorrt", "cuda"),
            "batch_size": numeric(payload, "batch_size", 8, 1, 64),
            "max_new_tokens": numeric(payload, "max_new_tokens", 128, 16, 512),
            "sort_mode": pick(payload, "sort_mode", "auto", "vertical", "horizontal"),
        },
    )


@app.get("/api/manga/tags/popular")
def popular_tags():
    workspace_id = request.args.get("workspace_id")
    dataset_id = request.args.get("dataset_id")
    if not workspace_id or not dataset_id:
        return _err("缺少工作区或数据集")
    tags_path = storage.index_dir(workspace_id, dataset_id, "haruka") / "tags.json"
    if not tags_path.exists():
        return jsonify({"success": True, "tags": []})
    data = storage.read_json(tags_path, {})
    counter = {}
    for entries in data.values():
        for entry in entries:
            if entry.get("category", "").lower() not in MANGA_TAG_CATEGORIES:
                continue
            name = entry.get("tag", "")
            if not name:
                continue
            counter[name] = counter.get(name, 0) + 1
    ordered = sorted(counter.items(), key=lambda item: item[1], reverse=True)[:80]
    return jsonify({"success": True, "tags": [{"tag": name, "count": count} for name, count in ordered]})


# ---------------------------------------------------------------------------
# Candidates
# ---------------------------------------------------------------------------

@app.get("/api/manga/candidates")
def candidates_get():
    basket_id = request.args.get("basket") or "default"
    return jsonify({"success": True, "basket": storage.load_basket(basket_id)})


@app.post("/api/manga/candidates")
def candidates_post():
    payload = request.get_json(silent=True) or {}
    action = payload.get("action", "add")
    basket_id = payload.get("basket") or "default"
    try:
        if action == "clear":
            basket = storage.clear_basket(basket_id)
        elif action == "remove":
            basket = storage.remove_candidate(basket_id, payload["dataset_id"], payload["image_id"], payload.get("workspace_id"))
        elif action == "add":
            context = payload.get("context") or {}
            basket = storage.add_candidate(
                basket_id,
                payload["workspace_id"],
                payload["dataset_id"],
                payload["image_id"],
                payload.get("rel_path", ""),
                context,
                payload.get("preview_url", ""),
            )
        else:
            return _err("未知候选操作")
        return jsonify({"success": True, "basket": basket})
    except Exception as exc:  # noqa: BLE001
        return _err(str(exc), 500)


@app.post("/api/manga/candidates/export")
def candidates_export():
    payload = request.get_json(silent=True) or {}
    basket_id = payload.get("basket") or "default"
    if storage.disk_info()["free"] < MIN_FREE_BYTES:
        return _err("磁盘剩余空间不足 2GB，请先清理后再导出")
    try:
        manifest = storage.export_basket(basket_id, _workspace_lookup, payload.get("output_dir"))
        return jsonify({"success": True, "manifest": manifest})
    except Exception as exc:  # noqa: BLE001
        return _err(str(exc), 500)


# ---------------------------------------------------------------------------
# Storage
# ---------------------------------------------------------------------------

@app.get("/api/manga/storage")
def storage_info():
    info = storage.disk_info()
    info["workspaces"] = [
        {
            "id": workspace["id"],
            "name": workspace.get("name", workspace["id"]),
            "size": storage.dir_size(storage.workspace_dir(workspace["id"])),
        }
        for workspace in storage.list_workspaces()
    ]
    return jsonify({"success": True, **info})


@app.post("/api/manga/storage/cleanup")
def storage_cleanup():
    payload = request.get_json(silent=True) or {}
    target = payload.get("target")
    try:
        if target == "temp":
            freed = storage.cleanup_temp()
        elif target == "jobs":
            freed = storage.cleanup_jobs()
        elif target == "workspace":
            freed = storage.cleanup_workspace(payload["workspace_id"])
        elif target == "dataset":
            freed = storage.delete_dataset(payload["workspace_id"], payload["dataset_id"])
        else:
            return _err("未知清理目标")
        return jsonify({"success": True, "freed": freed})
    except Exception as exc:  # noqa: BLE001
        return _err(str(exc), 500)


# ---------------------------------------------------------------------------
# Presets / models / media
# ---------------------------------------------------------------------------

@app.get("/api/manga/presets")
def presets_list():
    return jsonify({"success": True, **presets.list_presets()})


@app.get("/api/manga/presets/<name>")
def preset_get(name: str):
    try:
        return jsonify({"success": True, "data": presets.load_preset(name)})
    except Exception as exc:  # noqa: BLE001
        return _err(str(exc), 404)


@app.post("/api/manga/presets")
def preset_save():
    payload = request.get_json(silent=True) or {}
    try:
        result = presets.save_preset(
            payload.get("name", ""), payload.get("data", {}), bool(payload.get("make_default", False))
        )
        return jsonify({"success": True, **result})
    except Exception as exc:  # noqa: BLE001
        return _err(str(exc), 400)


@app.post("/api/manga/presets/default")
def preset_default():
    payload = request.get_json(silent=True) or {}
    try:
        return jsonify({"success": True, **presets.set_default(payload.get("name"))})
    except Exception as exc:  # noqa: BLE001
        return _err(str(exc), 400)


@app.get("/api/manga/models")
def models():
    return jsonify(
        {
            "success": True,
            "models": [
                {
                    "key": key,
                    "label": MODEL_LABELS[key],
                    "available": model_available(key),
                    "capabilities": sorted(SEARCH_CAPABILITIES.get(key, set())),
                }
                for key in MODEL_LABELS
            ],
        }
    )


@app.get("/api/manga/query-image")
def query_image():
    path = (request.args.get("path") or "").strip()
    if not path:
        return _err("缺少图片路径")
    file = Path(path).expanduser().resolve()
    if not file.is_file():
        return _err("查询图片不存在", 404)
    return send_file(file)


@app.get("/media/<workspace_id>/<dataset_id>/<image_id>/<kind>")
def media(workspace_id: str, dataset_id: str, image_id: str, kind: str):
    dataset = storage.get_dataset(workspace_id, dataset_id)
    if dataset is None:
        return _err("数据集不存在", 404)
    record = next((item for item in dataset["images"] if item["id"] == image_id), None)
    if record is None:
        return _err("图片不存在", 404)
    if kind != "preview":
        return _err("未知媒体类型", 404)
    path = storage.image_abs(dataset, record)
    if not path.exists():
        return _err("文件不存在", 404)
    return send_file(path)


if __name__ == "__main__":
    app.run(host="0.0.0.0", port=int(os.environ.get("MANGA_STUDIO_PORT", "7861")), debug=False)
