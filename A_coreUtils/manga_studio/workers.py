"""Manga Studio 后台任务 worker（独立进程）。"""

from __future__ import annotations

import hashlib
import json
import os
import threading
import time
import traceback
from contextlib import contextmanager
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

from . import lance_store, ocr, storage
from .config import (
    CLIP_BATCH_SIZE,
    CLIP_HF_DIR,
    CLIP_IO_WORKERS,
    CLIP_VISION_ONNX,
    CROP_ROOT,
    EVIE_SNAPSHOT,
    HARUKA_META,
    HARUKA_ONNX,
    HARUKA_THRESHOLDS,
    MAX_IMAGE_SIDE,
    OMNIEVIE_SNAPSHOT,
    RTDETR_ONNX,
    TRT_ROOT,
    YOLO_BALLOON_MODEL,
    setup_dll_paths,
)


class JobStopped(Exception):
    pass


class JobLogger:
    def __init__(self, job_id: str, job_type: str, log_path: str, status_path: str):
        self.job_id = job_id
        self.job_type = job_type
        self.log_path = Path(log_path)
        self.console_path = self.log_path.with_name("console.log")
        self.status_path = Path(status_path)
        self._last_log_percent = -1.0
        self.status = {
            "job_id": job_id,
            "job_type": job_type,
            "status": "running",
            "percent": 0,
            "message": "开始",
            "started_at": time.strftime("%Y-%m-%d %H:%M:%S"),
            "finished_at": None,
            "result": None,
        }
        self._write_status()

    def _write_status(self) -> None:
        try:
            storage.atomic_write_json(self.status_path, self.status)
        except OSError as exc:
            self._console(f"[warn] status write failed: {exc}")

    def _console(self, message: str) -> None:
        try:
            self.console_path.parent.mkdir(parents=True, exist_ok=True)
            with self.console_path.open("a", encoding="utf-8") as handle:
                handle.write(str(message) + "\n")
        except OSError:
            pass

    def log(self, message: str, level: str = "info") -> None:
        self.log_path.parent.mkdir(parents=True, exist_ok=True)
        self._console(f"[{level}] {message}")

    def timed(self, label: str, seconds: float) -> None:
        self.log(f"[time] {label}: {seconds * 1000:.0f} ms ({seconds:.2f}s)")

    def progress(self, percent: float, message: str = "") -> None:
        self.status["percent"] = round(max(0.0, min(100.0, float(percent))), 2)
        if message:
            self.status["message"] = message
        self._write_status()
        if message and (self.job_type == "layers" or self.status["percent"] >= 100 or self.status["percent"] - self._last_log_percent >= 1):
            self._last_log_percent = self.status["percent"]
            self._console(f"[progress] {self.status['percent']:.1f}% · {message}")
            if self.job_type == "layers":
                event = {"type": "log", "time": time.strftime("%H:%M:%S"), "message": message}
                with self.log_path.open("a", encoding="utf-8") as handle:
                    handle.write(json.dumps(event, ensure_ascii=False) + "\n")

    def complete(self, result: dict | None = None) -> None:
        self.status.update(
            {
                "status": "complete",
                "percent": 100,
                "message": "完成",
                "finished_at": time.strftime("%Y-%m-%d %H:%M:%S"),
                "result": result,
            }
        )
        self._write_status()
        self._console(f"[complete] {json.dumps(result, ensure_ascii=False) if result else ''}")

    def stopped(self) -> None:
        self.status.update(
            {
                "status": "stopped",
                "message": "已停止",
                "finished_at": time.strftime("%Y-%m-%d %H:%M:%S"),
            }
        )
        self._write_status()

    def error(self, message: str) -> None:
        self.status.update(
            {
                "status": "error",
                "message": message,
                "finished_at": time.strftime("%Y-%m-%d %H:%M:%S"),
            }
        )
        self._write_status()


@contextmanager
def _heartbeat(label: str, logger: JobLogger | None, interval: float = 5.0):
    stopped = threading.Event()
    started = time.time()

    def beat() -> None:
        while not stopped.wait(interval):
            message = f"{label} 初始化中… {int(time.time() - started)}s"
            if logger is not None:
                logger.log(message)
            else:
                print(message, flush=True)

    thread = threading.Thread(target=beat, daemon=True)
    thread.start()
    try:
        yield
    finally:
        stopped.set()
        thread.join(timeout=1)


def _check(stop_event) -> None:
    if stop_event is not None and stop_event.is_set():
        raise JobStopped()


def _load_image(path: Path) -> Image.Image:
    with Image.open(path) as image:
        return image.convert("RGB")


def _resize_for_clip(image: Image.Image) -> Image.Image:
    copy = image.copy()
    copy.thumbnail((MAX_IMAGE_SIDE, MAX_IMAGE_SIDE), Image.Resampling.LANCZOS)
    return copy


# ---------------------------------------------------------------------------
# Haruka
# ---------------------------------------------------------------------------

def _haruka_session(provider: str = "tensorrt", logger: JobLogger | None = None):
    import onnxruntime as ort

    if not HARUKA_ONNX or not HARUKA_ONNX.exists():
        raise FileNotFoundError("Haruka ONNX 模型缺失")
    if not ort.get_device() == "GPU":
        raise RuntimeError("Haruka 只允许 GPU 推理")
    options = ort.SessionOptions()
    options.log_severity_level = 3
    providers = []
    if provider == "tensorrt":
        cache = TRT_ROOT / "haruka"
        cache.mkdir(parents=True, exist_ok=True)
        providers.append(
            (
                "TensorrtExecutionProvider",
                {
                    "trt_fp16_enable": True,
                    "trt_engine_cache_enable": True,
                    "trt_engine_cache_path": str(cache),
                    "trt_timing_cache_enable": True,
                    "trt_timing_cache_path": str(cache),
                    "trt_max_workspace_size": 4 * 1024**3,
                    "trt_profile_min_shapes": "input:1x3x448x448",
                    "trt_profile_opt_shapes": "input:1x3x448x448",
                    "trt_profile_max_shapes": "input:1x3x448x448",
                },
            )
        )
    providers.append("CUDAExecutionProvider")
    with _heartbeat("Haruka TensorRT engine", logger):
        session = ort.InferenceSession(str(HARUKA_ONNX), sess_options=options, providers=providers)
    actual = session.get_providers()
    _check_provider("Haruka", provider, actual)
    return session


def _haruka_preprocess(image: Image.Image, size: int = 448) -> np.ndarray:
    width, height = image.size
    scale = size / max(width, height)
    new_w, new_h = max(1, int(width * scale)), max(1, int(height * scale))
    canvas = Image.new("RGB", (size, size), "white")
    canvas.paste(
        image.resize((new_w, new_h), Image.Resampling.BICUBIC),
        ((size - new_w) // 2, (size - new_h) // 2),
    )
    array = np.asarray(canvas, dtype=np.float32).transpose(2, 0, 1) / 255.0
    mean = np.array([0.485, 0.456, 0.406], dtype=np.float32)[:, None, None]
    std = np.array([0.229, 0.224, 0.225], dtype=np.float32)[:, None, None]
    return ((array - mean) / std)[None]


def _normalize_tags(entries: list[tuple[str, float, str]], cap: int = 80) -> list[dict]:
    best = {}
    for raw, score, category in entries:
        display = " ".join(str(raw).replace("_", " ").split())
        if not display:
            continue
        key = display.lower()
        if key not in best or score > best[key][1]:
            best[key] = (display, round(float(score), 4), category)
    return [
        {"tag": tag, "score": score, "category": category}
        for tag, score, category in sorted(best.values(), key=lambda item: item[1], reverse=True)[:cap]
    ]


def vectorize_haruka(dataset: dict, workspace_id: str, dataset_id: str, logger: JobLogger, stop_event, options: dict | None = None) -> dict:
    if not HARUKA_META or not HARUKA_META.exists():
        raise FileNotFoundError("Haruka metadata 缺失")
    meta = json.loads(HARUKA_META.read_text(encoding="utf-8"))
    idx_to_tag = {int(key): value for key, value in meta["idx_to_tag"].items()}
    tag_to_category = meta["tag_to_category"]
    category_indices = {}
    for index, tag in idx_to_tag.items():
        category = tag_to_category.get(tag)
        if category:
            category_indices.setdefault(category, []).append(index)
    category_indices = {key: np.array(value, dtype=np.int64) for key, value in category_indices.items()}

    options = options or {}
    thresholds = {key: float(value) for key, value in {**HARUKA_THRESHOLDS, **(options.get("thresholds") or {})}.items()}
    logger.log(f"Haruka: 初始化 {options.get('provider', 'tensorrt')} engine…")
    init_started = time.perf_counter()
    session = _haruka_session(options.get("provider", "tensorrt"), logger)
    logger.timed("Haruka model init", time.perf_counter() - init_started)
    input_name = session.get_inputs()[0].name
    images = dataset.get("images", [])
    root = Path(dataset["root"])
    out_dir = storage.index_dir(workspace_id, dataset_id, "haruka")
    out_dir.mkdir(parents=True, exist_ok=True)
    tags_path = out_dir / "tags.json"
    tmp_path = out_dir / "tags.json.tmp"
    tmp_path.unlink(missing_ok=True)
    count = 0
    infer_started = time.perf_counter()
    logger.log(f"Haruka: {len(images)} 张")
    try:
        with tmp_path.open("w", encoding="utf-8") as handle:
            handle.write("{")
            first = True
            for index, record in enumerate(images):
                _check(stop_event)
                image = _load_image(root / record["rel_path"])
                logits = session.run(None, {input_name: _haruka_preprocess(image)})[0]
                probs = 1.0 / (1.0 + np.exp(-np.clip(logits[0], -80, 80)))
                entries = []
                for category, threshold in thresholds.items():
                    indices = category_indices.get(category)
                    if indices is None:
                        continue
                    values = probs[indices]
                    for hit in np.flatnonzero(values >= threshold):
                        idx = int(indices[hit])
                        entries.append((idx_to_tag[idx], float(values[hit]), category))
                if not first:
                    handle.write(",")
                handle.write(json.dumps(record["id"], ensure_ascii=False))
                handle.write(":")
                handle.write(json.dumps(_normalize_tags(entries), ensure_ascii=False))
                first = False
                count += 1
                if index % 20 == 0 or index == len(images) - 1:
                    logger.progress((index + 1) / max(len(images), 1) * 100, f"Haruka {index + 1}/{len(images)}")
            handle.write("}")
        os.replace(tmp_path, tags_path)
    except Exception:
        tmp_path.unlink(missing_ok=True)
        raise
    logger.timed(f"Haruka inference {count} 张", time.perf_counter() - infer_started)
    storage.save_index_meta(
        workspace_id,
        dataset_id,
        "haruka",
        {
            "model": "haruka",
            "count": count,
            "fingerprint": dataset.get("fingerprint"),
            "provider": options.get("provider", "tensorrt"),
            "thresholds": thresholds,
            "updated_at": time.strftime("%Y-%m-%d %H:%M:%S"),
        },
    )
    return {"model": "haruka", "count": count, "path": str(tags_path)}


# ---------------------------------------------------------------------------
# CLIP
# ---------------------------------------------------------------------------

def _clip_onnx_session(provider: str = "tensorrt", batch_size: int = CLIP_BATCH_SIZE, logger: JobLogger | None = None):
    import onnxruntime as ort
    from transformers import CLIPImageProcessor

    if not CLIP_VISION_ONNX or not CLIP_VISION_ONNX.exists():
        raise FileNotFoundError("CLIP ONNX 模型缺失")
    if ort.get_device() != "GPU":
        raise RuntimeError("CLIP 只允许 GPU 推理")
    processor = CLIPImageProcessor.from_pretrained(str(CLIP_HF_DIR), local_files_only=True)
    options = ort.SessionOptions()
    options.log_severity_level = 3
    providers = []
    if provider == "tensorrt":
        cache = TRT_ROOT / "clip_onnx" / f"bs{batch_size}"
        cache.mkdir(parents=True, exist_ok=True)
        providers.append(
            (
                "TensorrtExecutionProvider",
                {
                    "trt_fp16_enable": True,
                    "trt_engine_cache_enable": True,
                    "trt_engine_cache_path": str(cache),
                    "trt_timing_cache_enable": True,
                    "trt_timing_cache_path": str(cache),
                    "trt_max_workspace_size": 4 * 1024**3,
                    "trt_profile_min_shapes": "pixel_values:1x3x224x224",
                    "trt_profile_opt_shapes": f"pixel_values:{batch_size}x3x224x224",
                    "trt_profile_max_shapes": f"pixel_values:{batch_size}x3x224x224",
                },
            )
        )
    providers.append("CUDAExecutionProvider")
    with _heartbeat("CLIP TensorRT engine", logger):
        session = ort.InferenceSession(str(CLIP_VISION_ONNX), sess_options=options, providers=providers)
    actual = session.get_providers()
    _check_provider("CLIP", provider, actual)
    return session, processor


def vectorize_clip(dataset: dict, workspace_id: str, dataset_id: str, logger: JobLogger, stop_event, options: dict | None = None) -> dict:
    import concurrent.futures

    options = options or {}
    batch_size = max(1, int(options.get("batch_size", CLIP_BATCH_SIZE)))
    io_workers = max(1, int(options.get("io_workers", CLIP_IO_WORKERS)))
    logger.log(f"CLIP: 初始化 {options.get('provider', 'tensorrt')} engine（batch={batch_size}）…")
    clip_init_started = time.perf_counter()
    session, processor = _clip_onnx_session(options.get("provider", "tensorrt"), batch_size, logger)
    logger.timed("CLIP model init", time.perf_counter() - clip_init_started)
    logger.log("CLIP: engine 就绪")
    input_name = session.get_inputs()[0].name
    images = dataset.get("images", [])
    root = Path(dataset["root"])
    out_dir = storage.index_dir(workspace_id, dataset_id, "clip")
    started = time.perf_counter()
    count = 0
    logger.log(f"CLIP: {len(images)} 张 · batch={batch_size} · io={io_workers}")

    def load(record):
        return _resize_for_clip(_load_image(root / record["rel_path"]))

    with lance_store.VectorLanceWriter(out_dir) as writer, concurrent.futures.ThreadPoolExecutor(max_workers=io_workers) as pool:
            for start in range(0, len(images), batch_size):
                _check(stop_event)
                batch = images[start:start + batch_size]
                batch_images = list(pool.map(load, batch))
                pixels = processor(images=batch_images, return_tensors="np")["pixel_values"].astype(np.float32)
                output = session.run(None, {input_name: pixels})[0]
                norms = np.linalg.norm(output, axis=1, keepdims=True)
                norms = np.where(norms == 0, 1.0, norms)
                output = output / norms
                rows = []
                for record, vector in zip(batch, output):
                    rows.append(
                        {
                            "image_id": record["id"],
                            "rel_path": record["rel_path"],
                            "model": "clip",
                            "dim": 768,
                            "feature_count": 1,
                            "features_blob": vector.astype(np.float16).tobytes(),
                        }
                    )
                writer.append(rows)
                count += len(rows)
                done = min(start + batch_size, len(images))
                rate = (time.perf_counter() - started) / max(done, 1) * 1000
                logger.progress(done / max(len(images), 1) * 100, f"CLIP {done}/{len(images)} 张 · {rate:.1f} ms/张")
    logger.timed(f"CLIP inference {count} 张", time.perf_counter() - started)
    storage.save_index_meta(
        workspace_id,
        dataset_id,
        "clip",
        {
            "model": "clip",
            "count": count,
            "dim": 768,
            "storage": "lance",
            "fingerprint": dataset.get("fingerprint"),
            "provider": options.get("provider", "tensorrt"),
            "batch_size": batch_size,
            "io_workers": io_workers,
            "updated_at": time.strftime("%Y-%m-%d %H:%M:%S"),
        },
    )
    return {"model": "clip", "count": count, "path": str(out_dir)}

# ---------------------------------------------------------------------------
# EVIE / OmniEVIE
# ---------------------------------------------------------------------------

def _multivec_model(path: Path):
    import torch
    from sentence_transformers import MultiVectorEncoder

    model = MultiVectorEncoder(
        str(path),
        device="cuda",
        model_kwargs={"torch_dtype": torch.bfloat16, "attn_implementation": "sdpa"},
    )
    model.eval()
    return model


def vectorize_multivec(
    key: str,
    path: Path | None,
    dataset: dict,
    workspace_id: str,
    dataset_id: str,
    logger: JobLogger,
    stop_event,
    options: dict | None = None,
) -> dict:
    import torch

    options = options or {}
    max_side = int(options.get("max_image_side", MAX_IMAGE_SIDE))
    dim = int(options.get("dim", 512))
    if path is None or not Path(path).exists():
        raise FileNotFoundError(f"{key} 模型缺失")
    out_dir = storage.index_dir(workspace_id, dataset_id, key)
    images = dataset.get("images", [])
    root = Path(dataset["root"])
    logger.log(f"{key}: 加载模型…")
    model_started = time.perf_counter()
    with _heartbeat(f"{key} model", logger):
        model = _multivec_model(Path(path))
    logger.timed(f"{key} model init", time.perf_counter() - model_started)
    count = 0
    buffer: list[dict] = []
    infer_started = time.perf_counter()
    logger.log(f"{key}: {len(images)} 张")

    def flush(writer):
        if buffer:
            writer.append(buffer)
            buffer.clear()

    try:
        with lance_store.VectorLanceWriter(out_dir) as writer:
            for index, record in enumerate(images):
                _check(stop_event)
                image = _load_image(root / record["rel_path"])
                image.thumbnail((max_side, max_side), Image.Resampling.LANCZOS)
                tensor = model.encode_document([image], show_progress_bar=False)[0]
                vector = tensor[..., :dim].float()
                vector = torch.nn.functional.normalize(vector, dim=-1)
                vector_np = vector.half().cpu().numpy()
                buffer.append(
                    {
                        "image_id": record["id"],
                        "rel_path": record["rel_path"],
                        "model": key,
                        "dim": dim,
                        "feature_count": int(vector_np.shape[0]),
                        "features_blob": vector_np.tobytes(),
                    }
                )
                count += 1
                if len(buffer) >= 16:
                    flush(writer)
                if index % 20 == 0 or index == len(images) - 1:
                    logger.progress((index + 1) / max(len(images), 1) * 100, f"{key} {index + 1}/{len(images)}")
            flush(writer)
    finally:
        del model
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    logger.timed(f"{key} inference {count} 张", time.perf_counter() - infer_started)
    storage.save_index_meta(
        workspace_id,
        dataset_id,
        key,
        {
            "model": key,
            "count": count,
            "dim": dim,
            "storage": "lance",
            "max_image_side": max_side,
            "fingerprint": dataset.get("fingerprint"),
            "updated_at": time.strftime("%Y-%m-%d %H:%M:%S"),
        },
    )
    return {"model": key, "count": count, "path": str(out_dir)}


# ---------------------------------------------------------------------------
# Vectorize dispatcher
# ---------------------------------------------------------------------------

def vectorize_job(config: dict, logger: JobLogger, stop_event) -> dict:
    workspace_id = config["workspace_id"]
    dataset_id = config["dataset_id"]
    models = config.get("models") or []
    dataset = storage.get_dataset(workspace_id, dataset_id)
    if dataset is None:
        raise FileNotFoundError(f"数据集不存在: {dataset_id}")

    results = []
    total = max(len(models), 1)
    incremental = bool(config.get("options", {}).get("incremental", True))
    for index, key in enumerate(models):
        _check(stop_event)
        if incremental and storage.is_index_current(workspace_id, dataset_id, key):
            meta = storage.dataset_index_status(workspace_id, dataset_id).get(key, {})
            requested = config.get("options", {}).get(key, {})
            if key == "haruka":
                effective = {"provider": requested.get("provider", "tensorrt"),
                             "thresholds": HARUKA_THRESHOLDS | requested.get("thresholds", {})}
            elif key == "clip":
                effective = {"provider": requested.get("provider", "tensorrt"),
                             "batch_size": requested.get("batch_size", CLIP_BATCH_SIZE),
                             "io_workers": requested.get("io_workers", CLIP_IO_WORKERS)}
            else:
                effective = {"dim": requested.get("dim", 512),
                             "max_image_side": requested.get("max_image_side", MAX_IMAGE_SIDE)}
        else:
            meta = None
        if meta and all(meta.get(k) == v for k, v in effective.items()):
            result = {"model": key, "count": meta.get("count", 0), "skipped": True}
            results.append(result)
            logger.log(f"{key}: 索引已是最新，跳过增量")
            logger.progress((index + 1) / total * 100, f"{key}: 已跳过")
            continue
        logger.log(f"开始 {key}")
        base = index / total * 100
        logger.progress(base, f"准备 {key}")

        class ScopedLogger:
            def __init__(self, key: str = key, base: float = base):
                self.key = key
                self.base = base

            def log(self, message, level="info"):
                logger.log(f"[{self.key}] {message}", level)

            def timed(self, label, seconds):
                logger.timed(f"[{self.key}] {label}", seconds)

            def progress(self, percent, message=""):
                logger.progress(self.base + max(0, min(100, percent)) / total, message)

        scoped = ScopedLogger()
        if key == "haruka":
            result = vectorize_haruka(dataset, workspace_id, dataset_id, scoped, stop_event, config.get("options", {}).get("haruka", {}))
        elif key == "clip":
            result = vectorize_clip(dataset, workspace_id, dataset_id, scoped, stop_event, config.get("options", {}).get("clip", {}))
        elif key == "evie":
            result = vectorize_multivec("evie", EVIE_SNAPSHOT, dataset, workspace_id, dataset_id, scoped, stop_event, config.get("options", {}).get("evie", {}))
        elif key == "omnievie":
            result = vectorize_multivec("omnievie", OMNIEVIE_SNAPSHOT, dataset, workspace_id, dataset_id, scoped, stop_event, config.get("options", {}).get("omnievie", {}))
        else:
            raise ValueError(f"未知模型: {key}")
        results.append(result)
        logger.log(f"完成 {key}: {result.get('count', 0)}")
    logger.progress(100, "向量化完成")
    return {"models": results}


# ---------------------------------------------------------------------------
# RT-DETR frame crop
# ---------------------------------------------------------------------------

def _rtdetr_session(provider: str, logger: JobLogger | None = None):
    import onnxruntime as ort

    if not RTDETR_ONNX or not RTDETR_ONNX.exists():
        raise FileNotFoundError("RT-DETR 模型缺失")
    options = ort.SessionOptions()
    options.log_severity_level = 3
    providers = []
    if provider == "tensorrt":
        cache = TRT_ROOT / "rtdetr"
        cache.mkdir(parents=True, exist_ok=True)
        providers.append(
            (
                "TensorrtExecutionProvider",
                {
                    "trt_fp16_enable": True,
                    "trt_engine_cache_enable": True,
                    "trt_engine_cache_path": str(cache),
                    "trt_timing_cache_enable": True,
                    "trt_timing_cache_path": str(cache),
                    "trt_max_workspace_size": 4 * 1024**3,
                    "trt_profile_min_shapes": "images:1x3x1280x1280,orig_target_sizes:1x2",
                    "trt_profile_opt_shapes": "images:1x3x1280x1280,orig_target_sizes:1x2",
                    "trt_profile_max_shapes": "images:1x3x1280x1280,orig_target_sizes:1x2",
                },
            )
        )
    if provider == "cpu":
        raise RuntimeError("RT-DETR 只允许 GPU 推理")
    providers.append("CUDAExecutionProvider")
    with _heartbeat("RT-DETR TensorRT engine", logger):
        session = ort.InferenceSession(str(RTDETR_ONNX), sess_options=options, providers=providers)
    actual = session.get_providers()
    _check_provider("RT-DETR", provider, actual)
    return session


def _check_provider(model, provider, available):
    requested = {"cuda": "CUDAExecutionProvider", "tensorrt": "TensorrtExecutionProvider"}[provider]
    if not available or available[0] != requested:
        raise RuntimeError(f"{model} 请求的后端 {requested} 未启用，实际后端：{available}")


def _iou(first, second) -> float:
    x1 = max(first[0], second[0])
    y1 = max(first[1], second[1])
    x2 = min(first[2], second[2])
    y2 = min(first[3], second[3])
    inter = max(0.0, x2 - x1) * max(0.0, y2 - y1)
    if inter <= 0:
        return 0.0
    area_first = (first[2] - first[0]) * (first[3] - first[1])
    area_second = (second[2] - second[0]) * (second[3] - second[1])
    union = area_first + area_second - inter
    return inter / union if union > 0 else 0.0


def postprocess(
    labels,
    boxes,
    scores,
    width: int,
    height: int,
    conf: float,
    class_id: int = 2,
    min_size: int = 16,
):
    frames = []
    for label, box, score in zip(labels, boxes, scores):
        if int(label) != class_id:
            continue
        confidence = float(score)
        if confidence < conf:
            continue
        x1, y1, x2, y2 = (float(value) for value in box)
        x1 = max(0.0, min(x1, width - 1.0))
        y1 = max(0.0, min(y1, height - 1.0))
        x2 = max(0.0, min(x2, width - 1.0))
        y2 = max(0.0, min(y2, height - 1.0))
        if x2 - x1 < min_size or y2 - y1 < min_size:
            continue
        frames.append((confidence, (x1, y1, x2, y2)))
    frames.sort(key=lambda item: item[0], reverse=True)
    kept = []
    for frame in frames:
        if any(_iou(frame[1], other[1]) > 0.92 for other in kept):
            continue
        kept.append(frame)
    kept.sort(key=lambda item: (round(item[1][1] / 24), item[1][0], item[1][1]))
    return kept


def _crop_frame(image: Image.Image, box, margin: float, max_pad: int) -> Image.Image:
    left, top, right, bottom = (round(value) for value in box)
    frame = image.crop((left, top, right, bottom))
    pad_x = max(0, min(max_pad, round(frame.width * margin)))
    pad_y = max(0, min(max_pad, round(frame.height * margin)))
    canvas = Image.new("RGB", (frame.width + pad_x * 2, frame.height + pad_y * 2), (255, 255, 255))
    canvas.paste(frame, (pad_x, pad_y))
    return canvas


def crop_frames_job(config: dict, logger: JobLogger, stop_event) -> dict:
    workspace_id = config["workspace_id"]
    dataset_id = config["dataset_id"]
    dataset = storage.get_dataset(workspace_id, dataset_id)
    if dataset is None:
        raise FileNotFoundError(f"数据集不存在: {dataset_id}")
    base_output = Path(
        config.get("output_dir")
        or (CROP_ROOT / storage.index_parent_for(workspace_id, dataset_id))
    ).resolve()
    output = base_output / "frames"
    output.mkdir(parents=True, exist_ok=True)
    crop_text = bool(config.get("crop_text", False))
    text_output = base_output / "text"
    if crop_text:
        text_output.mkdir(parents=True, exist_ok=True)
    provider = config.get("provider", "cuda")
    conf = float(config.get("conf", 0.5))
    margin = float(config.get("margin", 0.04))
    max_pad = int(config.get("max_pad", 48))
    logger.log(f"RT-DETR: 初始化 {provider} engine…")
    rtdetr_init_started = time.perf_counter()
    session = _rtdetr_session(provider, logger)
    logger.timed("RT-DETR model init", time.perf_counter() - rtdetr_init_started)
    images = dataset.get("images", [])
    root = Path(dataset["root"])
    incremental = bool(config.get("incremental", True))
    parameters = dict(provider=provider, conf=conf, margin=margin, max_pad=max_pad)
    def previous_groups(path):
        manifest = storage.read_json(path, {}) if incremental else {}
        if (manifest.get("parameters") != parameters or manifest.get("workspace_id") != workspace_id
                or manifest.get("source_dataset_id") != dataset_id):
            return {}
        stamps = {r["id"]: [r["size"], r["mtime_ns"]] for r in images}
        return {g["image_id"]: g for g in manifest["images"]
                if g["image_id"] in stamps and g.get("source_stamp") == stamps[g["image_id"]]}

    frame_groups = previous_groups(output / "frames_manifest.json")
    text_groups = previous_groups(text_output / "text_manifest.json") if crop_text else {}
    total_frames = sum(len(group.get("frames", [])) for group in frame_groups.values())
    total_texts = sum(len(group.get("texts", [])) for group in text_groups.values())
    skipped_pages = 0
    seen_hashes: dict[str, set[str]] = {}
    infer_started = time.perf_counter()
    logger.log(f"RT-DETR: {len(images)} 页 · provider={provider} · crop_text={crop_text} · incremental={incremental}")

    def ensure_group(groups: dict, record: dict, index: int, width: int, height: int, kind: str):
        group = groups.get(record["id"])
        if group is None:
            group = {
                "image_id": record["id"],
                "source_index": index,
                "source": record["rel_path"],
                "source_width": width,
                "source_height": height,
                "source_stamp": [record["size"], record["mtime_ns"]],
                kind: [],
            }
            groups[record["id"]] = group
        return group

    for index, record in enumerate(images):
        _check(stop_event)
        frame_group = frame_groups.get(record["id"])
        text_group = text_groups.get(record["id"])
        frame_ready = bool(frame_group) and all(
            (output / item.get("crop", "")).is_file() for item in frame_group.get("frames", [])
        )
        text_ready = not crop_text or (
            bool(text_group) and all(
                (text_output / item.get("path", "")).is_file() for item in text_group.get("texts", [])
            )
        )
        if incremental and frame_ready and text_ready:
            skipped_pages += 1
            logger.progress(
                (index + 1) / max(len(images), 1) * 100,
                f"RT-DETR {index + 1}/{len(images)} · 跳过已处理",
            )
            continue
        frame_groups.pop(record["id"], None)
        text_groups.pop(record["id"], None)
        image = _load_image(root / record["rel_path"])
        width, height = image.size
        resized = image.resize((1280, 1280), Image.Resampling.BILINEAR)
        tensor = np.asarray(resized, dtype=np.float32).transpose(2, 0, 1)[None] / 255.0
        sizes = np.array([[width, height]], dtype=np.int64)
        labels, boxes, scores = session.run(None, {"images": tensor, "orig_target_sizes": sizes})
        rel_parent = Path(record["rel_path"]).parent
        target_dir = output / rel_parent
        target_dir.mkdir(parents=True, exist_ok=True)
        seen = seen_hashes.setdefault(record["id"], set())

        frames = postprocess(
            labels[0], boxes[0], scores[0], width, height, conf, class_id=2, min_size=16
        )
        saved_frames = 0
        ensure_group(frame_groups, record, index, width, height, "frames")
        for score, box in frames:
            crop = _crop_frame(image, box, margin, max_pad)
            digest = hashlib.sha1(crop.tobytes()).hexdigest()
            if digest in seen:
                continue
            seen.add(digest)
            saved_frames += 1
            name = f"{Path(record['rel_path']).stem}_f{saved_frames:02d}.jpg"
            crop.save(target_dir / name, quality=92, optimize=True)
            group = ensure_group(frame_groups, record, index, width, height, "frames")
            group["frames"].append(
                {
                    "crop": (Path(rel_parent) / name).as_posix(),
                    "frame_index": saved_frames,
                    "confidence": round(score, 4),
                    "box": [round(value, 1) for value in box],
                    "crop_hash": digest,
                }
            )
        total_frames += saved_frames

        if crop_text:
            texts = postprocess(
                labels[0], boxes[0], scores[0], width, height, conf, class_id=1, min_size=8
            )
            text_dir = text_output / rel_parent
            text_dir.mkdir(parents=True, exist_ok=True)
            saved_texts = 0
            ensure_group(text_groups, record, index, width, height, "texts")
            seen = set()
            for score, box in texts:
                crop = _crop_frame(image, box, margin, max_pad)
                digest = hashlib.sha1(crop.tobytes()).hexdigest()
                if digest in seen:
                    continue
                seen.add(digest)
                saved_texts += 1
                name = f"{Path(record['rel_path']).stem}_t{saved_texts:02d}.png"
                crop.save(text_dir / name, format="PNG", optimize=True)
                group = ensure_group(text_groups, record, index, width, height, "texts")
                group["texts"].append(
                    {
                        "path": (Path(rel_parent) / name).as_posix(),
                        "text_index": saved_texts,
                        "confidence": round(score, 4),
                        "box": [round(value, 1) for value in box],
                        "crop_hash": digest,
                    }
                )
            total_texts += saved_texts
        logger.progress(
            (index + 1) / max(len(images), 1) * 100,
            f"RT-DETR {index + 1}/{len(images)} · {total_frames} 格 · {total_texts} text",
        )

    logger.timed(f"RT-DETR inference {len(images)} 页", time.perf_counter() - infer_started)
    total_frames = sum(len(group.get("frames", [])) for group in frame_groups.values())
    total_texts = sum(len(group.get("texts", [])) for group in text_groups.values())
    logger.log(f"增量：跳过 {skipped_pages} 页，当前 {total_frames} frame / {total_texts} text")
    storage.atomic_write_json(
        output / "frames_manifest.json",
        {
            "workspace_id": workspace_id,
            "source_dataset_id": dataset_id,
            "image_count": len(frame_groups),
            "frame_count": total_frames,
            "parameters": parameters,
            "output_dir": str(output),
            "images": list(frame_groups.values()),
        },
    )
    logger.log(f"裁切完成，注册数据集: {output}")
    source_index_parent = storage.index_parent_for(workspace_id, dataset_id)
    frames_index_parent = storage.safe_index_name(f"{source_index_parent}__frames")
    frames_dataset = storage.register_dataset(workspace_id, str(output), "frames", f"Frame 拆分（裁切格子） · {dataset.get('label', dataset_id)}", index_parent=frames_index_parent)
    if crop_text:
        storage.atomic_write_json(
            text_output / "text_manifest.json",
            {
                "source_dataset_id": dataset_id,
                "parameters": parameters,
                "workspace_id": workspace_id,
                "image_count": len(text_groups),
                "text_count": total_texts,
                "output_dir": str(text_output),
                "images": list(text_groups.values()),
            },
        )
        logger.log(f"text 裁切完成: {total_texts} 个 · {text_output}")
    return {
        "frame_count": total_frames,
        "text_count": total_texts,
        "text_output_dir": str(text_output) if crop_text else "",
        "output_dir": str(output),
        "dataset_id": frames_dataset["dataset_id"],
    }


# ---------------------------------------------------------------------------
# YOLO balloon masks
# ---------------------------------------------------------------------------

def balloon_masks_job(config: dict, logger: JobLogger, stop_event) -> dict:
    from ultralytics import YOLO

    workspace_id = config["workspace_id"]
    dataset_id = config["dataset_id"]
    dataset = storage.get_dataset(workspace_id, dataset_id)
    if dataset is None:
        raise FileNotFoundError(f"数据集不存在: {dataset_id}")
    if not YOLO_BALLOON_MODEL.exists():
        raise FileNotFoundError(f"YOLO balloon 模型缺失: {YOLO_BALLOON_MODEL}")
    base_output = Path(dataset["root"]).resolve().parent
    output = Path(config.get("output_dir") or (base_output / "masks")).resolve()
    output.mkdir(parents=True, exist_ok=True)
    conf = float(config.get("conf", 0.25))
    iou = float(config.get("iou", 0.7))
    overlay = bool(config.get("overlay", False))
    logger.log("YOLO balloon: 初始化模型…")
    mask_init_started = time.perf_counter()
    model = YOLO(str(YOLO_BALLOON_MODEL))
    logger.timed("YOLO model init", time.perf_counter() - mask_init_started)
    images = dataset.get("images", [])
    root = Path(dataset["root"])
    records = []
    mask_infer_started = time.perf_counter()
    logger.log(f"YOLO balloon: {len(images)} frame")
    for index, record in enumerate(images):
        _check(stop_event)
        path = root / record["rel_path"]
        image = _load_image(path)
        result = model.predict(
            source=image,
            conf=conf,
            iou=iou,
            retina_masks=True,
            verbose=False,
            device=0,
        )[0]
        mask = Image.new("L", image.size, 0)
        draw = ImageDraw.Draw(mask)
        balloons = 0
        if result.masks is not None and result.boxes is not None:
            for idx, box in enumerate(result.boxes):
                class_id = int(box.cls[0])
                name = str(result.names[class_id])
                if name != "balloon":
                    continue
                if idx < len(result.masks.xy):
                    points = result.masks.xy[idx]
                    if len(points) >= 3:
                        draw.polygon([(float(x), float(y)) for x, y in points], fill=255)
                        balloons += 1
        mask_rel = Path(record["rel_path"]).with_suffix(".png")
        mask_path = output / mask_rel
        mask_path.parent.mkdir(parents=True, exist_ok=True)
        mask.save(mask_path)
        if overlay:
            preview = image.copy()
            tint = Image.blend(image, Image.new("RGB", image.size, (32, 160, 255)), 0.5)
            preview.paste(tint, mask=mask)
            preview_path = output / Path(record["rel_path"]).with_name(Path(record["rel_path"]).stem + "_overlay.jpg")
            preview.save(preview_path, quality=88, optimize=True)
        records.append(
            {
                "source": record["rel_path"],
                "source_stamp": storage.file_stamp(path),
                "mask": str(mask_rel).replace("\\", "/"),
                "balloons": balloons,
            }
        )
        logger.progress((index + 1) / max(len(images), 1) * 100, f"YOLO {index + 1}/{len(images)}")
    logger.timed(f"YOLO inference {len(records)} frame", time.perf_counter() - mask_infer_started)
    storage.atomic_write_json(
        output / "manifest.json",
        {
            "dataset_id": dataset_id,
            "workspace_id": workspace_id,
            "count": len(records),
            "conf": conf,
            "iou": iou,
            "overlay": overlay,
            "output_dir": str(output),
            "items": records,
        },
    )
    return {"mask_count": len(records), "output_dir": str(output)}


# ---------------------------------------------------------------------------
# Script OCR / reading order
# ---------------------------------------------------------------------------

def script_ocr_job(config: dict, logger: JobLogger, stop_event) -> dict:
    names = config.get("text_outputs") or [config.get("text_output")]
    if not all(names):
        raise ValueError("缺少 text 输出目录")
    _check(stop_event)
    provider = str(config.get("provider") or "tensorrt").lower()
    batch_size = max(1, min(64, int(config.get("batch_size") or 8)))
    max_new_tokens = max(16, min(512, int(config.get("max_new_tokens") or 128)))
    sort_mode = str(config.get("sort_mode") or "auto").lower()
    logger.progress(0, f"加载 Hayai OCR：{provider} / batch {batch_size} · 共 {len(names)} 部")
    engine = ocr.HayaiOCR(provider=provider, batch_size=batch_size, max_new_tokens=max_new_tokens, logger=logger)
    logger.log(f"OCR provider: {engine.provider}")
    result = {"outputs": {}, "failures": {}}
    logger.status["result"] = result
    for index, name in enumerate(names):
        _check(stop_event)
        label = f"[{index + 1}/{len(names)}] {name}"
        def progress(fraction, message):
            logger.progress(100 * (index + fraction) / len(names), f"{label} · {message}")
        progress(0, "开始识别")
        try:
            book = _ocr_one_book(name, provider, batch_size, max_new_tokens, sort_mode,
                                 engine, logger, stop_event, progress)
        except JobStopped:
            raise
        except Exception as exc:
            result["failures"][name] = str(exc)
            logger.log(f"{label} 失败：{traceback.format_exc()}", "error")
            progress(1, f"失败：{exc}")
        else:
            result["outputs"][name] = book
            if len(names) == 1:
                result.update(book)  # Retain the original single-book result fields.
            progress(1, "已保存剧本")
    return result


def _ocr_one_book(text_name, provider, batch_size, max_new_tokens, sort_mode, engine, logger, stop_event, progress):
    text_dir = storage.text_output_dir(text_name)
    manifest_path = storage.text_manifest_path(text_name)
    manifest = storage.read_json(manifest_path)
    if not manifest:
        raise FileNotFoundError(f"text_manifest.json 不存在: {manifest_path}")
    workspace_id = manifest.get("workspace_id", "")
    source_dataset_id = manifest.get("source_dataset_id", "")
    workspace = storage.load_workspace(workspace_id)
    source_dataset = storage.get_dataset(workspace_id, source_dataset_id) if source_dataset_id else None
    source_root = Path(source_dataset["root"]) if source_dataset else Path((workspace or {}).get("source_root", ""))
    if not source_root.exists():
        raise FileNotFoundError(f"原图目录不存在: {source_root}")

    groups = manifest.get("images") or []
    records = []
    for group_index, group in enumerate(groups):
        for text in group.get("texts") or []:
            crop_path = text_dir / Path(text.get("path", ""))
            if not crop_path.is_file():
                raise FileNotFoundError(f"text 裁切图不存在: {crop_path}")
            box = text.get("box") or [0, 0, 1, 1]
            records.append(
                {
                    "group_index": group_index,
                    "crop_path": crop_path,
                    "box": [float(value) for value in box],
                    "confidence": float(text.get("confidence", 0) or 0),
                    "text_index": int(text.get("text_index", 0) or 0),
                }
            )
    if not records:
        raise ValueError("text 清单里没有可 OCR 的裁切图")

    texts = [""] * len(records)
    total = len(records)
    ocr_infer_started = time.perf_counter()
    for start in range(0, total, batch_size):
        _check(stop_event)
        chunk = records[start : start + batch_size]
        images = []
        for record in chunk:
            try:
                with Image.open(record["crop_path"]) as image:
                    images.append(image.convert("RGB"))
            except OSError as exc:
                raise OSError(f"无法读取 text 裁切图: {record['crop_path']}") from exc
        predictions = engine.ocr_batch(images, max_new_tokens=max_new_tokens)
        for offset, value in enumerate(predictions):
            texts[start + offset] = value
        progress(.05 + (start + len(chunk)) / total * .85, f"OCR {start + len(chunk)}/{total}")
    logger.timed(f"Hayai OCR inference {total} text", time.perf_counter() - ocr_infer_started)

    by_group: dict[int, list[dict]] = {}
    for record, value in zip(records, texts):
        value = (value or "").strip()
        item = {
            "text": value,
            "language": ocr.detect_language(value),
            "box": record["box"],
            "crop": record["crop_path"].relative_to(text_dir).as_posix(),
            "confidence": record["confidence"],
            "source_text_index": record["text_index"],
        }
        by_group.setdefault(record["group_index"], []).append(item)

    script_images = []
    language_counts: dict[str, int] = {}
    layouts = set()
    for group_index, group in enumerate(groups):
        items = ocr.dedup_text_items(by_group.get(group_index, []))
        ordered, layout = ocr.sort_text_items(items, sort_mode)
        layouts.add(layout)
        for order, item in enumerate(ordered, 1):
            item["order"] = order
            language_counts[item["language"]] = language_counts.get(item["language"], 0) + 1
        source_rel = group.get("source", "")
        source_path = source_root / Path(source_rel)
        if not source_path.is_file():
            raise FileNotFoundError(f"原图不存在: {source_path}")
        script_images.append(
            {
                "image_id": group.get("image_id", ""),
                "source_index": group.get("source_index", group_index),
                "source_rel_path": source_rel,
                "source_path": str(source_path),
                "source_width": group.get("source_width", 0),
                "source_height": group.get("source_height", 0),
                "text_count": len(ordered),
                "layout": layout,
                "plain_text": "\n".join(item["text"] for item in ordered if item["text"]),
                "texts": ordered,
            }
        )

    script = {
        "text_output": text_name,
        "workspace_id": workspace_id,
        "source_dataset_id": source_dataset_id,
        "source_root": str(source_root),
        "provider": engine.provider,
        "provider_requested": provider,
        "batch_size": batch_size,
        "max_new_tokens": max_new_tokens,
        "sort_mode": sort_mode,
        "layout": layouts.pop() if len(layouts) == 1 else "mixed",
        "image_count": len(script_images),
        "text_count": sum(image["text_count"] for image in script_images),
        "language_counts": language_counts,
        "created_at": time.strftime("%Y-%m-%d %H:%M:%S"),
        "plain_text": "\n\n".join(
            f"{image['source_rel_path']}\n{image['plain_text']}" for image in script_images
        ),
        "images": script_images,
    }
    output_path = storage.script_path_for_text(text_name)
    _check(stop_event)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    storage.atomic_write_json(output_path, script)
    return {
        "script_path": str(output_path),
        "image_count": script["image_count"],
        "text_count": script["text_count"],
        "language_counts": language_counts,
        "provider": engine.provider,
    }


# ---------------------------------------------------------------------------
# Entry
# ---------------------------------------------------------------------------

def worker_entry(job_id, job_type, config, log_path, status_path, stop_event):
    import logging

    logging.getLogger("torch.distributed.elastic.multiprocessing.redirects").setLevel(logging.ERROR)
    setup_dll_paths()
    logger = JobLogger(job_id, job_type, log_path, status_path)
    job_started = time.perf_counter()
    try:
        if job_type == "vectorize":
            result = vectorize_job(config, logger, stop_event)
        elif job_type == "crop_frames":
            result = crop_frames_job(config, logger, stop_event)
        elif job_type == "balloon_masks":
            result = balloon_masks_job(config, logger, stop_event)
        elif job_type == "image_workflow":
            from .image_worker import execute
            result = execute(config, logger, stop_event)
        elif job_type == "layers":
            from .layer_worker import execute
            result = execute(config, logger, stop_event)
        elif job_type == "script_ocr":
            result = script_ocr_job(config, logger, stop_event)
            if result["failures"]:
                logger.error(f"剧本已保存 {len(result['outputs'])} 部，失败 {len(result['failures'])} 部")
                return
        else:
            raise ValueError(f"未知任务类型: {job_type}")
        logger.complete(result)
    except JobStopped:
        logger.stopped()
    except Exception as exc:  # noqa: BLE001
        logger.timed(f"{job_type} failed", time.perf_counter() - job_started)
        detail = traceback.format_exc()
        logger.log(detail, "error")
        logger.error(str(exc)[:500] if job_type in ("layers", "image_workflow") else "任务失败，详见后台 CMD")
