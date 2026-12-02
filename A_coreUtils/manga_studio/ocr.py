"""Hayai OCR (TensorRT) + manga text reading-order helpers."""

from __future__ import annotations

import importlib.util
import re
import sys
import threading
import time
from contextlib import contextmanager
from functools import lru_cache
from pathlib import Path

from . import config

_KANA_RE = re.compile(r"[\u3040-\u30ff\u31f0-\u31ff]")
_HANGUL_RE = re.compile(r"[\u1100-\u11ff\u3130-\u318f\uac00-\ud7af]")
_HAN_RE = re.compile(r"[\u3400-\u9fff\uf900-\ufaff]")
_LATIN_RE = re.compile(r"[A-Za-z]")


def detect_language(text: str) -> str:
    value = text or ""
    if _KANA_RE.search(value):
        return "ja"
    if _HANGUL_RE.search(value):
        return "ko"
    if _HAN_RE.search(value):
        return "zh"
    if _LATIN_RE.search(value):
        return "en"
    return "unknown"


def _overlap(first: tuple[float, float], second: tuple[float, float]) -> float:
    return max(0.0, min(first[1], second[1]) - max(first[0], second[0]))


def box_iou(first: list[float], second: list[float]) -> float:
    x1 = max(first[0], second[0])
    y1 = max(first[1], second[1])
    x2 = min(first[2], second[2])
    y2 = min(first[3], second[3])
    inter = max(0.0, x2 - x1) * max(0.0, y2 - y1)
    area1 = max(0.0, first[2] - first[0]) * max(0.0, first[3] - first[1])
    area2 = max(0.0, second[2] - second[0]) * max(0.0, second[3] - second[1])
    return inter / max(1e-9, area1 + area2 - inter)


def dedup_text_items(items: list[dict]) -> list[dict]:
    kept: list[dict] = []
    for item in sorted(items, key=lambda current: current.get("confidence", 0), reverse=True):
        duplicate = False
        for other in kept:
            if box_iou(item["box"], other["box"]) < 0.75:
                continue
            if item["text"] == other["text"] or not item["text"] or not other["text"]:
                duplicate = True
                break
        if not duplicate:
            kept.append(item)
    return kept


def _column_sort(items: list[dict]) -> list[dict]:
    columns: list[dict] = []
    for item in sorted(items, key=lambda current: (current["box"][0], current["box"][1]), reverse=True):
        x1, _, x2, _ = item["box"]
        width = max(1.0, x2 - x1)
        target = None
        for column in columns:
            overlap = _overlap((x1, x2), column["x"])
            min_width = max(1.0, min(width, column["x"][1] - column["x"][0]))
            if overlap >= min_width * 0.30 or abs((x1 + x2) / 2 - sum(column["x"]) / 2) <= max(width, column["x"][1] - column["x"][0]) * 0.55:
                target = column
                break
        if target is None:
            columns.append({"x": (x1, x2), "items": [item]})
        else:
            target["x"] = (min(target["x"][0], x1), max(target["x"][1], x2))
            target["items"].append(item)
    columns.sort(key=lambda column: column["x"][1], reverse=True)
    ordered: list[dict] = []
    for column in columns:
        ordered.extend(sorted(column["items"], key=lambda item: (item["box"][1], item["box"][0])))
    return ordered


def _row_sort(items: list[dict]) -> list[dict]:
    rows: list[dict] = []
    for item in sorted(items, key=lambda current: (current["box"][1], current["box"][0])):
        _, y1, _, y2 = item["box"]
        height = max(1.0, y2 - y1)
        target = None
        for row in rows:
            overlap = _overlap((y1, y2), row["y"])
            min_height = max(1.0, min(height, row["y"][1] - row["y"][0]))
            if overlap >= min_height * 0.30 or abs((y1 + y2) / 2 - sum(row["y"]) / 2) <= max(height, row["y"][1] - row["y"][0]) * 0.55:
                target = row
                break
        if target is None:
            rows.append({"y": (y1, y2), "items": [item]})
        else:
            target["y"] = (min(target["y"][0], y1), max(target["y"][1], y2))
            target["items"].append(item)
    rows.sort(key=lambda row: row["y"][0])
    ordered: list[dict] = []
    for row in rows:
        ordered.extend(sorted(row["items"], key=lambda item: (item["box"][0], item["box"][1])))
    return ordered


def sort_text_items(items: list[dict], mode: str = "auto") -> tuple[list[dict], str]:
    if not items:
        return [], "horizontal_ltr"
    ratio = sum(1 for item in items if item["box"][3] - item["box"][1] >= (item["box"][2] - item["box"][0]) * 1.05) / len(items)
    japanese = sum(1 for item in items if item.get("language") == "ja") / len(items)
    if mode == "vertical":
        vertical = True
    elif mode == "horizontal":
        vertical = False
    else:
        vertical = ratio >= 0.50 or (japanese >= 0.20 and ratio >= 0.20)
    return (_column_sort(items) if vertical else _row_sort(items)), ("vertical_rtl" if vertical else "horizontal_ltr")


@lru_cache(maxsize=1)
def _official_module():
    path = config.HAYAI_OCR_DIR / "inference_onnx.py"
    if not path.exists():
        raise FileNotFoundError(f"Hayai OCR 推理代码缺失: {path}")
    spec = importlib.util.spec_from_file_location("manga_studio_hayai_inference", path)
    if spec is None or spec.loader is None:
        raise ImportError(f"无法加载: {path}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


@contextmanager
def _heartbeat(label, logger, interval=5):
    stopped = threading.Event()
    started = time.time()

    def beat():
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


class HayaiOCR:
    def __init__(self, provider: str = "tensorrt", batch_size: int = 16, max_new_tokens: int = 128, logger=None):
        if not config.HAYAI_OCR_DIR.exists():
            raise FileNotFoundError(f"Hayai OCR 模型缺失: {config.HAYAI_OCR_DIR}")
        provider = "cuda" if provider == "cuda" else "tensorrt"
        batch_size = max(1, min(64, int(batch_size or 16)))
        max_new_tokens = max(16, min(512, int(max_new_tokens or 128)))
        cache_dir = config.TRT_ROOT / "hayai_ocr" / f"bs{batch_size}_fp16"
        cache_dir.mkdir(parents=True, exist_ok=True)
        module = _official_module()
        base = module.HayaiONNXPipeline

        class Pipeline(base):
            def __init__(self):
                d = Path(config.HAYAI_OCR_DIR)
                self.meta = module.json.loads((d / "hayai_onnx_config.json").read_text(encoding="utf-8"))
                self.tokenizer = module.Tokenizer.from_file(str(d / "tokenizer.json"))
                self.pos_w = module.np.load(d / "pos_embedding.npy")
                self.pos_side = round(self.pos_w.shape[0] ** 0.5)
                self.pos_grid = self.pos_w.reshape(self.pos_side, self.pos_side, -1).astype(module.np.float32)
                sess_opts = module.ort.SessionOptions()
                sess_opts.graph_optimization_level = module.ort.GraphOptimizationLevel.ORT_ENABLE_ALL
                sess_opts.log_severity_level = 3
                if provider == "tensorrt":
                    prefill_options = {
                        "trt_fp16_enable": True,
                        "trt_engine_cache_enable": True,
                        "trt_engine_cache_path": str(cache_dir),
                        "trt_engine_cache_prefix": "prefill",
                        "trt_timing_cache_enable": True,
                        "trt_timing_cache_path": str(cache_dir),
                        "trt_max_workspace_size": 4 * 1024**3,
                        "trt_builder_optimization_level": 3,
                        "trt_profile_min_shapes": "pixel_values:1x64x768,pos_embeds:1x64x768,spatial_shapes:1x2,bos_ids:1x1,l_vis_arange:1",
                        "trt_profile_opt_shapes": "pixel_values:1x256x768,pos_embeds:1x256x768,spatial_shapes:1x2,bos_ids:1x1,l_vis_arange:64",
                        "trt_profile_max_shapes": f"pixel_values:{batch_size}x512x768,pos_embeds:{batch_size}x512x768,spatial_shapes:{batch_size}x2,bos_ids:{batch_size}x1,l_vis_arange:512",
                    }
                    decode_options = {
                        "trt_fp16_enable": True,
                        "trt_engine_cache_enable": True,
                        "trt_engine_cache_path": str(cache_dir),
                        "trt_engine_cache_prefix": "decode",
                        "trt_timing_cache_enable": True,
                        "trt_timing_cache_path": str(cache_dir),
                        "trt_max_workspace_size": 4 * 1024**3,
                        "trt_builder_optimization_level": 3,
                        "trt_profile_min_shapes": "input_ids:1x1,past_attention_mask:1x1,position_id:1,k_cache_in:12x1x2x1x64,v_cache_in:12x1x2x1x64",
                        "trt_profile_opt_shapes": "input_ids:1x1,past_attention_mask:1x128,position_id:1,k_cache_in:12x1x2x128x64,v_cache_in:12x1x2x128x64",
                        "trt_profile_max_shapes": f"input_ids:{batch_size}x1,past_attention_mask:{batch_size}x1024,position_id:1,k_cache_in:12x{batch_size}x2x1024x64,v_cache_in:12x{batch_size}x2x1024x64",
                    }
                    providers_prefill = [("TensorrtExecutionProvider", prefill_options), "CUDAExecutionProvider"]
                    providers_decode = [("TensorrtExecutionProvider", decode_options), "CUDAExecutionProvider"]
                else:
                    providers_prefill = providers_decode = ["CUDAExecutionProvider"]
                self.prefill_sess = module.ort.InferenceSession(str(d / "hayai_prefill_fp16.onnx"), sess_opts, providers=providers_prefill)
                self.decode_sess = module.ort.InferenceSession(str(d / "hayai_decode_fp16.onnx"), sess_opts, providers=providers_decode)

        if logger is not None:
            logger.log(f"Hayai OCR: 初始化 {provider} engine（batch={batch_size}）…")
        init_started = time.perf_counter()
        with _heartbeat("Hayai OCR TensorRT engine", logger):
            self.pipeline = Pipeline()
        if logger is not None:
            if hasattr(logger, "timed"):
                logger.timed("Hayai OCR model init", time.perf_counter() - init_started)
            logger.log("Hayai OCR: engine 就绪")
        expected = "TensorrtExecutionProvider" if provider == "tensorrt" else "CUDAExecutionProvider"
        for session in (self.pipeline.prefill_sess, self.pipeline.decode_sess):
            if session.get_providers()[:1] != [expected]:
                raise RuntimeError(f"OCR 请求的后端 {expected} 未启用：{session.get_providers()}")
        self.provider = provider
        self.batch_size = batch_size
        self.max_new_tokens = max_new_tokens

    def ocr_batch(self, images, max_new_tokens: int | None = None) -> list[str]:
        return list(self.pipeline.ocr(
            images,
            max_patches="auto",
            max_new_tokens=max_new_tokens or self.max_new_tokens,
            batch_size=self.batch_size,
        ))
