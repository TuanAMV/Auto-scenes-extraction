# -*- coding: utf-8 -*-
# This file must be saved in UTF-8 (no BOM).

"""See-through single-image layer decomposition service.

The heavy upstream code is vendored under ``templates.vendor`` and is
imported lazily so the Flask app can start without loading torch/diffusers.
"""

from __future__ import annotations

import gc
import json
import os
import sys
import threading
import time
import uuid
from datetime import datetime
from pathlib import Path
from typing import Any, Callable, Dict, Iterable, List, Optional, Tuple

import cv2
import numpy as np
from PIL import Image

from path_resolver import PathResolver
from ..manga_studio.model_registry import MANIFEST, paths
from .visible_parts import split_visible

LAYERDIFF_REPO_ID = MANIFEST["layerdiff"]["repo"]
DEPTH_REPO_ID = MANIFEST["marigold"]["repo"]
DEPTH_REPO_ALIASES = tuple(MANIFEST["marigold"]["aliases"])
SEE_THROUGH_DISPLAY_NAME = "See-through"

_INFERENCE_UTILS_MODULE = (
    "templates.vendor.see_through_common.utils.inference_utils"
)

ProgressCallback = Callable[[str, str], None]


def _noop_progress(stage: str, message: str) -> None:
    del stage, message


class SeeThroughLayerService:
    """Decompose an image into layered RGBA parts with See-through."""

    FRAME_EXTS = frozenset({
        ".jpg", ".jpeg", ".png", ".bmp", ".webp",
        ".jfif", ".tif", ".tiff",
    })

    LAYERDIFF_REQUIRED = (
        "model_index.json",
        "scheduler/scheduler_config.json",
        "text_encoder/model.safetensors",
        "text_encoder_2/model.safetensors",
        "unet/diffusion_pytorch_model.safetensors",
        "trans_vae/diffusion_pytorch_model.safetensors",
        "vae/diffusion_pytorch_model.safetensors",
    )
    DEPTH_REQUIRED = (
        "model_index.json",
        "scheduler/scheduler_config.json",
        "text_encoder/model.safetensors",
        "unet/diffusion_pytorch_model.safetensors",
        "vae/diffusion_pytorch_model.safetensors",
    )

    def __init__(self, resolver: Optional[PathResolver] = None):
        self.resolver = resolver or PathResolver()
        self.project_root = self.resolver.get_project_root().resolve()
        self.models_root = self.project_root / "models"
        self.output_root = self.project_root / "temp" / "see_through_layers"
        self.output_root.mkdir(parents=True, exist_ok=True)

        self._run_lock = threading.RLock()
        self._layer_pipeline_loaded = False
        self._loaded_low_vram: Optional[bool] = None

    # ------------------------------------------------------------------
    #  Model discovery
    # ------------------------------------------------------------------
    def _model_roots(self, repo_id: str,
                     aliases: Iterable[str] = ()) -> List[Path]:
        key = "marigold" if repo_id == DEPTH_REPO_ID else "layerdiff"
        preferred, _ = paths(key, self.models_root)
        names: List[str] = []
        for rid in (repo_id, *aliases):
            names.extend([
                f"models--{rid.replace('/', '--')}",
                rid.replace("/", "--"),
                rid.replace("/", "_"),
                rid,
            ])
        roots: List[Path] = [preferred]
        seen = set()
        for name in names:
            candidates = [self.models_root / name]
            if name.startswith("models--"):
                hf_home = os.environ.get("HF_HOME")
                if hf_home:
                    candidates.append(Path(hf_home) / "hub" / name)
                candidates.append(
                    Path.home() / ".cache" / "huggingface" / "hub" / name
                )
            for path in candidates:
                key = str(path.resolve()) if path.exists() else str(path)
                if key in seen:
                    continue
                seen.add(key)
                roots.append(path)
        return roots

    @staticmethod
    def _snapshot_dirs(root: Path) -> Iterable[Path]:
        if not root.is_dir():
            return
        if (root / "model_index.json").is_file() or (root / "config.json").is_file():
            yield root
        snapshots = root / "snapshots"
        if not snapshots.is_dir():
            return
        for child in sorted(snapshots.iterdir(), reverse=True):
            if child.is_dir() and (
                (child / "model_index.json").is_file()
                or (child / "config.json").is_file()
            ):
                yield child

    @staticmethod
    def _is_valid_safetensors(path: Path) -> bool:
        """Reject zero-filled/preallocated or truncated safetensors files."""
        try:
            with open(path, "rb") as handle:
                raw = handle.read(8)
                if len(raw) < 8:
                    return False
                header_len = int.from_bytes(raw, "little")
                if header_len <= 0 or header_len > 100_000_000:
                    return False
                header = handle.read(header_len)
                if len(header) != header_len:
                    return False
                json.loads(header)
            return True
        except Exception:
            return False

    @classmethod
    def _is_complete(cls, snapshot: Optional[Path],
                     required: Iterable[str]) -> bool:
        if snapshot is None or not snapshot.is_dir():
            return False
        manifest_path = snapshot / "download_manifest.json"
        if manifest_path.is_file():
            try:
                manifest = json.loads(
                    manifest_path.read_text(encoding="utf-8")
                )
                for rel, expected_size in (manifest.get("files") or {}).items():
                    path = snapshot / rel
                    if not path.is_file():
                        return False
                    if int(expected_size) > 0 and path.stat().st_size != int(expected_size):
                        return False
            except Exception:
                return False
        for rel in required:
            path = snapshot / rel
            if not path.is_file():
                return False
            if path.suffix.lower() == ".safetensors":
                if not cls._is_valid_safetensors(path):
                    return False
        return True

    def _locate_model(
        self,
        repo_id: str,
        aliases: Iterable[str],
        required: Iterable[str],
    ) -> Tuple[Optional[Path], Optional[Path]]:
        """Return (complete_snapshot, display_root_or_partial_snapshot)."""
        required = tuple(required)
        display: Optional[Path] = None
        for root in self._model_roots(repo_id, aliases):
            for snapshot in self._snapshot_dirs(root):
                if display is None:
                    display = snapshot
                if self._is_complete(snapshot, required):
                    return snapshot, snapshot
        return None, display

    def _require_layerdiff(self) -> Path:
        snapshot, display = self._locate_model(
            LAYERDIFF_REPO_ID, (), self.LAYERDIFF_REQUIRED
        )
        if snapshot is not None:
            return snapshot
        where = self.models_root / LAYERDIFF_REPO_ID.replace("/", "--")
        if display is not None:
            where = display
        raise FileNotFoundError(
            "See-through LayerDiff 3D 模型不完整或未下载。\n"
            f"期望目录: {where}\n"
            "推荐运行: python download_see_through.py --models layerdiff\n"
            "（也支持 download_hf.py，仓库 "
            f"{LAYERDIFF_REPO_ID}）。"
        )

    def _require_depth(self) -> Path:
        snapshot, display = self._locate_model(
            DEPTH_REPO_ID, DEPTH_REPO_ALIASES, self.DEPTH_REQUIRED
        )
        if snapshot is not None:
            return snapshot
        where = self.models_root / DEPTH_REPO_ID.replace("/", "--")
        if display is not None:
            where = display
        raise FileNotFoundError(
            "See-through Marigold 深度模型不完整或未下载。\n"
            f"期望目录: {where}\n"
            "推荐运行: python download_see_through.py --models depth\n"
            "（也支持 download_hf.py，仓库 "
            f"{DEPTH_REPO_ID}）。"
        )

    def _inference_loaded(self) -> bool:
        module = sys.modules.get(_INFERENCE_UTILS_MODULE)
        if module is None:
            return self._layer_pipeline_loaded
        return bool(
            getattr(module, "layerdiff_pipeline", None)
            or getattr(module, "marigold_pipeline", None)
        )

    def _is_busy(self) -> bool:
        acquired = self._run_lock.acquire(blocking=False)
        if acquired:
            self._run_lock.release()
            return False
        return True

    def is_busy(self) -> bool:
        return self._is_busy()

    def status(self) -> Dict[str, Any]:
        layerdiff, _ = self._locate_model(
            LAYERDIFF_REPO_ID, (), self.LAYERDIFF_REQUIRED
        )
        depth, _ = self._locate_model(
            DEPTH_REPO_ID, DEPTH_REPO_ALIASES, self.DEPTH_REQUIRED
        )
        missing = []
        if layerdiff is None:
            missing.append("layerdiff")
        if depth is None:
            missing.append("depth")
        return {
            "model": "see-through",
            "display": SEE_THROUGH_DISPLAY_NAME,
            "models_root": str(self.models_root),
            "layerdiff": {
                "repo": LAYERDIFF_REPO_ID,
                "present": layerdiff is not None,
                "dir": str(
                    layerdiff
                    or (self.models_root / LAYERDIFF_REPO_ID.replace("/", "--"))
                ),
            },
            "depth": {
                "repo": DEPTH_REPO_ID,
                "present": depth is not None,
                "dir": str(
                    depth
                    or (self.models_root / DEPTH_REPO_ID.replace("/", "--"))
                ),
            },
            "loaded": self._inference_loaded(),
            "busy": self._is_busy(),
            "missing": missing,
            "defaults": {
                "resolution": 768,
                "depth_resolution": 768,
                "inference_steps": 30,
                "seed": 42,
                "low_vram": False,
                "tblr_split": False,
            },
        }

    # ------------------------------------------------------------------
    #  Helpers
    # ------------------------------------------------------------------
    def _to_relpath(self, path: Path) -> str:
        try:
            return path.resolve().relative_to(self.project_root).as_posix()
        except Exception:
            return str(path.resolve())

    def _resolve_source(self, source_path: str) -> Path:
        source = Path(self.resolver.resolve(source_path)).resolve()
        if not source.is_file():
            raise FileNotFoundError(f"图片不存在: {source}")
        if source.suffix.lower() not in self.FRAME_EXTS:
            raise ValueError(f"不支持的图片类型: {source.suffix}")
        return source

    def _resolve_output_root(self, save_to_output_dir: bool,
                             output_dir: str) -> Path:
        if not save_to_output_dir:
            return self.output_root
        out_text = str(output_dir or "").strip()
        if not out_text:
            raise ValueError("启用“输出到指定文件夹”时必须填写 output_dir")
        root = Path(self.resolver.resolve(out_text)).resolve()
        root.mkdir(parents=True, exist_ok=True)
        return root

    def _new_job_dir(self, base_root: Path) -> Path:
        stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        job_dir = base_root / "image" / f"{stamp}_{uuid.uuid4().hex[:8]}"
        job_dir.mkdir(parents=True, exist_ok=False)
        return job_dir

    @staticmethod
    def _normalise_resolution(value: Any, default: int = 768) -> int:
        try:
            resolution = int(value)
        except (TypeError, ValueError):
            resolution = default
        resolution = max(512, min(1280, resolution))
        return int(round(resolution / 64.0) * 64)

    @staticmethod
    def _normalise_depth_resolution(value: Any) -> int:
        try:
            resolution = int(value)
        except (TypeError, ValueError):
            return 768
        if resolution == -1:
            return -1
        resolution = max(512, min(1280, resolution))
        return int(round(resolution / 64.0) * 64)

    @staticmethod
    def _normalise_steps(value: Any, default: int = 30) -> int:
        try:
            steps = int(value)
        except (TypeError, ValueError):
            steps = default
        return max(4, min(80, steps))

    @staticmethod
    def _normalise_seed(value: Any, default: int = 42) -> int:
        try:
            return int(value)
        except (TypeError, ValueError):
            return default

    @staticmethod
    def _safe_layer_name(tag: str) -> str:
        keep = []
        for char in str(tag):
            if char.isalnum() or char in {"-", "_"}:
                keep.append(char)
            else:
                keep.append("_")
        return "".join(keep).strip("_") or "layer"

    def _get_inference_utils(self):
        from templates.vendor.see_through_common.utils import (
            inference_utils,
        )

        return inference_utils

    @staticmethod
    def _empty_cuda_cache() -> None:
        gc.collect()
        try:
            import torch

            if torch.cuda.is_available():
                torch.cuda.empty_cache()
        except Exception:
            pass

    # ------------------------------------------------------------------
    #  Main pipeline
    # ------------------------------------------------------------------
    def decompose(
        self,
        source_path: str,
        resolution: Any = 768,
        depth_resolution: Any = 768,
        inference_steps: Any = 30,
        seed: Any = 42,
        tblr_split: bool = False,
        low_vram: bool = False,
        save_to_output_dir: bool = False,
        output_dir: str = "",
        progress: Optional[ProgressCallback] = None,
        step_progress: Optional[Callable[[str, int, int], None]] = None,
    ) -> Dict[str, Any]:
        progress = progress or _noop_progress
        source = self._resolve_source(source_path)
        layerdiff_dir = self._require_layerdiff()
        depth_dir = self._require_depth()

        resolution = self._normalise_resolution(resolution)
        depth_resolution = self._normalise_depth_resolution(depth_resolution)
        inference_steps = self._normalise_steps(inference_steps)
        seed = self._normalise_seed(seed)

        with self._run_lock:
            started = time.time()
            progress("prepare", "读取源图")
            pil_image = Image.open(source)
            has_alpha = (
                pil_image.mode in {"RGBA", "LA"}
                or "transparency" in pil_image.info
            )
            input_rgba = np.array(pil_image.convert("RGBA"))
            pil_image.close()
            source_h, source_w = input_rgba.shape[:2]
            crop_box = (0, 0, source_w, source_h)

            base_root = self._resolve_output_root(
                save_to_output_dir, output_dir
            )
            job_dir = self._new_job_dir(base_root)
            src_name = "image"
            input_path = job_dir / f"{src_name}.png"
            Image.fromarray(input_rgba).save(input_path)
            progress("input", f"输入图 {source_w}×{source_h}")

            iu = self._get_inference_utils()

            if (
                self._inference_loaded()
                and self._loaded_low_vram is not None
                and self._loaded_low_vram != bool(low_vram)
            ):
                progress("load", "显存模式已变化，重新加载 See-through 模型")
                self.shutdown()

            progress("load", "加载 See-through（首次运行需数分钟）")
            progress("layerdiff", f"LayerDiff 3D 生成图层（{resolution}px / {inference_steps} 步）")
            self._empty_cuda_cache()
            iu.apply_layerdiff(
                str(input_path),
                str(layerdiff_dir),
                save_dir=str(job_dir),
                seed=seed,
                resolution=resolution,
                num_inference_steps=inference_steps,
                disable_progressbar=True,
                group_offload=bool(low_vram),
                step_progress=step_progress,
            )
            self._layer_pipeline_loaded = True
            self._loaded_low_vram = bool(low_vram)
            self._empty_cuda_cache()

            progress("depth", f"Marigold 推断深度（{depth_resolution if depth_resolution != -1 else '跟随分层'}）")
            iu.apply_marigold(
                str(input_path),
                str(depth_dir),
                save_dir=str(job_dir),
                seed=seed,
                resolution=depth_resolution,
                num_inference_steps=-1,
                disable_progressbar=True,
                group_offload=bool(low_vram),
                step_progress=step_progress,
            )
            self._empty_cuda_cache()

            progress("assemble", "整理图层顺序并生成 PSD")
            src_dir = job_dir / src_name
            iu.further_extr(
                str(src_dir),
                rotate=False,
                save_to_psd=False,
                tblr_split=bool(tblr_split),
            )

            progress("export", "导出图层、预览与元数据")
            export = self._export_layers(
                iu,
                src_dir=src_dir,
                job_dir=job_dir,
                crop_box=crop_box,
                source_size=(source_w, source_h),
                src_name=src_name,
            )

            metadata = {
                "source_path": str(source),
                "mode": "image",
                "crop_bbox": list(crop_box),
                "source_size": [source_w, source_h],
                "resolution": resolution,
                "depth_resolution": depth_resolution,
                "inference_steps": inference_steps,
                "seed": seed,
                "tblr_split": bool(tblr_split),
                "low_vram": bool(low_vram),
                "has_source_alpha": bool(has_alpha),
                "layer_count": len(export["layers"]),
                "outputs": export["outputs"],
                "psd_error": export.get("psd_error"),
                "elapsed_seconds": round(time.time() - started, 2),
            }
            metadata_path = job_dir / "metadata.json"
            metadata_path.write_text(
                json.dumps(metadata, ensure_ascii=False, indent=2),
                encoding="utf-8",
            )

            outputs = dict(export["outputs"])
            outputs["metadata"] = self._to_relpath(metadata_path)
            return {
                "source_path": str(source),
                "job_dir": self._to_relpath(job_dir),
                "outputs": outputs,
                "layers": export["layers"],
                "layer_count": len(export["layers"]),
                "crop_bbox": list(crop_box),
                "source_size": [source_w, source_h],
                "resolution": resolution,
                "depth_resolution": depth_resolution,
                "elapsed_seconds": round(time.time() - started, 2),
                "psd_error": export.get("psd_error"),
            }

    # ------------------------------------------------------------------
    #  Export
    # ------------------------------------------------------------------
    def _export_layers(
        self,
        iu,
        src_dir: Path,
        job_dir: Path,
        crop_box: Tuple[int, int, int, int],
        source_size: Tuple[int, int],
        src_name: str,
    ) -> Dict[str, Any]:
        optimized = src_dir / "optimized"
        info_path = optimized / "info.json"
        if not info_path.is_file():
            raise RuntimeError(
                f"See-through 未生成图层信息: {info_path}"
            )
        info = json.loads(info_path.read_text(encoding="utf-8"))
        parts = info.get("parts") or {}
        if not parts:
            raise RuntimeError("See-through 没有生成任何图层（可能输入图没有主体）")

        crop_x, crop_y, crop_x2, crop_y2 = crop_box
        crop_w = max(1, crop_x2 - crop_x)
        crop_h = max(1, crop_y2 - crop_y)
        source_w, source_h = source_size
        snapshot = job_dir / f"{src_name}.png"
        with Image.open(snapshot) as original:
            source_crop = np.asarray(original.convert("RGBA").crop(crop_box))
        export_dir = job_dir / "aligned"
        export_dir.mkdir(exist_ok=True)

        src_img_path = src_dir / "src_img.png"
        if src_img_path.is_file():
            with Image.open(src_img_path) as src_img:
                canvas_w, canvas_h = src_img.size
        else:
            canvas_w, canvas_h = crop_w, crop_h
        square_size = max(crop_w, crop_h)
        pad_x = max(0, (square_size - crop_w) // 2)
        pad_y = max(0, (square_size - crop_h) // 2)
        resize_interp = (
            cv2.INTER_AREA
            if square_size < max(canvas_w, canvas_h)
            else cv2.INTER_LINEAR
        )

        entries: List[Dict[str, Any]] = []
        for tag, part in parts.items():
            image_path = optimized / f"{tag}.png"
            if not image_path.is_file():
                continue
            with Image.open(image_path) as layer_file:
                layer_img = np.array(layer_file.convert("RGBA"))
            xyxy = part.get("xyxy")
            if not isinstance(xyxy, (list, tuple)) or len(xyxy) != 4:
                xyxy = [0, 0, layer_img.shape[1], layer_img.shape[0]]
            try:
                xyxy = [round(float(value)) for value in xyxy]
            except (TypeError, ValueError):
                xyxy = [0, 0, layer_img.shape[1], layer_img.shape[0]]
            depth_median = part.get("depth_median", 1.0)
            try:
                depth_median = float(depth_median)
            except (TypeError, ValueError):
                depth_median = 1.0

            # optimized/<tag>.png and its xyxy live on the resized square
            # src_img.png canvas. Put it back on that canvas, resize to the
            # original padded square, then crop to the original image crop.
            canvas = np.zeros((canvas_h, canvas_w, 4), dtype=np.uint8)
            ox1, oy1, ox2, oy2 = xyxy
            ix1 = max(0, min(canvas_w, ox1))
            iy1 = max(0, min(canvas_h, oy1))
            ix2 = max(ix1, min(canvas_w, ox2))
            iy2 = max(iy1, min(canvas_h, oy2))
            layer_h = min(layer_img.shape[0] - (iy1 - oy1), iy2 - iy1)
            layer_w = min(layer_img.shape[1] - (ix1 - ox1), ix2 - ix1)
            if layer_h <= 0 or layer_w <= 0:
                continue
            canvas[iy1:iy1 + layer_h, ix1:ix1 + layer_w] = (
                layer_img[iy1-oy1:iy1-oy1+layer_h, ix1-ox1:ix1-ox1+layer_w]
            )

            if canvas_w == square_size and canvas_h == square_size:
                resized = canvas
            else:
                resized = cv2.resize(
                    canvas,
                    (square_size, square_size),
                    interpolation=resize_interp,
                )
            crop_canvas = np.zeros((crop_h, crop_w, 4), dtype=np.uint8)
            padded_crop = resized[
                pad_y:pad_y + crop_h,
                pad_x:pad_x + crop_w,
            ]
            visible_h = min(crop_h, padded_crop.shape[0])
            visible_w = min(crop_w, padded_crop.shape[1])
            crop_canvas[:visible_h, :visible_w] = padded_crop[
                :visible_h, :visible_w
            ]

            points = cv2.findNonZero((crop_canvas[..., 3] > 0).astype(np.uint8))
            if points is None:
                continue
            bx, by, bw, bh = cv2.boundingRect(points)
            depth_roi = None
            depth_path = optimized / f"{tag}_depth.png"
            if depth_path.is_file():
                with Image.open(depth_path) as depth_file:
                    depth = np.asarray(depth_file.convert("L"))
                if depth.shape == layer_img.shape[:2]:
                    depth_canvas = np.full((canvas_h, canvas_w), 255, dtype=np.uint8)
                    depth_canvas[iy1:iy1+layer_h, ix1:ix1+layer_w] = depth[
                        iy1-oy1:iy1-oy1+layer_h, ix1-ox1:ix1-ox1+layer_w]
                    depth_roi = cv2.resize(depth_canvas, (square_size, square_size),
                                           interpolation=resize_interp)[
                        pad_y+by:pad_y+by+bh, pad_x+bx:pad_x+bx+bw].copy()
            entries.append({
                "tag": str(tag),
                "crop_canvas": crop_canvas,
                "bbox": [bx, by, bx + bw, by + bh],
                "depth_median": depth_median,
                "depth_roi": depth_roi,
            })

        if not entries:
            raise RuntimeError("See-through 图层文件缺失，无法导出")

        # Official PSD order is far-to-near (bottom to top).
        entries.sort(key=lambda item: item["depth_median"], reverse=True)
        def write_psd(path, parts):
            tiles = []
            for entry in parts:
                x, y, x2, y2 = entry["bbox"]
                tiles.append({"tag": entry["tag"], "xyxy": [crop_x+x, crop_y+y, crop_x+x2, crop_y+y2],
                              "img": entry["crop_canvas"][y:y2, x:x2]})
            iu.save_psd(str(path), tiles, source_w, source_h)

        model_psd = export_dir / f"{src_name}_generated.psd"
        try:
            write_psd(model_psd, entries)
        except Exception as exc:
            print(f"模型补全 PSD 导出失败: {exc}", flush=True)
            model_psd = None
        entries = split_visible(source_crop, entries)
        psd_path = export_dir / f"{src_name}_layers.psd"
        psd_error = None
        try:
            write_psd(psd_path, entries)
        except Exception as exc:  # noqa: BLE001 - PSD is optional, layers remain
            psd_error = str(exc)
            psd_path = None

        layer_dir = export_dir / "layers"
        layer_crop_dir = export_dir / "layers_crop"
        layer_dir.mkdir(parents=True, exist_ok=True)
        layer_crop_dir.mkdir(parents=True, exist_ok=True)

        layers: List[Dict[str, Any]] = []
        composite_crop = Image.new("RGBA", (crop_w, crop_h), (0, 0, 0, 0))
        composite_source = Image.new("RGBA", (source_w, source_h), (0, 0, 0, 0))

        for z_index, entry in enumerate(entries):
            tag = entry["tag"]
            crop_canvas = entry["crop_canvas"]
            bx, by, bx2, by2 = entry["bbox"]

            source_canvas = np.zeros((source_h, source_w, 4), dtype=np.uint8)
            fx1 = crop_x
            fy1 = crop_y
            fx2 = min(source_w, crop_x + crop_w)
            fy2 = min(source_h, crop_y + crop_h)
            if fx1 < source_w and fy1 < source_h and fx2 > fx1 and fy2 > fy1:
                source_canvas[fy1:fy2, fx1:fx2] = crop_canvas[
                    :fy2 - fy1, :fx2 - fx1
                ]

            safe_tag = self._safe_layer_name(tag)
            crop_filename = f"{z_index:02d}_{safe_tag}.png"
            source_filename = crop_filename
            Image.fromarray(crop_canvas).save(layer_crop_dir / crop_filename)
            Image.fromarray(source_canvas).save(layer_dir / source_filename)

            composite_crop.alpha_composite(
                Image.fromarray(crop_canvas), (0, 0)
            )
            if fx2 > fx1 and fy2 > fy1:
                composite_source.alpha_composite(
                    Image.fromarray(crop_canvas[:fy2 - fy1, :fx2 - fx1]),
                    (fx1, fy1),
                )

            layers.append({
                "name": tag,
                "z": z_index,
                "file": self._to_relpath(layer_dir / source_filename),
                "crop_file": self._to_relpath(layer_crop_dir / crop_filename),
                "bbox": [
                    crop_x + bx,
                    crop_y + by,
                    crop_x + bx2,
                    crop_y + by2,
                ],
                "crop_bbox": [bx, by, bx2, by2],
                "depth_median": entry["depth_median"],
            })

        merged = np.asarray(composite_crop)
        if not (np.array_equal(merged[..., 3], source_crop[..., 3]) and
                np.array_equal(merged[source_crop[..., 3] > 0], source_crop[source_crop[..., 3] > 0])):
            raise RuntimeError("原像素分层回合成校验失败。")
        composite_crop_path = export_dir / "layers_composite_crop.png"
        composite_source_path = export_dir / "layers_composite_source.png"
        composite_crop.save(composite_crop_path)
        composite_source.save(composite_source_path)

        layers_json_path = export_dir / "layers.json"
        layers_json = {
            "source_size": [source_w, source_h],
            "crop_bbox": list(crop_box),
            "layers": layers,
            "psd": self._to_relpath(psd_path) if psd_path else "",
            "psd_error": psd_error,
        }
        layers_json_path.write_text(
            json.dumps(layers_json, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )

        outputs: Dict[str, str] = {
            "original": self._to_relpath(snapshot),
            "layers_json": self._to_relpath(layers_json_path),
            "layers_dir": self._to_relpath(layer_dir),
            "layers_crop_dir": self._to_relpath(layer_crop_dir),
            "composite": self._to_relpath(composite_source_path),
            "composite_crop": self._to_relpath(composite_crop_path),
            "reconstruction": self._to_relpath(
                src_dir / "reconstruction.png"
            ) if (src_dir / "reconstruction.png").is_file() else "",
        }
        if psd_path is not None:
            outputs["psd"] = self._to_relpath(psd_path)
        if model_psd is not None:
            outputs["model_psd"] = self._to_relpath(model_psd)

        return {
            "layers": [item for item in layers],
            "outputs": outputs,
            "psd_error": psd_error,
        }

    # ------------------------------------------------------------------
    #  Lifecycle
    # ------------------------------------------------------------------
    def shutdown(self) -> None:
        acquired = self._run_lock.acquire(timeout=1.0)
        if not acquired:
            return
        try:
            module = sys.modules.get(_INFERENCE_UTILS_MODULE)
            if module is not None:
                try:
                    module.layerdiff_pipeline = None
                except Exception:
                    pass
                try:
                    module.marigold_pipeline = None
                except Exception:
                    pass
            self._layer_pipeline_loaded = False
            self._loaded_low_vram = None
            self._empty_cuda_cache()
        finally:
            self._run_lock.release()
