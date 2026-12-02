"""标签/文/图/图文与多源融合搜索。"""

from __future__ import annotations

import threading
import time
from contextlib import suppress
from pathlib import Path

import numpy as np

from . import lance_store, storage
from .config import (
    CLIP_HF_DIR,
    EVIE_SNAPSHOT,
    MANGA_TAG_CATEGORIES,
    MODEL_LABELS,
    OMNIEVIE_SNAPSHOT,
    SEARCH_CAPABILITIES,
)

SOURCE_KEYS = ("haruka", "clip", "evie", "omnievie")


class SearchError(Exception):
    pass


class SearchEngine:
    def __init__(self):
        self._lock = threading.Lock()
        self._clip = None
        self._clip_processor = None
        self._clip_tokenizer = None

    def unload(self) -> None:
        self._clip = None
        self._clip_processor = None
        self._clip_tokenizer = None
        with suppress(Exception):
            import torch

            if torch.cuda.is_available():
                torch.cuda.empty_cache()

    # ------------------------------------------------------------------
    # Loaders
    # ------------------------------------------------------------------
    def _load_clip(self):
        if self._clip is not None:
            return self._clip, self._clip_processor
        from transformers import AutoTokenizer, CLIPImageProcessor, CLIPModel

        self._clip = (
            CLIPModel.from_pretrained(str(CLIP_HF_DIR), local_files_only=True)
            .to("cuda")
            .eval()
        )
        self._clip_processor = CLIPImageProcessor.from_pretrained(str(CLIP_HF_DIR), local_files_only=True)
        self._clip_tokenizer = AutoTokenizer.from_pretrained(str(CLIP_HF_DIR), local_files_only=True)
        return self._clip, self._clip_processor

    def _load_st(self, key: str):
        import torch
        from sentence_transformers import MultiVectorEncoder

        path = EVIE_SNAPSHOT if key == "evie" else OMNIEVIE_SNAPSHOT
        if path is None or not Path(path).exists():
            raise SearchError(f"{MODEL_LABELS[key]} 模型缺失")
        model = MultiVectorEncoder(
            str(path),
            device="cuda",
            model_kwargs={"torch_dtype": torch.bfloat16, "attn_implementation": "sdpa"},
        )
        model.eval()
        return model

    # ------------------------------------------------------------------
    # Indexes
    # ------------------------------------------------------------------
    def _require_index(self, workspace_id: str, dataset_id: str, key: str) -> dict:
        if not storage.is_index_current(workspace_id, dataset_id, key):
            raise SearchError(f"{MODEL_LABELS.get(key, key)} 索引不存在或已过期，请先向量化")
        return storage.read_json(storage.index_meta_path(workspace_id, dataset_id, key), {})

    def _load_tags(self, workspace_id: str, dataset_id: str) -> dict:
        path = storage.index_dir(workspace_id, dataset_id, "haruka") / "tags.json"
        if not path.exists():
            return {}
        return storage.read_json(path, {})

    def _load_clip_index(self, workspace_id: str, dataset_id: str):
        base = storage.index_dir(workspace_id, dataset_id, "clip")
        if lance_store.exists(base):
            rows = lance_store.read_vectors(base)
            ids = [row["image_id"] for row in rows]
            vectors = np.stack([row["features"][0] for row in rows]).astype(np.float16)
            return ids, vectors
        vectors = np.load(base / "image_embeddings.npy")
        ids = storage.read_json(base / "ids.json", [])
        return ids, vectors

    def _load_multivec(self, workspace_id: str, dataset_id: str, key: str):
        base = storage.index_dir(workspace_id, dataset_id, key)
        if lance_store.exists(base):
            rows = lance_store.read_vectors(base)
            return [row["image_id"] for row in rows], [row["features"] for row in rows]
        data = np.load(base / "embeddings.npz")
        ids = storage.read_json(base / "ids.json", [])
        flat = data["flat"]
        lengths = data["lengths"].astype(np.int64)
        offsets = np.concatenate(([0], np.cumsum(lengths))).astype(np.int64)
        embeddings = [flat[offsets[i]:offsets[i + 1]] for i in range(len(lengths))]
        return ids, embeddings

    # ------------------------------------------------------------------
    # Streaming index scoring
    # ------------------------------------------------------------------
    def _score_clip_index(self, workspace_id: str, dataset_id: str, ids: list[str], query: np.ndarray) -> np.ndarray:
        started = time.perf_counter()
        base = storage.index_dir(workspace_id, dataset_id, "clip")
        scores = np.full(len(ids), -np.inf, dtype=np.float32)
        positions = {image_id: index for index, image_id in enumerate(ids)}
        if lance_store.exists(base):
            for rows in lance_store.iter_vector_batches(base, batch_size=1024):
                batch_ids = []
                batch_vectors = []
                for row in rows:
                    position = positions.get(row["image_id"])
                    if position is None or row["features"].shape[0] == 0:
                        continue
                    batch_ids.append(position)
                    batch_vectors.append(row["features"][0].astype(np.float32))
                if batch_vectors:
                    values = np.stack(batch_vectors) @ query.astype(np.float32)
                    scores[batch_ids] = values
            print(f"[time] CLIP index scoring {len(ids)} images: {time.perf_counter() - started:.2f}s", flush=True)
            return scores
        vectors = np.load(base / "image_embeddings.npy", mmap_mode="r")
        for start in range(0, min(len(vectors), len(ids)), 2048):
            end = min(start + 2048, len(vectors), len(ids))
            scores[start:end] = vectors[start:end].astype(np.float32) @ query
        print(f"[time] CLIP index scoring {len(ids)} images: {time.perf_counter() - started:.2f}s", flush=True)
        return scores

    def _score_multivec_index(self, workspace_id: str, dataset_id: str, key: str, ids: list[str], query: np.ndarray) -> np.ndarray:
        started = time.perf_counter()
        base = storage.index_dir(workspace_id, dataset_id, key)
        positions = {image_id: index for index, image_id in enumerate(ids)}
        scores = np.full(len(ids), -np.inf, dtype=np.float32)
        if lance_store.exists(base):
            for rows in lance_store.iter_vector_batches(base, batch_size=256):
                docs = []
                batch_positions = []
                for row in rows:
                    position = positions.get(row["image_id"])
                    if position is None or row["features"].shape[0] == 0:
                        continue
                    batch_positions.append(position)
                    docs.append(row["features"])
                if docs:
                    values = self._maxsim(query, docs)
                    scores[batch_positions] = values
            print(f"[time] {key} index scoring {len(ids)} images: {time.perf_counter() - started:.2f}s", flush=True)
            return scores
        model_ids, docs = self._load_multivec(workspace_id, dataset_id, key)
        if docs:
            scores = np.full(len(ids), -np.inf, dtype=np.float32)
            values = self._maxsim(query, docs)
            for image_id, value in zip(model_ids, values):
                position = positions.get(image_id)
                if position is not None:
                    scores[position] = value
        print(f"[time] {key} index scoring {len(ids)} images: {time.perf_counter() - started:.2f}s", flush=True)
        return scores

    # ------------------------------------------------------------------
    # Query encoders
    # ------------------------------------------------------------------
    def _clip_query(self, text: str | None, image_path: str | None) -> np.ndarray:
        import torch
        import torch.nn.functional as F

        started = time.perf_counter()
        print("[time] CLIP query: loading model…", flush=True)
        model, processor = self._load_clip()
        with torch.inference_mode():
            if text:
                tokens = self._clip_tokenizer(
                    [text],
                    return_tensors="pt",
                    padding=True,
                    truncation=True,
                    max_length=77,
                ).to("cuda")
                output = model.get_text_features(**tokens)
                features = output.pooler_output if hasattr(output, "pooler_output") else output
            elif image_path:
                from PIL import Image

                with Image.open(image_path) as image:
                    image = image.convert("RGB")
                pixels = processor(images=image, return_tensors="pt").to("cuda")
                output = model.get_image_features(**pixels)
                features = output.pooler_output if hasattr(output, "pooler_output") else output
            else:
                raise SearchError("CLIP 缺少文本或图片查询")
        vector = F.normalize(features.float(), dim=-1)[0].cpu().numpy()
        print(f"[time] CLIP query: {time.perf_counter() - started:.2f}s", flush=True)
        return vector.astype(np.float32)

    def _st_query(self, key: str, text: str | None, image_path: str | None, dim: int = 512, max_side: int = 1024):
        import torch

        started = time.perf_counter()
        print(f"[time] {key} query: loading model…", flush=True)
        model = self._load_st(key)
        try:
            with torch.inference_mode():
                if image_path:
                    from PIL import Image

                    with Image.open(image_path) as image:
                        image = image.convert("RGB")
                    image.thumbnail((max_side, max_side), Image.Resampling.LANCZOS)
                    if text:
                        try:
                            result = model.encode_query(
                                {"image": image, "text": text}, show_progress_bar=False
                            )
                            tensor = result[0] if isinstance(result, (list, tuple)) else result
                        except Exception as exc:
                            raise SearchError(f"图文组合编码失败：{exc}") from exc
                    else:
                        tensor = model.encode_query([image], show_progress_bar=False)[0]
                else:
                    if not text:
                        raise SearchError("EVIE/OmniEVIE 缺少文本查询")
                    tensor = model.encode_query([text], show_progress_bar=False)[0]
                tensor = tensor[..., :dim].float()
                tensor = torch.nn.functional.normalize(tensor, dim=-1).cpu()
            print(f"[time] {key} query: {time.perf_counter() - started:.2f}s", flush=True)
            return tensor
        finally:
            del model
            if torch.cuda.is_available():
                torch.cuda.empty_cache()

    # ------------------------------------------------------------------
    # Scoring helpers
    # ------------------------------------------------------------------
    @staticmethod
    def _rank_from_scores(ids: list[str], scores: np.ndarray):
        order = np.argsort(-scores)
        return [(ids[int(idx)], float(scores[int(idx)])) for idx in order if np.isfinite(scores[int(idx)])]

    @staticmethod
    def _maxsim(query, docs) -> np.ndarray:
        import torch

        query = np.asarray(query, dtype=np.float32)
        if query.ndim == 1:
            query = query[None, :]
        elif query.ndim == 3:
            query = query[0]
        q = torch.from_numpy(query.astype(np.float32)).to("cuda")
        scores = np.zeros(len(docs), dtype=np.float32)
        chunk = 24
        for start in range(0, len(docs), chunk):
            part = docs[start:start + chunk]
            max_len = max(doc.shape[0] for doc in part)
            padded = torch.zeros((len(part), max_len, q.shape[1]), dtype=torch.float32, device="cuda")
            mask = torch.zeros((len(part), max_len), dtype=torch.bool, device="cuda")
            for offset, doc in enumerate(part):
                length = doc.shape[0]
                padded[offset, :length] = torch.from_numpy(doc.astype(np.float32)).to("cuda")
                mask[offset, :length] = True
            sim = torch.einsum("id,njd->nij", q, padded)
            sim = sim.masked_fill(~mask.unsqueeze(1), float("-inf"))
            values = sim.max(dim=2).values.sum(dim=1)
            scores[start:start + len(part)] = values.detach().cpu().numpy()
            del padded, mask
        return scores

    @staticmethod
    def _tag_match(tags: list[dict], tags_all: list[str], tags_any: list[str], categories: set[str], min_score: float) -> float | None:
        entries = {
            entry["tag"].lower(): entry
            for entry in tags
            if entry.get("category", "").lower() in categories and float(entry.get("score", 0)) >= min_score
        }
        if tags_all:
            for tag in tags_all:
                if tag.lower() not in entries:
                    return None
        if tags_any and not any(tag.lower() in entries for tag in tags_any):
            return None
        if not tags_all and not tags_any:
            return 0.0
        selected = {tag.lower() for tag in [*tags_all, *tags_any]}
        return float(sum(entries[tag]["score"] for tag in selected if tag in entries))

    # ------------------------------------------------------------------
    # Search
    # ------------------------------------------------------------------
    def search(self, workspace_id: str, dataset_id: str, params: dict, *, merge_limit=None) -> dict:
        with self._lock:
            import torch

            if not torch.cuda.is_available():
                raise SearchError("搜索模型仅允许 GPU 推理，当前 CUDA 不可用")
            dataset = storage.get_dataset(workspace_id, dataset_id)
            if dataset is None:
                raise SearchError(f"数据集不存在: {dataset_id}")
            all_ids = [record["id"] for record in dataset.get("images", [])]
            records = {record["id"]: record for record in dataset.get("images", [])}
            if not all_ids:
                raise SearchError("数据集为空")

            text = (params.get("text") or "").strip()
            image_path = (params.get("image_path") or "").strip() or None
            tags_all = [str(item).strip() for item in (params.get("tags_all") or []) if str(item).strip()]
            tags_any = [str(item).strip() for item in (params.get("tags_any") or []) if str(item).strip()]
            categories = set(params.get("tag_categories") or MANGA_TAG_CATEGORIES)
            min_tag_score = float(params.get("tag_min_score", 0.0))
            sources = params.get("sources") or {}
            fusion = params.get("fusion", "rrf")
            page = max(1, int(params.get("page", 1)))
            page_size = merge_limit or max(1, min(200, int(params.get("page_size", 50))))

            enabled = {}
            for key in SOURCE_KEYS:
                item = sources.get(key) or {}
                enabled[key] = {
                    "enabled": bool(item.get("enabled", key in ("haruka", "clip"))),
                    "weight": float(item.get("weight", 1.0)),
                }

            if image_path and not Path(image_path).exists():
                raise SearchError(f"查询图片不存在: {image_path}")
            if not any(item["enabled"] for item in enabled.values()):
                raise SearchError("至少启用一个数据源")
            if not text and not image_path and not tags_all and not tags_any:
                raise SearchError("请提供文本、图片或标签查询")
            if enabled["clip"]["enabled"] and text and image_path:
                raise SearchError("CLIP 不支持图片+文本组合；请只保留文本或图片，或关闭 CLIP")

            tags = self._load_tags(workspace_id, dataset_id)
            allowed_ids = set(all_ids)
            tag_scores = {}
            if tags_all or tags_any:
                matched = set()
                for image_id in all_ids:
                    value = self._tag_match(
                        tags.get(image_id, []),
                        tags_all,
                        tags_any,
                        {str(cat).lower() for cat in categories},
                        min_tag_score,
                    )
                    if value is not None:
                        matched.add(image_id)
                        tag_scores[image_id] = value
                allowed_ids = matched

            rankings: dict[str, list[tuple[str, float]]] = {}

            if enabled["haruka"]["enabled"] and "tags" in SEARCH_CAPABILITIES["haruka"] and (tags_all or tags_any):
                ranked = sorted(
                    ((image_id, tag_scores.get(image_id, 0.0)) for image_id in allowed_ids),
                    key=lambda item: (-item[1], item[0]),
                )
                rankings["haruka"] = ranked

            if enabled["clip"]["enabled"] and (text or image_path):
                self._require_index(workspace_id, dataset_id, "clip")
                vector = self._clip_query(text, image_path)
                scores = self._score_clip_index(workspace_id, dataset_id, all_ids, vector)
                rankings["clip"] = self._rank_from_scores(all_ids, scores)

            for key in ("evie", "omnievie"):
                caps = SEARCH_CAPABILITIES.get(key, set())
                if not enabled[key]["enabled"]:
                    continue
                use_text = bool(text) and "text" in caps
                use_image = bool(image_path) and "image" in caps
                if not use_text and not use_image:
                    continue
                meta = self._require_index(workspace_id, dataset_id, key)
                vector = self._st_query(
                    key,
                    text if use_text else None,
                    image_path if use_image else None,
                    int(meta.get("dim", 512)),
                    int(meta.get("max_image_side", 1024)),
                )
                scores = self._score_multivec_index(workspace_id, dataset_id, key, all_ids, vector.numpy())
                rankings[key] = self._rank_from_scores(all_ids, scores)

            if not rankings:
                if tag_scores and enabled["haruka"]["enabled"]:
                    rankings["haruka"] = sorted(tag_scores.items(), key=lambda item: item[1], reverse=True)
                elif image_path and not text and enabled["evie"]["enabled"]:
                    raise SearchError("EVIE 仅支持文本查询，不支持图片搜索")
                else:
                    raise SearchError("当前勾选的数据源不支持所提供的查询类型")

            allowed = allowed_ids
            fused: dict[str, float] = {}
            per_source: dict[str, dict[str, float]] = {key: {} for key in SOURCE_KEYS}
            ranks_by_source = {key: {} for key in rankings}
            for key, ranked in rankings.items():
                weight = enabled[key]["weight"]
                for rank, (image_id, score) in enumerate(ranked, start=1):
                    if image_id not in allowed:
                        continue
                    if fusion == "weighted":
                        value = max(0.0, min(1.0, score))
                    else:
                        value = 1.0 / (60.0 + rank)
                    fused[image_id] = fused.get(image_id, 0.0) + value * weight
                    per_source[key][image_id] = score
                    ranks_by_source[key][image_id] = rank

            ordered_ids = sorted(fused, key=lambda item: fused[item], reverse=True)
            total = len(ordered_ids)
            start = (page - 1) * page_size
            page_ids = ordered_ids[start:start + page_size]

            items = []
            for image_id in page_ids:
                record = records[image_id]
                if not storage.image_abs(dataset, record).is_file():
                    raise SearchError(f"原图不存在: {record['rel_path']}")
                item_tags = [
                    entry for entry in tags.get(image_id, [])
                    if entry.get("category", "").lower() in MANGA_TAG_CATEGORIES
                ][:12]
                items.append(
                    {
                        "image_id": image_id,
                        "rel_path": record["rel_path"],
                        "preview_url": f"/media/{workspace_id}/{dataset_id}/{image_id}/preview",
                        "tags": item_tags,
                        "sources": {
                            key: {
                                "score": per_source[key][image_id],
                                "rank": ranks_by_source[key][image_id],
                            }
                            for key in rankings
                            if image_id in per_source[key]
                        },
                        "fused_score": fused[image_id],
                    }
                )
            return {
                "total": total,
                "page": page,
                "page_size": page_size,
                "pages": max(1, (total + page_size - 1) // page_size),
                "items": items,
                "sources": {
                    key: {"label": MODEL_LABELS[key], "count": len(rankings.get(key, []))}
                    for key in SOURCE_KEYS
                },
            }


_engine = SearchEngine()


def get_search_engine() -> SearchEngine:
    return _engine
