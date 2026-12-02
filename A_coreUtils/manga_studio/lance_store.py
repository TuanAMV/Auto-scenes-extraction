"""流式 Lance 向量存储（Manga Studio）。"""

from __future__ import annotations

import os
import shutil
import uuid
from pathlib import Path

import numpy as np
import pyarrow as pa


def lance_path(base: Path) -> Path:
    return base / "vectors.lance"


def _table(rows: list[dict]) -> pa.Table:
    return pa.table(
        {
            "image_id": pa.array([row["image_id"] for row in rows], type=pa.utf8()),
            "rel_path": pa.array([row["rel_path"] for row in rows], type=pa.utf8()),
            "model": pa.array([row["model"] for row in rows], type=pa.utf8()),
            "dim": pa.array([row["dim"] for row in rows], type=pa.int32()),
            "feature_count": pa.array([row["feature_count"] for row in rows], type=pa.int32()),
            "features_blob": pa.array([row["features_blob"] for row in rows], type=pa.large_binary()),
        }
    )


class VectorLanceWriter:
    """Batch append to a temporary Lance dataset, then atomically publish it.

    Only the current batch of rows is held in Python memory. The previous
    published index stays readable until the new one is complete.
    """

    def __init__(self, base: Path):
        import lance  # noqa: F401

        self.base = base
        self.base.mkdir(parents=True, exist_ok=True)
        self.final = lance_path(base)
        self.temp = base / f".vectors_tmp_{os.getpid()}_{uuid.uuid4().hex}"
        self._started = False
        self.count = 0

    def append(self, rows: list[dict]) -> None:
        if not rows:
            return
        import lance

        table = _table(rows)
        lance.write_dataset(table, str(self.temp), mode="append" if self._started else "overwrite")
        self._started = True
        self.count += len(rows)

    def close(self) -> None:
        if not self._started:
            shutil.rmtree(self.temp, ignore_errors=True)
            if self.final.exists():
                shutil.rmtree(self.final, ignore_errors=True)
            return
        if self.final.exists():
            shutil.rmtree(self.final, ignore_errors=True)
        os.replace(self.temp, self.final)

    def abort(self) -> None:
        shutil.rmtree(self.temp, ignore_errors=True)

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc, tb):
        if exc_type is None:
            self.close()
        else:
            self.abort()
        return False


def write_vectors(base: Path, rows: list[dict]) -> Path:
    with VectorLanceWriter(base) as writer:
        writer.append(rows)
    return lance_path(base)


def iter_vector_batches(base: Path, batch_size: int = 512):
    import lance

    path = lance_path(base)
    if not path.exists():
        return
    dataset = lance.dataset(str(path))
    scanner = dataset.scanner(
        columns=["image_id", "rel_path", "model", "dim", "feature_count", "features_blob"],
        batch_size=batch_size,
        batch_readahead=1,
        fragment_readahead=1,
        io_buffer_size=8 << 20,
        scan_in_order=True,
    )
    for batch in scanner.to_batches():
        rows = []
        for row in batch.to_pylist():
            features = np.frombuffer(row["features_blob"], dtype=np.float16).reshape(
                int(row["feature_count"]), int(row["dim"])
            )
            rows.append(
                {
                    "image_id": row["image_id"],
                    "rel_path": row["rel_path"],
                    "model": row["model"],
                    "dim": int(row["dim"]),
                    "features": features,
                }
            )
        if rows:
            yield rows


def read_vectors(base: Path) -> list[dict]:
    result = []
    for rows in iter_vector_batches(base, batch_size=2048):
        result.extend(rows)
    return result


def exists(base: Path) -> bool:
    return lance_path(base).exists()
