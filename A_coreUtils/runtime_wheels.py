"""Read only importable wheel contents, with per-file receipts pinned by the release."""

import hashlib
import json
from pathlib import PurePosixPath


def members(bundle):
    seen = set()
    for item in bundle.infolist():
        if item.is_dir():
            continue
        name = item.filename
        path = PurePosixPath(name)
        if (
            path.is_absolute()
            or ".." in path.parts
            or ":" in name
            or "\\" in name
            or name != path.as_posix()
            or name.casefold() in seen
            or any(p.endswith((" ", ".")) for p in path.parts)
        ):
            raise ValueError(f"无效或重复的安装路径：{name}")
        seen.add(name.casefold())
        if path.parts[0].endswith(".data"):
            # The reviewed SymPy and fonttools wheels include manual pages.
            if path.parts[1:3] == ("data", "share"):
                continue
            raise ValueError(f"此安装包需要额外的路径映射：{name}")
        yield item


def encode_receipt(files):
    return json.dumps(files, sort_keys=True, separators=(",", ":")).encode("ascii")


def receipt_hash(archive):
    result = {}
    for item in members(archive):
        with archive.open(item) as source:
            result[item.filename] = [
                item.file_size,
                hashlib.file_digest(source, "sha256").hexdigest(),
            ]
    return hashlib.sha256(encode_receipt(result)).hexdigest()
