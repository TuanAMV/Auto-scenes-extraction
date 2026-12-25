"""ASE Lite: fixed Windows wheels installed only in the bundled interpreter."""

import hashlib
import json
import os
import sys
from pathlib import Path
from tempfile import NamedTemporaryFile
from zipfile import ZipFile

from filelock import FileLock, Timeout

from .manga_studio.model_download import fetch
from .manga_studio.model_registry import MODELS, verified
from .manga_studio.model_registry import inventory as model_inventory
from .runtime_wheels import encode_receipt, members

GROUPS = json.loads(Path(__file__).with_name("runtime_manifest.json").read_bytes())
LINKS = {
    "haruka": ["py_detect", "py_search"],
    "clip": ["py_detect", "clip_query"],
    "clip_query": ["py_search"],
    "evie": ["py_search"],
    "omnievie": ["py_search"],
    "rtdetr": ["py_detect"],
    "balloon": ["py_detect"],
    "ocr": ["py_detect"],
    "comfy_runtime": ["py_image"],
    "sr": ["py_core"],
    "py_video": ["ffmpeg"],
    "fgclip2": ["py_video"],
    "videojev": ["py_video"],
    "shot_scale": ["py_video"],
    **{
        key: ["comfy_runtime"]
        for key in (
            "qwen",
            "control",
            "turbo8",
            "pruna6",
            "outpaint",
            "restore",
            "ming_layer",
        )
    },
}


def enabled(root):
    return (root.parent / "python/ase-lite.txt").is_file()


def needs(key):
    return GROUPS.get(key, {}).get("requires", []) + LINKS.get(key, [])


def expand(keys):
    ordered = []

    def visit(key):
        if key not in ordered:
            for dep in needs(key):
                visit(dep)
            ordered.append(key)

    for key in keys:
        visit(key)
    return ordered


def _receipt(base, spec):
    return base / ".ase" / (spec["filename"] + ".json")


def _check(base, spec, deep, progress):
    try:
        raw = _receipt(base, spec).read_bytes()
        if hashlib.sha256(raw).hexdigest() != spec["receipt"]:
            return "安装记录不完整"
        for i, (name, (size, digest)) in enumerate(json.loads(raw).items()):
            if not i % 200:
                progress()
            target = base / name
            if not target.is_file() or target.stat().st_size != size:
                return name
            if deep and not verified(target, {"size": size, "sha256": digest}):
                return name
    except OSError:
        return "未安装或无法读取"
    return None


def _install(base, archive, spec, progress, done):
    name = spec["filename"]
    end = done + spec["size"]
    fetch(
        archive,
        spec,
        spec["urls"],
        lambda n, host: progress(done + n, f"{host} · {name}"),
    )
    _unpack(archive, spec, base, lambda: progress(end, "安装 " + name))
    error = _check(base, spec, True, lambda: progress(end, "复核 " + name))
    if error:
        raise RuntimeError(f"{name} 安装后校验失败：{error}")


def inventory(key, root, deep=False, progress=lambda *_: None, *, repair=False):
    if repair and not enabled(root):
        raise RuntimeError("只允许在 ASE 精简包内安装依赖")
    group = GROUPS[key]
    base = root.parent / "python/Lib/ase"
    cache = root / ".downloads/python"
    missing, remaining, done = [], 0, 0
    for spec in group["files"]:
        name = spec["filename"]

        def report(done=done, name=name):
            progress(done, "校验 " + name)

        report()
        error = _check(base, spec, deep or repair, report)
        if error and repair:
            _install(base, cache / name, spec, progress, done)
        elif error:
            missing.append(f"{name}：{error}")
            remaining += spec["size"]
        done += spec["size"]
    return {
        "key": key,
        "label": group["label"],
        "component": "python",
        "repo": " · ".join(item["filename"].split("-")[0] for item in group["files"][:5])
        + f"（共 {len(group['files'])} 个包）",
        "cache": str(cache),
        "wheels": [
            {k: spec[k] for k in ("filename", "urls", "sha256", "size")}
            for spec in group["files"]
        ],
        "directory": str(base),
        "files": len(group["files"]),
        "size": done,
        "download_size": done,
        "remaining": remaining,
        "missing": missing,
        "ready": not missing,
        "verified": deep and not missing,
    }


def _unpack(archive, spec, base, report):
    # fetch() verified the whole wheel against the release digest. Do not
    # execute installers, resolve transitive dependencies or modify system Python.
    base.mkdir(parents=True, exist_ok=True)
    if base.resolve() != base.parent.resolve() / "ase":
        raise ValueError("依赖目录不能是外部链接")
    receipt = _receipt(base, spec)
    receipt.parent.mkdir(exist_ok=True)
    if receipt.parent.resolve() != base.resolve() / ".ase":
        raise ValueError("安装记录目录不正确")
    receipt.unlink(missing_ok=True)
    files = {}
    with ZipFile(archive) as bundle:
        for i, item in enumerate(members(bundle)):
            if not i % 100:
                report()
            target = base / item.filename
            if not target.resolve().is_relative_to(base.resolve()):
                raise ValueError("安装路径超出嵌入式 Python 目录")
            target.parent.mkdir(parents=True, exist_ok=True)
            digest = hashlib.sha256()
            tmp = None
            try:
                with NamedTemporaryFile(dir=target.parent, delete=False) as out:
                    tmp = Path(out.name)
                    with bundle.open(item) as source:
                        while data := source.read(1024 * 1024):
                            if item.file_size > 1024 * 1024:
                                report()
                            digest.update(data)
                            out.write(data)
                os.replace(tmp, target)
            finally:
                if tmp is not None:
                    tmp.unlink(missing_ok=True)
            files[item.filename] = [item.file_size, digest.hexdigest()]
    raw = encode_receipt(files)
    if hashlib.sha256(raw).hexdigest() != spec["receipt"]:
        raise ValueError("解包文件与发布清单不一致")
    receipt.write_bytes(raw)


def repair(key, root, progress):
    if not enabled(root):
        raise RuntimeError("只允许在 ASE 精简包内安装依赖")
    try:
        with FileLock(str(root.parent / "python/ase-install.lock"), timeout=0):
            return inventory(key, root, True, progress, repair=True)
    except Timeout as exc:
        raise RuntimeError("另一个窗口正在安装运行组件。") from exc
    except PermissionError as exc:
        raise RuntimeError(
            "无法替换文件，请关闭正在运行的 ASE 工作台并检查写入权限。"
        ) from exc


def missing_for(*keys):
    if not enabled(MODELS):
        return []
    missing = []
    for key in expand(keys):
        if key in GROUPS:
            item = inventory(key, MODELS)
        elif key == "ffmpeg":
            item = model_inventory(key, MODELS)
        else:
            continue
        if not item["ready"]:
            missing.append(item["label"])
    return missing


if __name__ == "__main__":
    key = sys.argv[1]
    if missing := missing_for(key):
        print("缺少运行组件：" + "、".join(missing))
        print("请在模型检查页点「下载或修复」，完成后重新启动。")
        raise SystemExit(1)
