"""Install just the inference modules and the two Windows binary wheels locally."""

import hashlib
import os
import shutil
from pathlib import PurePosixPath
from zipfile import BadZipFile, ZipFile

from A_coreUtils.manga_studio.model_registry import verified

_MODULES = {"app", "comfy", "comfy_api", "comfy_config", "comfy_execution", "utils"}
_NODES = {
    "nodes_ming.py",
    "nodes_qwen.py",
    "nodes_model_patch.py",
    "nodes_model_advanced.py",
}


def members(archive, bundle, revision):
    for entry in bundle.infolist():
        if entry.is_dir():
            continue
        name = PurePosixPath(entry.filename)
        if (
            name.is_absolute()
            or ".." in name.parts
            or "\\" in entry.filename
            or ":" in entry.filename
        ):
            raise ValueError("ComfyUI 归档包含无效路径。")
        if archive.suffix == ".zip":
            name = name.relative_to("ComfyUI-" + revision)
            if name.parts[0] not in _MODULES and name.name != "LICENSE":
                if name.parts[0] == "comfy_extras":
                    if name.name not in _NODES:
                        continue
                elif (
                    len(name.parts) != 1
                    or name.suffix != ".py"
                    or name.name in {"main.py", "server.py"}
                ):
                    continue
        yield entry, name


def check_engine(folder, model, deep=False, repair=False, progress=None):
    """Compare the installed tree to the pinned archives, including extracted DLLs."""
    engine = (folder / "engine").resolve()
    if not engine.is_relative_to(folder.resolve()):
        raise ValueError("引擎目录不在 ComfyUI 组件目录内。")
    for spec in model["files"]:
        archive = folder / spec["remote"]
        if repair and not verified(archive, spec):
            raise ValueError(f"{archive.name} 校验失败，请重新下载。")
        try:
            with ZipFile(archive) as bundle:
                for entry, name in members(archive, bundle, model["revision"]):
                    target = engine / name
                    if not target.resolve().is_relative_to(engine):
                        raise ValueError("ComfyUI 文件路径超出引擎目录。")
                    if not deep and not repair:
                        if (
                            not target.is_file()
                            or target.stat().st_size != entry.file_size
                        ):
                            return str(name)
                        continue
                    with bundle.open(entry) as src:
                        digest = hashlib.file_digest(src, "sha256").hexdigest()
                    expected = {"size": entry.file_size, "sha256": digest}
                    if verified(target, expected):
                        continue
                    if not repair:
                        return str(name)
                    if progress:
                        progress(f"安装 {name.name}")
                    target.parent.mkdir(parents=True, exist_ok=True)
                    temp = target.with_name(target.name + ".unpack")
                    with bundle.open(entry) as src, temp.open("wb") as dst:
                        shutil.copyfileobj(src, dst)
                    if not verified(temp, expected):
                        raise ValueError(f"{name} 解压校验失败。")
                    os.replace(temp, target)
        except (BadZipFile, FileNotFoundError) as exc:
            if repair:
                raise ValueError(f"{archive.name} 解压失败。") from exc
            return archive.name
    return None
