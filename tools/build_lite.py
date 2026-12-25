"""Build ASE Lite from the reviewed Windows x64 interpreter and distribution files."""

import json
import os
import subprocess
import sys
from importlib import metadata
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile

from packaging.utils import canonicalize_name

ROOT = Path(__file__).resolve().parents[1]
PYTHON = ROOT / "python"
SITE = PYTHON / "Lib/site-packages"
BASE = [
    "flask",
    "werkzeug",
    "click",
    "markupsafe",
    "jinja2",
    "blinker",
    "itsdangerous",
    "colorama",
    "requests",
    "charset-normalizer",
    "urllib3",
    "idna",
    "certifi",
    "filelock",
    "packaging",
    "setuptools",
    "pywin32",
    "winshell",
    "tk",
    "tensorrt-cu12",
    "coloredlogs",
]
APP = {
    "A_coreUtils",
    "templates",
    "licenses",
    "logic_explanation",
    "preset",
    "models.txt",
    "config.json",
    "logic_keywords.json",
    "README.md",
    "__init__.py",
    "manga_studio_app.py",
    "pipeline_app.py",
    "path_resolver.py",
    "text_search.py",
    "requirements-embedded.txt",
    "requirements-manga-studio.txt",
    "dependencies.txt",
    "启动模型检查.bat",
    "启动漫画工作台.bat",
    "启动自动提纯.bat",
    "启动语义搜视频.bat",
}


def embedded():
    for item in PYTHON.iterdir():
        if item.suffix.lower() in {".pyd", ".dll"} or item.name in {
            "python.exe",
            "pythonw.exe",
            "python311.zip",
            "python.cat",
            "LICENSE.txt",
        }:
            yield item
    for folder in ("Lib/tkinter", "Lib/lib-dynload", "DLLs", "tcl"):
        for path in (PYTHON / folder).rglob("*"):
            if path.is_file() and "__pycache__" not in path.parts:
                yield path
    for name in BASE:
        dist = metadata.distribution(name)
        for record in dist.files or []:
            path = record.locate().resolve()
            if not path.is_relative_to(SITE) or not path.is_file():
                continue
            if path.suffix == ".pyc" or path.name in {"direct_url.json", "RECORD"}:
                continue
            yield path


def program():
    names = (
        subprocess.check_output(
            ["git", "ls-files", "-z"],
            cwd=ROOT,
            env={**os.environ, "GIT_CONFIG_COUNT": "0"},
        )
        .decode("utf8")
        .split("\0")
    )
    # Also support building from the working tree before its first commit.
    names += [
        "A_coreUtils/" + name
        for name in (
            "runtime.py",
            "runtime_manifest.json",
            "runtime_wheels.py",
            "layers/parts.py",
        )
    ]
    for rel in sorted(set(names)):
        if rel and (rel.split("/")[0] in APP or rel == "tests/test_layer_export.py"):
            yield ROOT / rel


def main():
    if Path(sys.executable).resolve() != PYTHON / "python.exe" or sys.version_info[
        :2
    ] != (3, 11):
        raise RuntimeError("使用完整版 python\\python.exe 构建。")
    manifest = json.loads((ROOT / "A_coreUtils/runtime_manifest.json").read_bytes())
    packages = {
        canonicalize_name(f["filename"].split("-")[0])
        for group in manifest.values()
        for f in group["files"]
    }
    if packages.intersection(BASE):
        raise ValueError("基础包与在线清单有重复依赖")
    dest = ROOT / "deliverables/ase-lite/ASE-Lite-Windows-x64.zip"
    dest.parent.mkdir(parents=True, exist_ok=True)
    draft = dest.with_suffix(".partial")
    with ZipFile(draft, "w", ZIP_DEFLATED, compresslevel=6) as bundle:
        for src in sorted(set(program()) | set(embedded())):
            bundle.write(src, src.relative_to(ROOT).as_posix())
        pth = (PYTHON / "python311._pth").read_text("utf8")
        if "Lib\\site-packages" not in pth or "Lib\\ase" in pth:
            raise ValueError("需要未经修改的发布环境路径配置")
        bundle.writestr(
            "python/python311._pth",
            pth.replace("Lib\\site-packages", "Lib\\site-packages\nLib\\ase"),
        )
        bundle.writestr(
            "python/ase-lite.txt", "ASE Lite / CPython 3.11 / Windows x64\n"
        )
    with ZipFile(draft) as bundle:
        if bad := bundle.testzip():
            raise ValueError(bad)
        print(len(bundle.namelist()), "files,", len(packages), "optional wheels")
    draft.replace(dest)
    print(dest, dest.stat().st_size)


if __name__ == "__main__":
    main()
