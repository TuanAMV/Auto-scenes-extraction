"""Maintainer command: resolve the reviewed Windows reference environment to a static wheel index."""

import hashlib
import json
import os
import sys
from concurrent.futures import ThreadPoolExecutor
from importlib import metadata
from pathlib import Path
from urllib.parse import unquote, urlsplit
from zipfile import ZipFile

import requests
from A_coreUtils.runtime_wheels import receipt_hash
from packaging.tags import sys_tags
from packaging.utils import parse_wheel_filename

from A_coreUtils.manga_studio.model_download import fetch
from A_coreUtils.manga_studio.model_registry import verified

ROOT = Path(__file__).resolve().parents[1]
DEST = ROOT / "A_coreUtils/runtime_manifest.json"
TAGS = {tag: pos for pos, tag in enumerate(sys_tags())}
# Disjoint groups; shared components are installed once. Small or source-only
# libraries needed for bootstrap (including winshell) are bundled instead.
GROUPS = {
    "py_core": (
        "基础图像与索引 · 漫画工作台启动",
        [],
        "numpy pillow opencv-python pyarrow psd-tools attrs",
    ),
    "py_gpu": (
        "GPU 推理 · PyTorch CUDA 12.8",
        ["py_core"],
        (
            "torch torchvision sympy mpmath networkx scipy safetensors hf-xet huggingface-hub "
            "tokenizers transformers sentencepiece regex pygments rich av pydantic-core pydantic "
            "annotated-doc annotated-types anyio einops fsspec ftfy h11 httpcore httpx markdown-it-py "
            "mdurl nvidia-ml-py protobuf psutil pyyaml shellingham tqdm typer typer-slim "
            "typing-extensions typing-inspection wcwidth six python-dateutil"
        ),
    ),
    "py_search": (
        "向量检索 · 视频与漫画共用",
        ["py_gpu"],
        (
            "pylance lance-namespace-urllib3-client scikit-learn sentence-transformers "
            "narwhals open-clip-torch timm accelerate lance-namespace cloudpickle joblib "
            "threadpoolctl qwen-vl-utils"
        ),
    ),
    "py_video": (
        "视频提纯与语义搜索",
        ["py_search"],
        "decord torchcodec guessit rebulk babelfish lmdb",
    ),
    "py_detect": (
        "漫画拆格、气泡与 OCR",
        ["py_gpu"],
        (
            "onnxruntime-gpu ultralytics polars polars-runtime-32 matplotlib fonttools contourpy "
            "cycler flatbuffers humanfriendly kiwisolver pyclipper pycocotools pyparsing "
            "pyreadline3 ultralytics-platform ultralytics-thop"
        ),
    ),
    "py_image": (
        "Qwen 修图与 Ming 分层",
        ["py_gpu"],
        (
            "diffusers kornia kornia-rs scikit-image imageio tifffile gguf blake3 importlib-metadata "
            "lazy-importer lazy-loader pydantic-settings python-dotenv simpleeval spandrel "
            "torchsde trampoline zipp"
        ),
    ),
    "py_trt": (
        "TensorRT 加速 · 可选",
        ["py_detect"],
        "nvidia-cuda-runtime-cu12 tensorrt-cu12-bindings tensorrt-cu12-libs",
    ),
}


def wheel(name):
    dist = metadata.distribution(name)
    version = dist.version
    if name in {"torch", "torchvision", "tensorrt-cu12-libs"}:
        origin = json.loads(dist.read_text("direct_url.json"))
        filename = unquote(Path(urlsplit(origin["url"]).path).name)
        digest = origin["archive_info"]["hashes"]["sha256"]
        if name == "tensorrt-cu12-libs":
            urls = ["https://pypi.nvidia.com/tensorrt-cu12-libs/" + filename]
        else:
            urls = [
                f"https://{host}/whl/cu128/" + filename.replace("+", "%2B")
                for host in ("download.pytorch.org", "download-r2.pytorch.org")
            ]
        with requests.get(urls[0], stream=True, timeout=30) as response:
            response.raise_for_status()
            size = int(response.headers["Content-Length"])
    else:
        result = requests.get(
            f"https://pypi.org/pypi/{name}/{version}/json", timeout=20
        )
        result.raise_for_status()
        candidates = []
        for item in result.json()["urls"]:
            if item["packagetype"] != "bdist_wheel" or item["yanked"]:
                continue
            tags = parse_wheel_filename(item["filename"])[-1]
            if tags & TAGS.keys():
                candidates.append((min(TAGS[t] for t in tags if t in TAGS), item))
        if not candidates:
            raise ValueError(f"No compatible binary wheel: {name} {version}")
        item = min(candidates, key=lambda pair: pair[0])[1]
        filename, size = item["filename"], item["size"]
        urls, digest = [item["url"]], item["digests"]["sha256"]
    pkg, ver, _, tags = parse_wheel_filename(filename)
    if pkg != name or str(ver) != version or not tags & TAGS.keys():
        raise ValueError(filename)
    spec = {"filename": filename, "size": size, "sha256": digest, "urls": urls}
    path = ROOT / "temp/runtime-wheels" / filename
    # Reuse only cached wheels matching the independently pinned SHA-256.
    cache = Path(os.environ["LOCALAPPDATA"]) / "pip/cache"
    for url in urls:
        key = hashlib.sha224(url.encode()).hexdigest()
        candidate = cache.joinpath("http-v2", *key[:5], key + ".body")
        if verified(candidate, spec):
            path = candidate
            break
    else:
        candidate = next(
            (p for p in (cache / "wheels").rglob(filename) if verified(p, spec)), None
        )
        if candidate:
            path = candidate
        else:
            fetch(path, spec, urls)
    with ZipFile(path) as bundle:
        spec["receipt"] = receipt_hash(bundle)
    return spec


def main():
    if sys.version_info[:2] != (3, 11) or sys.platform != "win32":
        raise RuntimeError(
            "Run using the Windows embedded CPython 3.11 reference environment."
        )
    names = [n for _, _, names in GROUPS.values() for n in names.split()]
    if len(names) != len(set(names)):
        raise ValueError("Wheel belongs to multiple groups")
    with ThreadPoolExecutor(6) as pool:
        files = dict(zip(names, pool.map(wheel, names), strict=True))
    items = {}
    for key, (label, requires, names) in GROUPS.items():
        entries = [files[n] for n in names.split()]
        items[key] = {"label": label, "requires": requires, "files": entries}
        print(key, len(entries), sum(i["size"] for i in entries))
    DEST.write_text(
        json.dumps(items, ensure_ascii=False, indent=2) + "\n", encoding="utf8"
    )


if __name__ == "__main__":
    main()
