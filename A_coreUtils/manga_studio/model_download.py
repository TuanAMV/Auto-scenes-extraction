"""Install the exact bytes in the release manifest and resume across restarts."""
import os
import re
import shutil
import zipfile
from pathlib import Path
from urllib.parse import quote, urlsplit

import requests

from .model_registry import MANIFEST, MODELS, inventory, paths, verified


class DownloadError(RuntimeError):
    pass


class _RangeUnavailable(DownloadError):
    """Try another mirror without losing the saved prefix."""


def sources(model, spec):
    if "archive" in model:
        return [model["archive"]["url"], *model["archive"].get("alternates", [])]
    if "url" in spec:
        return [spec["url"]]
    repo = model["repo"]
    name = quote(spec["remote"])
    urls = []
    if spec.get("ms_revision"):
        urls.append(f"https://modelscope.cn/models/{model['modelscope']}/resolve/{spec['ms_revision']}/{name}")
    mirrors = ["https://hf-mirror.com", os.environ.get("HF_ENDPOINT", ""), "https://huggingface.co"]
    for base in dict.fromkeys(x.rstrip("/") for x in mirrors if x):
        if urlsplit(base).scheme == "https":
            urls.append(f"{base}/{repo}/resolve/{model['revision']}/{name}")
    return urls


def _read(url, part, size, progress, *, restart=False):
    offset = part.stat().st_size if part.exists() and not restart else 0
    headers = {"Accept-Encoding": "identity"}
    host = urlsplit(url).hostname
    if host == "api.github.com":
        headers["Accept"] = "application/octet-stream"
    # Tokens belong to the official provider. Requests strips them on cross-host redirects.
    env_key = {"huggingface.co": "HF_TOKEN", "modelscope.cn": "MODELSCOPE_TOKEN"}.get(host)
    if env_key and os.environ.get(env_key):
        headers["Authorization"] = "Bearer " + os.environ[env_key]
    if offset:
        headers["Range"] = f"bytes={offset}-"
    with requests.get(url, headers=headers, stream=True, timeout=(7, 35)) as response:
        if offset and response.status_code in (200, 416):
            raise _RangeUnavailable("下载源不支持从当前位置续传")
        response.raise_for_status()
        if response.status_code == 206:
            match = re.fullmatch(r"bytes (\d+)-(\d+)/(\d+)", response.headers.get("Content-Range", ""))
            if not match or tuple(map(int, (match[1], match[3]))) != (offset, size):
                raise DownloadError("镜像返回了错误的续传位置")
            end = int(match[2]) + 1
            if not offset < end <= size:
                raise DownloadError("镜像返回了错误的文件范围")
        elif response.status_code == 200:
            offset, end = 0, size
        else:
            raise DownloadError(f"异常 HTTP 状态 {response.status_code}")
        length = response.headers.get("Content-Length")
        if length is not None and int(length) != end - offset:
            raise DownloadError("镜像文件长度与清单不符")
        source = host
        if offset:
            source = f"{host} · 从 {offset:,} 字节续传"
        elif restart:
            source = f"{host} · 下载源不支持续传，重新下载当前文件"
        progress(offset, source)
        with part.open("ab" if offset else "wb") as stream:
            for block in response.iter_content(128 * 1024):
                if offset + len(block) > end:
                    raise DownloadError("镜像返回了多余的数据")
                stream.write(block)
                offset += len(block)
                progress(offset, source)
        if offset != end:
            raise DownloadError("下载中断，已保存收到的数据")


def fetch(target, spec, urls, progress=lambda count, host: None):
    if verified(target, spec):
        return
    target.parent.mkdir(parents=True, exist_ok=True)
    part = target.with_name(target.name + "." + spec["sha256"][:16] + ".part")
    failures, auth = [], []
    # Defer a full transfer until all mirrors have had a chance to resume.
    queue = [(url, False) for url in urls]
    for url, restart in queue:
        host = urlsplit(url).hostname
        for _ in range(2):
            try:
                if part.exists() and part.stat().st_size > spec["size"]:
                    part.unlink()
                while not part.exists() or part.stat().st_size < spec["size"]:
                    _read(url, part, spec["size"], progress, restart=restart)
                    restart = False
                if not verified(part, spec):
                    part.unlink()
                    raise DownloadError("SHA-256 不一致，已丢弃错误数据")
                os.replace(part, target)
                return
            except _RangeUnavailable as exc:
                failures.append(f"{host}: {exc}")
                if (url, True) not in queue:
                    queue.append((url, True))
                break
            except requests.HTTPError as exc:
                code = exc.response.status_code
                failures.append(f"{host}: HTTP {code}")
                if code in (401, 403):
                    auth.append(host)
                if 400 <= code < 500 and code != 429:
                    break
            except (requests.RequestException, DownloadError) as exc:
                # Network exception strings can contain signed redirect URLs.
                reason = str(exc) if isinstance(exc, DownloadError) else type(exc).__name__
                failures.append(f"{host}: {reason}")
    detail = " / ".join(dict.fromkeys(failures))
    if auth:
        detail += "。访问受限，请登录对应仓库确认权限，在启动前设置 HF_TOKEN 或 MODELSCOPE_TOKEN，再重试"
    raise DownloadError(f"{target.name} 下载失败。{detail}")


def install(key, root=MODELS, progress=lambda count, name: None):
    model = MANIFEST[key]
    _, files = paths(key, root)
    # Keep a verified bundled variant (e.g. the patched FG-CLIP2 implementation).
    if ("archive" in model or model.get("variants")) and inventory(key, root, deep=True)["ready"]:
        return
    if "archive" in model:
        spec = model["archive"]
        archive = root / ".downloads" / spec.get("filename", Path(spec["url"]).name)
        fetch(archive, spec, sources(model, spec), progress)
        with zipfile.ZipFile(archive) as bundle:
            for entry, target in zip(model["files"], files):
                if verified(target, entry):
                    continue
                name, = [n for n in bundle.namelist() if n == entry["remote"] or n.endswith("/" + entry["remote"])]
                target.parent.mkdir(parents=True, exist_ok=True)
                tmp = target.with_suffix(target.suffix + ".unpack")
                with bundle.open(name) as stream, tmp.open("wb") as out:
                    shutil.copyfileobj(stream, out)
                if not verified(tmp, entry):
                    raise DownloadError(f"{name} 解压校验失败")
                os.replace(tmp, target)
        return
    total_done = 0
    for spec, target in zip(model["files"], files):
        def report(count, host):
            progress(total_done + count, f"{host} · {target.name}")
        fetch(target, spec, sources(model, spec), report)
        total_done += spec["size"]
        progress(total_done, target.name)
    if key == "comfy_runtime":
        from A_coreUtils.comfy_studio import gpu_slot
        from A_coreUtils.comfy_studio.packages import check_engine

        with gpu_slot():
            check_engine(root / model["directory"], model, repair=True,
                         progress=lambda name: progress(total_done, name))
