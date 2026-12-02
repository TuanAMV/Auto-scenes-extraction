"""Image assets and validated jobs for the lazy Studio workflow page."""

import json
import re
import shutil
from io import BytesIO
from pathlib import Path
from uuid import uuid4

from flask import Blueprint, abort, jsonify, request, send_file
from PIL import Image, ImageOps, UnidentifiedImageError
from . import storage
from .config import OUTPUT_ROOT, ROOT, YOLO_BALLOON_MODEL

BASE = OUTPUT_ROOT / "image_workflows"
ASSETS = BASE / "assets"
RUNS = BASE / "runs"
bp = Blueprint("studio_images", __name__, url_prefix="/api/manga/image")
TASKS = (
    "clean",
    "both",
    "head",
    "scene",
    "colorize",
    "lines",
    "descreen",
    "cutout",
    "enhance",
)


def checked_id(value):
    if not re.fullmatch(r"[a-zA-Z0-9_-]{1,100}", str(value or "")):
        raise ValueError("图片或数据集编号无效。")
    return value


def asset(key):
    if (
        not re.fullmatch("[0-9a-f]{32}", key or "")
        or not (ASSETS / key / "source.png").exists()
    ):
        abort(404)
    return ASSETS / key


def read_image(stream, mode=None):
    try:
        with Image.open(stream) as original:
            if original.width * original.height > 16_000_000:
                raise ValueError("输入超过 1600 万像素。")
            alpha = "A" in original.getbands() or "transparency" in original.info
            return ImageOps.exif_transpose(original).convert(
                mode or ("RGBA" if alpha else "RGB")
            )
    except (UnidentifiedImageError, OSError) as exc:
        raise ValueError("无法读取图片。") from exc


@bp.errorhandler(ValueError)
def invalid(exc):
    return jsonify(success=False, error=str(exc)), 400


def frame_mask(ds, ws, rel, size):
    directory = Path(ds["root"]).parent / "masks"
    manifest = storage.read_json(directory / "manifest.json", {})
    if (manifest.get("dataset_id"), manifest.get("workspace_id")) != (
        ds["dataset_id"],
        ws,
    ):
        return None
    record = next(
        (r for r in manifest.get("items", []) if Path(r["source"]) == Path(rel)), None
    )
    if record:
        path = (directory / record["mask"]).resolve()
        if path.is_relative_to(directory.resolve()) and storage.mask_matches(Path(ds["root"]) / rel, path, record):
            mask = read_image(path, "L").point(lambda v: 255 if v >= 128 else 0)
            if mask.size == size:
                return mask
    return None


def match_upload(image, filename, ws):
    # File-picker uploads have no path. Only reuse a candidate after comparing the pixels.
    workspaces = (
        [storage.load_workspace(checked_id(ws))] if ws else storage.list_workspaces()
    )
    for workspace in filter(None, workspaces):
        for item in workspace.get("datasets", []):
            if item.get("type") not in ("frames", None):
                continue
            ds = storage.get_dataset(workspace["id"], item["id"])
            if not ds or ds["type"] != "frames":
                continue
            for row in ds["images"]:
                if (
                    Path(row["rel_path"]).name.casefold()
                    != Path(filename).name.casefold()
                ):
                    continue
                mask = frame_mask(ds, workspace["id"], row["rel_path"], image.size)
                if mask is not None:
                    path = Path(ds["root"]) / row["rel_path"]
                    if (
                        path.is_file()
                        and read_image(path, "RGBA").tobytes()
                        == image.convert("RGBA").tobytes()
                    ):
                        return mask
    return None


@bp.get("/frame-sets")
def frame_sets():
    entries = []
    for ws in storage.list_workspaces():
        for item in ws.get("datasets", []):
            if item.get("type") == "frames":
                entries.append(
                    dict(
                        workspace=ws["id"],
                        dataset=item["id"],
                        label=f"{ws.get('name', ws['id'])} · {item['label']}",
                    )
                )
    return jsonify(entries=entries)


@bp.get("/frames/<ws>/<dataset>")
def frame_choices(ws, dataset):
    ds = storage.get_dataset(checked_id(ws), checked_id(dataset))
    if not ds or ds.get("type") != "frames":
        abort(404)
    return jsonify(
        images=[{"id": r["id"], "rel_path": r["rel_path"]} for r in ds["images"]]
    )


@bp.post("/input")
def input_image():
    upload = request.files.get("file")
    ws = request.form.get("workspace")
    mask = None
    if upload:
        image = read_image(upload.stream)
        mask = match_upload(image, upload.filename, ws)
    elif request.form.get("example") == "1":
        from .sample import example_panel
        image = example_panel()
    else:
        ds = storage.get_dataset(
            checked_id(ws), checked_id(request.form.get("dataset"))
        )
        row = next(
            (
                r
                for r in (ds or {}).get("images", [])
                if r["id"] == request.form.get("frame")
            ),
            None,
        )
        if not row or (
            ds["type"] != "frames" and request.form.get("registered") != "1"
        ):
            raise ValueError("请选择已注册的 Frame。")
        image = read_image(Path(ds["root"]) / row["rel_path"])
        if ds["type"] == "frames":
            mask = frame_mask(ds, ws, row["rel_path"], image.size)
    folder = ASSETS / uuid4().hex
    folder.mkdir(parents=True)
    image.save(folder / "source.png")
    if mask is not None:
        mask.save(folder / "frame_mask.png")
    return jsonify(
        key=folder.name,
        size=image.size,
        existing_mask=mask is not None,
        has_alpha="A" in image.getbands()
        and image.getchannel("A").getextrema()[0] < 255,
    )


@bp.get("/asset/<key>/<name>")
def source_file(key, name):
    if name not in ("source.png", "frame_mask.png"):
        abort(404)
    path = asset(key) / name
    if not path.is_file():
        abort(404)
    return send_file(path)


@bp.post("/mask/<key>")
def suggestion(key):
    path = asset(key) / "source.png"
    mode = request.form.get("mode")
    with Image.open(path) as im:
        if mode == "balloon":
            from ..image_workflows.panel import detect

            mask, _ = detect(im.convert("RGB"), YOLO_BALLOON_MODEL, 0.25)
        else:
            raise ValueError("无效的遮罩模式。")
    buf = BytesIO()
    mask.save(buf, "PNG")
    buf.seek(0)
    return send_file(buf, mimetype="image/png")


def choice(v, allowed):
    if v not in allowed:
        raise ValueError("未知参数选项。")
    return v


def bounded(v, minimum, maximum):
    if (
        isinstance(v, bool)
        or not isinstance(v, (str, int, float))
        or not minimum <= float(v) <= maximum
    ):
        raise ValueError(f"数值应在 {minimum} 至 {maximum} 之间。")
    return float(v)


def options(raw):
    if not isinstance(raw, dict):
        raise ValueError("参数格式错误。")
    opt = {}
    for key, default, allowed in [
        ("task", "clean", TASKS),
        ("speed", "turbo8", ("turbo8", "pruna6", "standard")),
        ("edge", 896, (0, 640, 896, 1280)),
        ("scale", 1, (1, 2)),
        ("method", "profile", ("profile", "qwen", "restore", "none")),
        ("screen_pattern", "periodic", ("periodic", "grain")),
        ("screen_size", "medium", ("fine", "medium", "coarse")),
        ("kv", "auto", ("auto", "int8", "off")),
        ("workflow", "split", ("split", "joint")),
        ("reference", "visible", ("off", "visible", "original")),
        ("edge_noise", 0, (0, 1, 2)),
    ]:
        opt[key] = choice(raw.get(key, default), allowed)
    for key, default, lo, hi in [
        ("strength", 0.75, 0, 1),
        ("screen_strength", 0.95, 0, 1),
        ("chroma", 1, 0, 2),
        ("lora_weight", 1, 0, 1.5),
        ("seed", 42, 0, 2**32 - 1),
        ("steps", {"scene": 25, "cutout": 30}.get(opt["task"], 40), 1, 60),
        ("ratio", 32, 10, 50),
        ("top", 20, 0, 100),
        ("bottom", 0, 0, 100),
        ("left", 0, 0, 100),
        ("right", 0, 0, 100),
    ]:
        n = bounded(raw.get(key, default), lo, hi)
        if (
            key not in ("strength", "screen_strength", "chroma", "lora_weight")
            and not n.is_integer()
        ):
            raise ValueError("此参数需要整数。")
        opt[key] = int(n) if n.is_integer() else n
    for key in ("prompt", "negative", "body", "head"):
        opt[key] = str(raw.get(key, "")).strip()
        if len(opt[key]) > 1200:
            raise ValueError("提示词最多 1200 字。")
    for key, default in (
        ("cut_original", True),
        ("edge_restore", False),
        ("full_bleed", False),
    ):
        opt[key] = raw.get(key, default)
        if type(opt[key]) is not bool:
            raise ValueError(f"{key} 必须为布尔值。")
    for key, count in (("sample", 4), ("swatch", 4), ("point", 2)):
        v = raw.get(key)
        if v is not None and not (
            isinstance(v, list) and len(v) == count and all(type(n) is int for n in v)
        ):
            raise ValueError("选区坐标无效。")
        opt[key] = v
    if bool(opt["swatch"]) != bool(opt["point"]):
        raise ValueError("布样框和续花点需一起设置。")
    if opt["negative"] and opt["speed"] != "standard":
        raise ValueError("负面提示词需要标准模式。")
    if opt["task"] == "enhance" and opt["method"] == "none" and opt["scale"] == 1:
        raise ValueError("请选择降噪或 2× 超分。")
    return opt


@bp.post("/run")
def submit():
    from .app import _jobs, _search, _err

    if _jobs.current():
        return _err("已有任务在运行。", 409)
    source = asset(request.form.get("key", "")) / "source.png"
    opt = options(json.loads(request.form.get("options", "{}")))
    task = opt["task"]
    with Image.open(source) as im:
        size = im.size
    if opt["sample"] and task == "enhance" and opt["method"] == "profile":
        x, y, r, b = opt["sample"]
        if not (
            0 <= x < r <= size[0]
            and 0 <= y < b <= size[1]
            and min(r - x, b - y) >= min(8, *size)
        ):
            raise ValueError("请在平坦区域选取至少 8 × 8 像素。")
    if opt["swatch"] and task in ("clean", "both"):
        x, y, r, b = opt["swatch"]
        px, py = opt["point"]
        if not (
            0 <= x < r <= size[0]
            and 0 <= y < b <= size[1]
            and min(r - x, b - y) >= 16
            and 0 <= px < size[0]
            and 0 <= py < size[1]
        ):
            raise ValueError("请在原图框选至少 16 × 16 像素的布样，并点选续花位置。")
    if task == "scene":
        from ..image_workflows.outpaint import layout

        layout(size, {k: opt[k] for k in ("top", "bottom", "left", "right")})
    if task == "enhance" and size[0] * size[1] * opt["scale"] ** 2 > 48_000_000:
        raise ValueError("输出超过 4800 万像素。")
    mask = reference = None
    if task in ("clean", "both", "descreen"):
        if "mask" not in request.files:
            raise ValueError("请生成或绘制选区。")
        mask = read_image(request.files["mask"], "L").point(
            lambda n: 255 if n >= 128 else 0
        )
        if mask.size != size or not mask.getbbox():
            raise ValueError("遮罩须与原图同尺寸，且包含白色选区。")
    if task == "colorize":
        if "reference" not in request.files:
            raise ValueError("请添加上色参考图。")
        reference = read_image(request.files["reference"], "RGB")
    folder = RUNS / uuid4().hex
    folder.mkdir(parents=True)
    try:
        shutil.copyfile(source, folder / "source.png")
        if mask is not None:
            mask.save(folder / "mask.png")
        if reference is not None:
            reference.save(folder / "reference.png")
        storage.atomic_write_json(folder / "options.json", opt)
        _search.unload()
        job = _jobs.start("image_workflow", {"run": folder.name})
    except RuntimeError as exc:
        return _err(str(exc), 409)
    return jsonify(success=True, job=job, run=folder.name)


@bp.get("/result/<key>/<name>")
def result(key, name):
    if not re.fullmatch("[0-9a-f]{32}", key) or name not in (
        "result.png",
        "alpha.png",
        "report.json",
        "mask.png",
    ):
        abort(404)
    path = RUNS / key / name
    if not path.is_file():
        abort(404)
    return send_file(path)
