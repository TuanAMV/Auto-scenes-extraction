"""Pinned model files shared by Studio, the offline inventory and the installer."""
import hashlib
import json
from functools import lru_cache
from pathlib import Path

MODELS = Path(__file__).resolve().parents[2] / "models"
MANIFEST = json.loads(Path(__file__).with_name("model_manifest.json").read_bytes())


def _layouts(model, root):
    # Each layout is one coherent snapshot. Never combine shards from two revisions.
    yield root / model["directory"], False
    for repo in (model["repo"], *model.get("aliases", ()), model.get("modelscope", model["repo"])):
        slug = repo.replace("/", "--")
        for base in (root / repo, root / slug, root / repo.replace("/", "_"), root / ("models--" + slug)):
            yield base, True
            snapshots = base / "snapshots"
            if snapshots.is_dir():
                pinned = snapshots / model.get("revision", "main")
                yield pinned, True
                for path in sorted(snapshots.iterdir()):
                    if path != pinned and path.is_dir():
                        yield path, True


def paths(key, root=MODELS):
    model = MANIFEST[key]
    if key == "comfy_runtime":
        base = root / model["directory"]
        return base, [base / f["remote"] for f in model["files"]]
    best_count = -1
    best = None
    for base, upstream_names in dict.fromkeys(_layouts(model, root)):
        if best is not None and not base.is_dir():
            continue
        files = [base / (f["remote"] if upstream_names else f.get("local", f["remote"])) for f in model["files"]]
        count = sum(has_size(path, entry) for path, entry in zip(files, model["files"]))
        if count > best_count:
            best, best_count = (base, files), count
        if count == len(files):
            break
    return best


def has_size(path, spec):
    try:
        return path.is_file() and path.stat().st_size == spec["size"]
    except OSError:
        return False


@lru_cache(maxsize=512)
def _digest(path, size, modified_ns, changed_ns):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def verified(path, spec):
    if not has_size(path, spec):
        return False
    st = path.stat()
    return _digest(path, st.st_size, st.st_mtime_ns, st.st_ctime_ns) == spec["sha256"]


def _spec_sets(model):
    """Return the pinned download files followed by accepted bundled variants."""
    yield model["files"]
    yield from model.get("variants", ())


def inventory(key, root=MODELS, deep=False):
    model = MANIFEST[key]
    base, files = paths(key, root)
    check = verified if deep else has_size
    missing = None
    matched = False
    for specs in _spec_sets(model):
        candidate = [
            str(path.relative_to(root))
            for path, spec in zip(files, specs)
            if not check(path, spec)
        ]
        if not candidate:
            missing = []
            matched = True
            break
        if missing is None or len(candidate) < len(missing):
            missing = candidate
    assert missing is not None
    if key == "comfy_runtime" and not missing:
        from A_coreUtils.comfy_studio.packages import check_engine

        if broken := check_engine(base, model, deep=deep):
            missing = [f"ComfyUI 需要修复：{broken}"]
            matched = False
    size = sum(f["size"] for f in model["files"])
    return dict(key=key, label=model["label"], repo=model["repo"], directory=str(base),
                files=len(files), size=size,
                download_size=model.get("archive", {}).get("size", size),
                missing=missing, ready=not missing, verified=deep and matched,
                component=model.get("component", "model"))


def model_dir(key):
    return paths(key)[0]


def model_file(key, index=0):
    return paths(key)[1][index]

