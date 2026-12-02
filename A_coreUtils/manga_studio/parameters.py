"""Validate Studio job controls before acquiring the GPU."""

from math import isfinite


class ParameterError(ValueError):
    pass


def numeric(data, key, default, low, high=None):
    value = data.get(key, default)
    if (type(value) not in (int, float) or not isfinite(value)
            or value < low or (high is not None and value > high)
            or (type(default) is int and int(value) != value)):
        raise ParameterError(f"{key} 超出有效范围或类型错误：{value!r}")
    return type(default)(value)


def flag(data, key, default):
    value = data.get(key, default)
    if type(value) is not bool:
        raise ParameterError(f"{key} 必须为 true 或 false")
    return value


def pick(data, key, default, *others):
    value = data.get(key, default)
    if value not in (default, *others):
        raise ParameterError(f"{key} 不支持此选项：{value!r}")
    return value


def mapping(value, name):
    if not isinstance(value, dict):
        raise ParameterError(f"{name} 必须为参数对象")
    return value


def vector_options(models, raw):
    from .config import CLIP_BATCH_SIZE, CLIP_IO_WORKERS, HARUKA_THRESHOLDS, MAX_IMAGE_SIDE

    raw = mapping(raw, "options")
    options = {"incremental": flag(raw, "incremental", True)}
    for model in models:
        item = mapping(raw.get(model, {}), model)
        if model == "haruka":
            thresholds = mapping(item.get("thresholds", {}), "thresholds")
            options[model] = dict(provider=pick(item, "provider", "tensorrt", "cuda"),
                                  thresholds={k: numeric(thresholds, k, v, 0, 1) for k, v in HARUKA_THRESHOLDS.items()})
        elif model == "clip":
            options[model] = dict(provider=pick(item, "provider", "tensorrt", "cuda"),
                                  batch_size=numeric(item, "batch_size", CLIP_BATCH_SIZE, 1, 128),
                                  io_workers=numeric(item, "io_workers", CLIP_IO_WORKERS, 1, 32))
        else:
            options[model] = dict(dim=pick(item, "dim", 512, 1024, 2048),
                                  max_image_side=numeric(item, "max_image_side", MAX_IMAGE_SIDE, 1))
    return options
