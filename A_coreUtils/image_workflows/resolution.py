"""Limit inference dimensions before encoding. Export coordinates stay in source pixels."""

EDGE_LIMITS = (0, 640, 896, 1280)


def limited(size, edge):
    if edge not in EDGE_LIMITS:
        raise ValueError("推理长边可选原设置、640、896 或 1280 像素。")
    if not edge or max(size) <= edge:
        return size
    ratio = edge / max(size)
    return tuple(max(1, round(n * ratio)) for n in size)
