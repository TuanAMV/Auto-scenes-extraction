"""Assign visible source pixels to model parts; generated pixels stay in a separate PSD."""

import cv2
import numpy as np


def split_visible(source, entries):
    """Entries are far-to-near and registered to source. Zero denotes unassigned pixels."""
    h, w = source.shape[:2]
    owner = np.zeros((h, w), np.uint16)
    best = np.full((h, w), np.inf, np.float32)
    for index, entry in enumerate(entries, 1):
        x, y, x2, y2 = entry["bbox"]
        roi = np.s_[y:y2, x:x2]
        model = entry["crop_canvas"][roi]
        src = source[roi]
        coverage = model[..., 3].astype(np.float32) / 255
        delta = cv2.absdiff(model[..., :3], src[..., :3]).mean(axis=2, dtype=np.float32)
        # Neighborhood agreement stabilizes antialiased strokes and near-identical flat fills.
        blur = lambda a: cv2.GaussianBlur(a, (5, 5), 1, borderType=cv2.BORDER_REPLICATE)
        local = blur(delta * coverage) / np.maximum(blur(coverage), 1e-4)
        depth = entry.get("depth_roi")
        if depth is None:
            depth = entry["depth_median"]
        else:
            depth = depth.astype(np.float32) / 255
        cost = 0.45 * delta + 0.55 * local + 26 * (1 - coverage) + 10 * depth
        # Low confidence or absent masks leave the source pixel in its own remainder layer.
        take = (src[..., 3] > 0) & (model[..., 3] >= 12) & (cost <= best[roi])
        take &= ((coverage >= 0.65) & (cost < 85)) | (cost < 65)
        owner[roi][take] = index
        best[roi][take] = cost[take]

    result = []
    for index, entry in enumerate([{"tag": "Source remainder", "depth_median": 1.0}, *entries]):
        mask = (owner == index) & (source[..., 3] != 0)
        x, y, bw, bh = cv2.boundingRect(mask.astype(np.uint8))
        if bw and bh:
            layer = np.zeros_like(source)
            layer[mask] = source[mask]
            result.append({"tag": entry["tag"], "depth_median": entry["depth_median"],
                           "crop_canvas": layer, "bbox": [x, y, x + bw, y + bh]})
    if not result:
        raise ValueError("输入图完全透明，没有可见像素可以分层。")
    return result
