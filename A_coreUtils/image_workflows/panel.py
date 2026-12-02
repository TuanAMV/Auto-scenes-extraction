"""Panel coordinates and speech balloon detection in scan pixels."""

from pathlib import Path
import cv2
import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[2]
MODELS = ROOT / "models"
DEMO = ROOT / "reference/manga_frames/vol03/0178_f01.jpg"
DEFAULT_CROWN_RATIO = 0.32


def visible_reference(panel, mask):
    """Supply color and layout context without re-encoding lettering in a masked speech balloon."""
    scale = min(1.0, 384 / max(panel.size))
    shape = tuple(max(1, round(n * scale)) for n in panel.size)
    small = cv2.resize(np.asarray(panel), shape, interpolation=cv2.INTER_AREA)
    holes = cv2.resize(np.asarray(mask), shape, interpolation=cv2.INTER_AREA)
    holes = cv2.dilate((holes > 0).astype(np.uint8), np.ones((3, 3), np.uint8))
    guide = cv2.inpaint(small, holes, 3, cv2.INPAINT_TELEA)
    fill = Image.fromarray(guide).resize(panel.size, Image.Resampling.BICUBIC)
    return Image.composite(fill, panel, mask)


def panel_box(image):
    # Single-panel input: ignore empty paper surrounding the ink. Leave
    # large intentional blank areas inside the composition alone.
    ink = np.asarray(image.convert("L")) < 226
    ys = np.flatnonzero(ink.sum(axis=1) >= max(3, image.width // 200))
    xs = np.flatnonzero(ink.sum(axis=0) >= max(3, image.height // 200))
    if not len(xs) or not len(ys):
        return (0, 0, *image.size)
    x, y, r, b = int(xs[0]), int(ys[0]), int(xs[-1] + 1), int(ys[-1] + 1)
    return (
        x if x < image.width * 0.12 else 0,
        y if y < image.height * 0.12 else 0,
        r if r > image.width * 0.88 else image.width,
        b if b > image.height * 0.88 else image.height,
    )


def top_rule(panel):
    """Find a thin, long ink rule touching a top corner with a visible drop in density below it."""
    ink = np.asarray(panel.convert("L")) < 160
    height, width = ink.shape
    mask = np.zeros_like(ink, dtype=np.uint8)
    if min(height, width) < 16:
        return Image.fromarray(mask)
    limit = max(3, min(9, round(width * 0.012)))
    for y in range(limit):
        row = ink[y]
        edges = np.flatnonzero(np.diff(np.r_[False, row, False].astype(int)))
        for left, right in edges.reshape(-1, 2):
            if right - left < width * 0.44 or min(left, width - right) > max(
                2, width * 0.008
            ):
                continue
            below = ink[y + limit + 1 : y + limit + 5, left:right]
            if below.size and below.mean() < 0.38:
                mask[y, left:right] = 255
        if mask[y].any():
            # A balloon may interrupt a panel frame, leaving a short segment at the other corner.
            for left, right in edges.reshape(-1, 2):
                if (
                    (left <= 1 or right >= width - 1)
                    and right - left >= 4
                    and ink[y + limit + 1 : y + limit + 5, left:right].mean() < 0.38
                ):
                    mask[y, left:right] = 255
    return Image.fromarray(mask)


def paper_patches(panel, roi):
    """Identify border balloons abutting blank paper with detail entering from one side."""
    rgb = np.asarray(panel.convert("RGB"))
    gray = np.asarray(panel.convert("L"))
    holes = np.uint8(np.asarray(roi) > 0)
    n, labels, stats, centers = cv2.connectedComponentsWithStats(holes)
    h, w = holes.shape
    margin = max(2, round(min(h, w) * 0.012))
    patches = []
    for i in range(1, n):
        x, y, bw, bh, area = stats[i]
        if area < 64 or min(x, y, w - x - bw, h - y - bh) > margin:
            continue
        region = labels == i
        distance = cv2.distanceTransform(np.uint8(~region), cv2.DIST_L2, 5)
        ring = (distance >= margin) & (distance <= 3 * margin + 1) & ~holes.astype(bool)
        ring[: 2 * margin] = ring[-2 * margin :] = False
        ring[:, :margin] = ring[:, -margin:] = False
        ys, xs = np.where(ring)
        if len(xs) < 100:
            continue
        sectors = (
            np.floor(
                (np.arctan2(ys - centers[i, 1], xs - centers[i, 0]) + np.pi) * 6 / np.pi
            ).astype(int)
            % 12
        )
        densities = [
            np.mean(gray[ys[sectors == t], xs[sectors == t]] < 200)
            for t in range(12)
            if (sectors == t).sum() >= margin * 5
        ]
        if len(densities) < 6 or np.mean(np.array(densities) < 0.02) < 0.5:
            continue
        paper = rgb[ring & (gray > 240)]
        if (
            len(paper) < 0.65 * len(xs)
            or np.percentile(paper.max(axis=1) - paper.min(axis=1), 90) > 8
        ):
            continue
        on_ink = (gray < 175) & ring
        dist_ink = cv2.distanceTransform(np.uint8(~on_ink), cv2.DIST_L2, 5)
        # Keep synthesis near existing strokes; monotonically fade it towards measured paper.
        fade = np.clip((dist_ink - 2 * margin) / (3 * margin), 0, 1)
        alpha = Image.fromarray(np.uint8(np.round(255 * fade * region)))
        patches.append((alpha, tuple(int(v) for v in np.median(paper, axis=0))))
    return patches


def detect(image, model, conf, grow=None):
    from ultralytics import YOLO

    detector = YOLO(str(model))
    ids = [k for k, name in detector.names.items() if name.lower() == "balloon"]
    if not ids:
        raise ValueError("Detector has no balloon class")
    result = detector.predict(
        image,
        classes=ids,
        conf=conf,
        imgsz=1280,
        device="cpu",
        retina_masks=True,
        verbose=False,
    )[0]
    mask = np.zeros((image.height, image.width), np.uint8)
    if result.masks is not None:
        for m in result.masks.data.cpu().numpy():
            contours, _ = cv2.findContours(
                m.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
            )
            if contours:
                shape = np.zeros_like(mask)
                cv2.drawContours(
                    shape, [max(contours, key=cv2.contourArea)], -1, 255, cv2.FILLED
                )
                # A flat detector boundary sometimes cuts through the white
                # interior. Recover the enclosed paper up to its ink contour.
                gray = np.asarray(image.convert("L"))
                _, labels = cv2.connectedComponents(np.uint8(gray > 208))
                overlaps = np.bincount(labels[shape > 0].ravel())
                if len(overlaps) > 1:
                    idx = overlaps[1:].argmax() + 1
                    enclosed = labels == idx
                    if (
                        overlaps[idx] > 0.35 * np.count_nonzero(shape)
                        and overlaps[idx] > 0.8 * enclosed.sum()
                    ):
                        shape[enclosed] = 255
                mask |= shape
    if grow is None:
        grow = max(4, min(9, round(min(image.size) * 0.013)))
    if grow:
        kernel = cv2.getStructuringElement(
            cv2.MORPH_ELLIPSE, (2 * grow + 1, 2 * grow + 1)
        )
        mask = cv2.dilate(mask, kernel)
    result_mask = Image.new("L", image.size)
    box = panel_box(image)
    result_mask.paste(Image.fromarray(mask).crop(box), box[:2])
    return result_mask, len(result.boxes)
