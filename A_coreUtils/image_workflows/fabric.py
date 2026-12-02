"""Guided texture transfer for black-and-white ink artwork, in source coordinates."""

import cv2
import numpy as np
from PIL import Image


def transfer(source, painted, mask, swatch, point):
    x0, y0, x1, y1 = swatch
    x, y = point
    if not (
        0 <= x0 < x1 <= source.width
        and 0 <= y0 < y1 <= source.height
        and min(x1 - x0, y1 - y0) >= 16
    ):
        raise ValueError(
            "Choose a visible fabric swatch of at least 16 pixels per side."
        )
    holes = np.asarray(mask) > 127
    if holes[y0:y1, x0:x1].any():
        raise ValueError("The fabric swatch overlaps the repair mask.")
    if not (0 <= x < source.width and 0 <= y < source.height and holes[y, x]):
        raise ValueError("The fabric point must be inside the repair mask.")
    img = np.asarray(painted.convert("L"))
    # Suppress print dots before measuring edges. Region growing stops at ink
    # contours and tone changes as well as the outer edge of the repair.
    tone = cv2.GaussianBlur(img, (0, 0), 2.0)
    ink = cv2.dilate(cv2.Canny(tone, 15, 32), np.ones((3, 3), np.uint8))
    allowed = holes & (ink == 0) & (np.abs(tone.astype(float) - float(tone[y, x])) < 29)
    if not allowed[y, x]:
        raise ValueError(
            "Place the fabric point inside the material, away from an ink line."
        )
    _, regions = cv2.connectedComponents(allowed.astype("uint8"))
    fabric = np.uint8(regions == regions[y, x])
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (9, 9))
    fabric = cv2.morphologyEx(fabric, cv2.MORPH_CLOSE, kernel)
    fabric = cv2.dilate(fabric, np.ones((3, 3), np.uint8)) * holes
    feather = np.clip(
        cv2.distanceTransform(fabric.astype("uint8"), cv2.DIST_L2, 5) / 4, 0, 1
    )
    tile = np.asarray(source.convert("L"))[y0:y1, x0:x1]
    yy, xx = np.indices(img.shape, dtype="float32")
    tex = cv2.remap(
        tile, xx - x0, yy - y0, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT_101
    )
    shading = (tone.astype("float32") - float(tone[y, x])) * 0.65
    details = np.minimum(0, img.astype("float32") - tone)
    result = np.clip(tex + shading + details, 0, 255).astype("uint8")
    alpha = Image.fromarray(np.uint8(255 * feather))
    return Image.composite(
        Image.fromarray(result).convert("RGB"), painted, alpha
    ), alpha
