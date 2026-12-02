"""Color a finished manga panel with a separate palette reference and Qwen Image 2.1."""

import cv2
import numpy as np
from PIL import Image, ImageOps

from .resolution import limited

PROMPT = (
    "Colorize image 1. Image 1 is the exact drawing to edit: keep its framing, face, pose, "
    "line art, screentone, background, existing lettering, objects and clothing shapes. "
    "Image 2 is a palette reference only. Use its hair, skin and eye colors for the corresponding "
    "features. Match existing garments and accessories by material, not by position. "
    "Do not introduce a garment, prop or background that appears only in image 2. "
    "Use clean flat anime colors, subtle shadows and the original black ink. Output image 1 in color."
)


def rgb(path):
    with Image.open(path) as im:
        im = ImageOps.exif_transpose(im).convert("RGBA")
        paper = Image.new("RGB", im.size, "white")
        paper.paste(im, mask=im.getchannel("A"))
        return paper


def fit_grid(im, area, edge=0):
    w, h = im.size
    scale = min((area / (w * h)) ** 0.5, 1536 / max(w, h), 3.0)
    dims = limited(tuple(max(1, round(v * scale)) for v in im.size), edge)
    size = tuple(max(32, round(v / 32) * 32) for v in dims)
    return im.resize(size, Image.Resampling.LANCZOS)


def keep_ink(source, color):
    """Use local pigment from the model, but print the target's fine ink edges on top."""
    gray = np.array(source.convert("L"))
    g = gray.astype(np.float32)
    color = np.asarray(color.convert("RGB"))
    k = max(3, min(15, 2 * round(min(gray.shape) / 170) + 1))
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k))
    pigment = cv2.morphologyEx(
        cv2.medianBlur(color, 3), cv2.MORPH_CLOSE, kernel
    ).astype(np.float32)
    paper = cv2.dilate(gray, kernel).astype(np.float32)
    density = (g + 1) / (paper + 1)
    result = pigment * density[..., None]
    # Guarantee original black ink remains neutral, also inside large solid fills.
    dark = np.clip((32 - g) / 24, 0, 1)[..., None]
    return Image.fromarray(
        np.uint8(np.rint(np.clip(result * (1 - dark) + g[..., None] * dark, 0, 255)))
    )
