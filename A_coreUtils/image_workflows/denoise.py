"""Single-frame spatial denoising with a noise estimate from a flat patch."""

import cv2
import numpy as np
from PIL import Image


def alpha_from(image, rgb):
    if "A" in image.getbands():
        rgb.putalpha(image.getchannel("A"))
    return rgb


def estimate(image, box=None):
    ycc = cv2.cvtColor(np.asarray(image.convert("RGB")), cv2.COLOR_RGB2YCrCb)
    h, w = ycc.shape[:2]
    tile = min(48, max(12, min(h, w) // 8), h, w)
    if box is None:
        # Choose low structural contrast after smoothing noise. Prefer non-clipped samples.
        smooth = cv2.GaussianBlur(ycc[:, :, 0], (5, 5), 1.5)
        candidates = []
        for y in np.linspace(0, h - tile, min(14, h), dtype=int):
            for x in np.linspace(0, w - tile, min(14, w), dtype=int):
                patch = smooth[y : y + tile, x : x + tile]
                score = float(patch.std()) + 20 * np.mean((patch < 8) | (patch > 247))
                candidates.append((score, x, y))
        _, x, y = min(candidates)
        box = (int(x), int(y), int(x + tile), int(y + tile))
    x, y, r, b = box
    if not (0 <= x < r <= w and 0 <= y < b <= h and min(r - x, b - y) >= min(8, w, h)):
        raise ValueError("请在平坦区域选取至少 8 × 8 像素。")
    patch = ycc[y:b, x:r].astype(np.float32)
    # Diagonal second difference rejects gradients. Its white-noise standard deviation is 2σ.
    residual = patch[1:, 1:] - patch[1:, :-1] - patch[:-1, 1:] + patch[:-1, :-1]
    sigma = (
        np.median(np.abs(residual), axis=(0, 1)) / 1.349
        if residual.size
        else np.zeros(3)
    )
    return ycc, list(box), sigma


def profiled(image, amount=0.65, box=None, chroma=1.0, report=None):
    if amount == 0:
        return image.copy()
    ycc, box, sigma = estimate(image, box)
    channels = []
    for i, channel in enumerate(cv2.split(ycc)):
        strength = float(np.clip(sigma[i] * 1.4, 2.5, 24))
        mix = np.clip(amount * (chroma if i else 1), 0, 1)
        smooth = (
            cv2.fastNlMeansDenoising(channel, None, strength, 7, 17) if mix else channel
        )
        channels.append(cv2.addWeighted(channel, 1 - mix, smooth, mix, 0))
    result = cv2.cvtColor(cv2.merge(channels), cv2.COLOR_YCrCb2RGB)
    if report is not None:
        report.update(sample_box=box, sigma_y_cr_cb=sigma.round(2).tolist())
    return alpha_from(image, Image.fromarray(result))
