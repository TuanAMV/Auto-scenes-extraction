"""Suppress printed screens in selected areas, keeping the source grid and alpha."""

import cv2
import numpy as np
from PIL import Image


def periodic_detail(gray, max_period, tile):
    # Hann analysis and synthesis with 50% overlap give smooth transitions even
    # when the direction or spacing changes between neighboring pieces of clothing.
    stride = tile // 2
    h, w = gray.shape
    bordered = cv2.copyMakeBorder(
        gray,
        stride,
        stride + (-h) % stride,
        stride,
        stride + (-w) % stride,
        cv2.BORDER_REFLECT_101,
    )
    window = np.outer(np.hanning(tile), np.hanning(tile)).astype(np.float32)
    window_sum = window.sum()
    weight = window**2
    residual = np.zeros_like(bordered)
    weights = np.zeros_like(bordered)
    detected = np.zeros_like(bordered)
    freq = np.fft.fftfreq(tile)
    band = np.hypot(freq[:, None], freq) >= 1 / max_period
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7))
    for y in range(0, bordered.shape[0] - stride, stride):
        for x in range(0, bordered.shape[1] - stride, stride):
            area = np.s_[y : y + tile, x : x + tile]
            patch = bordered[area]
            weights[area] += weight
            if np.ptp(patch) < 4:
                continue
            centered = (patch - (patch * window).sum() / window_sum) * window
            spectrum = cv2.dft(centered, flags=cv2.DFT_COMPLEX_OUTPUT)
            amplitude = cv2.magnitude(spectrum[:, :, 0], spectrum[:, :, 1])
            # A recurring screen produces isolated, conjugate peaks. A single
            # outline spreads energy along a ridge and should remain as ink.
            extended = np.pad(amplitude, 3, mode="wrap")
            local = cv2.dilate(extended, np.ones((3, 3), np.uint8))[3:-3, 3:-3]
            baseline = cv2.medianBlur(extended, 5)[3:-3, 3:-3]
            peaks = (
                band
                & (amplitude >= local)
                & (amplitude > 4.5 * baseline + window_sum * 0.42)
            )
            if not peaks.any():
                continue
            detected[area] += weight
            notch = cv2.dilate(np.pad(peaks.astype(np.float32), 4, mode="wrap"), kernel)
            notch = cv2.GaussianBlur(notch, (3, 3), 0.65)[4:-4, 4:-4]
            detail = cv2.idft(
                spectrum * notch[:, :, None], flags=cv2.DFT_SCALE | cv2.DFT_REAL_OUTPUT
            )
            residual[area] += detail * window
    center = np.s_[stride : stride + h, stride : stride + w]
    norm = np.maximum(weights[center], 1e-6)
    return residual[center] / norm, detected[center] / norm


def grain_detail(gray, radius):
    # Estimate the local gray tone. Directed closings retain long dark strokes
    # while removing isolated pinpricks from the ink guide.
    base = cv2.GaussianBlur(gray, (0, 0), radius)
    k = 2 * radius + 1
    ink = np.full_like(gray, 255)
    paper = np.zeros_like(gray)
    for theta in np.linspace(0, np.pi, 8, endpoint=False):
        dx, dy = np.rint(radius * np.array([np.cos(theta), np.sin(theta)])).astype(int)
        kernel = np.zeros((k, k), np.uint8)
        cv2.line(kernel, (radius - dx, radius - dy), (radius + dx, radius + dy), 1)
        np.minimum(ink, cv2.morphologyEx(gray, cv2.MORPH_CLOSE, kernel), out=ink)
        np.maximum(paper, cv2.morphologyEx(gray, cv2.MORPH_OPEN, kernel), out=paper)
    # Keep a dark or light continuous stroke when it stands out from the local tone.
    contrast = np.maximum(base - ink, paper - base)
    protection = np.clip((contrast - 14) / 40, 0, 1)
    # Remove line pixels from the tone estimate to avoid dragging black ink
    # into neighbouring skin when smoothing a pale region.
    free = 1 - protection
    normalizer = cv2.GaussianBlur(free, (0, 0), radius)
    background = cv2.GaussianBlur(gray * free, (0, 0), radius) / np.maximum(
        normalizer, 0.001
    )
    background = np.where(normalizer > 0.08, background, base)
    return (gray - background) * free


def descreen(image, mask, pattern="periodic", size="medium", strength=0.95):
    if pattern not in ("periodic", "grain") or size not in ("fine", "medium", "coarse"):
        raise ValueError("请选择有效的网点类型和间距。")
    if not 0 <= strength <= 1 or mask.size != image.size:
        raise ValueError("强度须为 0–1，选区尺寸须与原图一致。")
    box = mask.getbbox()
    result = image.copy()
    if not box or strength == 0:
        return result
    # Keep the FFT grid aligned to original pixels when using a small face mask;
    # split large scans into strips to bound temporary float buffers.
    margin = 96
    left = max(0, (box[0] // 48) * 48 - margin)
    right = min(image.width, box[2] + margin)
    period, radius = {"fine": (6, 2), "medium": (12, 3), "coarse": (20, 5)}[size]
    for y in range(box[1], box[3], 576):
        end = min(y + 576, box[3])
        top = max(0, (y // 48) * 48 - margin)
        source = image.crop((left, top, right, min(image.height, end + margin)))
        gray = np.asarray(source.convert("L"), dtype=np.float32)
        if pattern == "periodic":
            detail, confidence = periodic_detail(gray, period, 96)
            filtered = np.clip(gray - detail, 0, 255)
            # A smaller window resolves narrow screened regions around hair and collars.
            fine, near_edges = periodic_detail(filtered, period, 48)
            detail += fine
            filtered = np.clip(gray - detail, 0, 255)
            np.maximum(confidence, near_edges, out=confidence)
            # Near the end of a printed patch its FFT peaks broaden. Finish the
            # residual locally, gated by nearby periodicity and two-sided texture.
            high = gray - cv2.GaussianBlur(gray, (0, 0), 1.6)
            light = cv2.blur((high > 5).astype(np.float32), (9, 9))
            dark = cv2.blur((high < -5).astype(np.float32), (9, 9))
            texture = np.clip((np.minimum(light, dark) - 0.05) * 7, 0, 1)
            support = cv2.dilate(confidence, np.ones((25, 25), np.uint8))
            detail += support * texture * grain_detail(filtered, radius)
            # Avoid ringing into flat paper next to a patterned area.
            kernel = np.ones((period + 1, period + 1), np.uint8)
            local_max = cv2.dilate(gray, kernel)
            local_min = cv2.erode(gray, kernel)
            detail = np.clip(detail, gray - local_max, gray - local_min)
        else:
            detail = grain_detail(gray, radius)
        dest = (box[0], y, box[2], end)
        crop = (box[0] - left, y - top, box[2] - left, end - top)
        change = detail[crop[1] : crop[3], crop[0] : crop[2]] * strength
        channels = list(source.crop(crop).split())
        count = 1 if image.mode in ("L", "LA") else 3
        for i in range(count):
            corrected = np.asarray(channels[i], dtype=np.float32) - change
            channels[i] = Image.fromarray(
                corrected.round().clip(0, 255).astype(np.uint8)
            )
        result.paste(Image.merge(image.mode, channels), dest[:2], mask.crop(dest))
    return result
