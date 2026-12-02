"""Local image repair for user-painted masks."""

import cv2
import numpy as np
from PIL import Image


def fill(image, mask, width):
    color = cv2.inpaint(
        np.asarray(image.convert("RGB")), np.asarray(mask), width, cv2.INPAINT_TELEA
    )
    if image.mode == "RGBA":
        repaired = Image.fromarray(color)
        repaired.putalpha(image.getchannel("A"))
    else:
        repaired = Image.fromarray(color)
    result = image.copy()
    result.paste(repaired, mask=mask)
    return result
