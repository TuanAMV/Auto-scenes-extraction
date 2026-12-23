"""Exercise an actual PSD round trip with crossed occlusion on a non-square canvas."""

import tempfile
import unittest
from pathlib import Path

import numpy as np
from psd_tools import PSDImage

from A_coreUtils.layers.export import save_psd
from A_coreUtils.layers.visible_parts import split_visible


class VisibleExportTest(unittest.TestCase):
    def test_crossed_occlusion_and_transparency(self):
        source = np.zeros((8, 16, 4), dtype=np.uint8)
        parts = []
        for tag, color in (("图层 02 · 丝带", (50, 60, 200)), ("coat", (200, 50, 60))):
            rgba = np.full_like(source, [*color, 255])
            rgba[:, 12:, 3] = 0
            parts.append({"tag": tag, "crop_canvas": rgba, "bbox": [0, 0, 16, 8]})
        source[:, :6] = parts[0]["crop_canvas"][:, :6]
        source[:, 6:12] = parts[1]["crop_canvas"][:, 6:12]
        source[2, 14] = [234, 176, 255, 128]  # Uncovered by either generated part.
        visible = split_visible(source, parts)
        by_tag = {p["tag"]: p["crop_canvas"] for p in visible}
        self.assertTrue(np.all(by_tag["图层 02 · 丝带"][:, :6] == source[:, :6]))
        self.assertFalse(by_tag["coat"][:, :6, 3].any())
        np.testing.assert_array_equal(by_tag["Source remainder"][2, 14], source[2, 14])
        self.assertEqual(len(visible), 3)
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp) / "parts.psd"
            save_psd(path, visible, (16, 8))
            reopened = PSDImage.open(path)
            self.assertEqual(reopened.size, (16, 8))
            self.assertEqual(reopened[1].name, "图层 02 · 丝带")
            actual = np.asarray(reopened.composite(force=True, apply_icc=False))
            cached = np.asarray(reopened.topil(apply_icc=False))
            for im in (actual, cached):
                np.testing.assert_array_equal(im[..., 3], source[..., 3])
            self.assertLessEqual(
                np.abs(
                    actual[source[..., 3] > 0].astype(int) - source[source[..., 3] > 0]
                ).max(),
                1,
            )
            reopened[1].visible = False
            hidden = np.asarray(reopened.composite(force=True, apply_icc=False))
            self.assertFalse(hidden[:, :6, 3].any())
            np.testing.assert_array_equal(hidden[:, 6:12], source[:, 6:12])
