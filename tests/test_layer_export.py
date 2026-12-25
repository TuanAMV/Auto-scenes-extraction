"""Exercise an actual PSD round trip with crossed occlusion on a non-square canvas."""

import json
import tempfile
import unittest
from pathlib import Path
from zipfile import ZipFile

import numpy as np
from PIL import Image
from psd_tools import PSDImage

from A_coreUtils.layers import layer_request, settings
from A_coreUtils.layers.export import ROOT, export, save_psd
from A_coreUtils.layers.visible_parts import split_visible


class VisibleExportTest(unittest.TestCase):
    def test_character_plan_uses_clean_prompts_and_preserves_alpha(self):
        opts = settings({"layers": 3, "plan": "iris|Eyes\nhand|Hands\nface|Head"})
        prompt = layer_request(opts)["prompt"]
        self.assertIn("Layer 1: Eyes", prompt)
        self.assertNotIn("iris|", prompt)
        with self.assertRaises(ValueError):
            settings({"layers": 2, "plan": "face|Head\nbad|unknown"})
        self.assertIn(
            "Layer 2: 人物",
            layer_request({"layers": 2, "plan": "花瓣\n人物"})["prompt"],
        )
        with tempfile.TemporaryDirectory(dir=ROOT) as temp:
            folder = Path(temp)
            render = folder / "ming"
            render.mkdir()
            eyes = Image.new("RGBA", (48, 30))
            eyes.paste((26, 34, 44, 255), (4, 7, 9, 12))
            eyes.paste((26, 34, 44, 255), (16, 7, 21, 12))
            eyes.putpixel((12, 8), (33, 42, 7, 50))
            eyes.save(render / "layer_01.png")
            head = Image.new("RGBA", eyes.size)
            head.paste((200, 170, 130, 255), (1, 0, 24, 28))
            for name in ("input", "layer_02", "layer_03"):
                head.save(render / (name + ".png"))
            data = export(folder, opts, lambda *_: None)
            with ZipFile(ROOT / data["outputs"]["parts_zip"]) as pack:
                parts = json.loads(pack.read("parts.json"))["layers"]
                self.assertEqual([p["side"] for p in parts], ["L", "R", "", ""])
                merged = Image.new("RGBA", eyes.size)
                for part in parts[:2]:
                    with pack.open(part["file"]) as f:
                        merged.alpha_composite(Image.open(f))
                self.assertEqual(merged.tobytes(), eyes.tobytes())
            self.assertEqual(len(PSDImage.open(ROOT / data["outputs"]["parts_psd"])), 4)
            from A_coreUtils.layers.export import export_parts

            corrected, missing = export_parts(
                folder, ["brows", "body", "face"], {}, [], folder / "revised"
            )
            self.assertEqual(
                [p["name"] for p in reversed(corrected)],
                ["brows01L", "brows01R", "body02", "face03"],
            )
            self.assertEqual(missing, [])
            self.assertNotEqual(corrected[-1]["file"], data["parts"][-1]["file"])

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
