"""A curled cowlick and a loose bang can occupy the same Ming plate."""

import unittest

from PIL import Image, ImageDraw, ImageOps

from A_coreUtils.layers.parts import separate


def strands():
    plate = Image.new("RGBA", (150, 160))
    ink = ImageDraw.Draw(plate)
    ink.line([(72, 54), (59, 42), (62, 22), (78, 8), (99, 18), (100, 42)],
             "white", width=7, joint="curve")
    ink.line([(107, 49), (91, 61), (90, 82), (102, 108), (125, 136)],
             "white", width=7, joint="curve")
    ink.point((71, 55), (4, 9, 30, 30))
    ink.point((108, 51), (20, 18, 8, 49))
    return plate


class AhogeParts(unittest.TestCase):
    def test_overlapping_boxes_keep_both_tips_and_soft_edges(self):
        for plate in (strands(), ImageOps.mirror(strands())):
            parts = list(separate([("ahoge", plate), ("fringe", plate)]))
            self.assertEqual([p["id"] for p, _ in parts],
                             ["ahoge01", "fringe01", "fringe02"])
            (_, upper), (_, lower), _ = parts
            self.assertLess(upper.getchannel("A").getbbox()[3], 60)
            self.assertGreater(lower.getchannel("A").getbbox()[1], 44)
            self.assertEqual(Image.alpha_composite(lower, upper).tobytes(), plate.tobytes())

    def test_connected_curl_and_small_specks_stay_together(self):
        plate = strands()
        ImageDraw.Draw(plate).line([(100, 42), (107, 49)], "white", width=5)
        self.assertEqual(len(list(separate([("ahoge", plate)]))), 1)
        plate = plate.crop((0, 0, 150, 45))
        ink = ImageDraw.Draw(plate)
        ink.point((60, 44), "white")
        self.assertEqual(len(list(separate([("ahoge", plate)]))), 1)
