"""The source may guide inference but must never repaint the model's output."""

import sys
import unittest
from contextlib import nullcontext
from types import SimpleNamespace
from unittest.mock import Mock, patch

from PIL import Image

from A_coreUtils.image_workflows import graph_nodes, runner


class MangaColorOutputTests(unittest.TestCase):
    def setUp(self):
        # Stub the ComfyUI boundary so these checks require no model or GPU.
        sampling = SimpleNamespace(
            QwenSampler=Mock(), with_lora=Mock(), opaque=lambda im: im.convert("RGB")
        )
        torch = Mock(no_grad=nullcontext)
        torch.cuda.max_memory_allocated.return_value = 0
        self.enterContext(
            patch.dict(
                sys.modules,
                {"A_coreUtils.image_workflows.sampling": sampling, "torch": torch},
            )
        )
        self.options = {
            "speed": "turbo8",
            "edge": 640,
            "seed": 42,
            "steps": 8,
            "prompt": "",
            "negative": "",
        }
        self.palette = Image.new("RGB", (64, 64), "tan")
        self.sampler = Mock(stages=[])

    def test_model_line_is_not_replaced_or_doubled(self):
        source = Image.new("RGB", (128, 128), "white")
        source.paste("black", (48, 8, 50, 100))
        frame = Image.new("RGB", source.size, "peachpuff")
        frame.paste("black", (42, 8, 44, 100))
        self.sampler.draw.return_value = frame
        result = runner.generative(
            source, self.options, self.palette, "color", {}, self.sampler
        )
        self.assertEqual(result.tobytes(), frame.tobytes())

    def test_graph_preserves_size_and_alpha_without_source_ink(self):
        source = Image.new("RGBA", (187, 123), "black")
        source.putpixel((8, 16), (0, 0, 0, 57))
        self.sampler.draw.return_value = Image.new("RGB", (96, 64), "coral")
        runtime = Mock()
        runtime.model.return_value = self.sampler
        result = graph_nodes.colorize(
            runtime, {"image": source, "reference": self.palette}, self.options
        )["image"]
        self.assertEqual(result.size, source.size)
        self.assertEqual(
            result.getchannel("A").tobytes(), source.getchannel("A").tobytes()
        )
        self.assertEqual(
            result.convert("RGB").getcolors(), [(187 * 123, (255, 127, 80))]
        )
