"""ASE Lite offline install, verification and dependency selection."""

import hashlib
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch
from zipfile import ZipFile

from A_coreUtils.model_check_app import create_app
from A_coreUtils.runtime_wheels import receipt_hash

from A_coreUtils import runtime
from A_coreUtils.manga_studio.model_registry import MANIFEST


class LiteTests(unittest.TestCase):
    def setUp(self):
        self.folder = Path(self.enterContext(TemporaryDirectory()))
        self.models = self.folder / "models"
        self.marker = self.folder / "python/ase-lite.txt"
        self.marker.parent.mkdir()
        self.enterContext(
            patch("requests.get", side_effect=AssertionError("unexpected network"))
        )

    def test_full_install_is_not_modified(self):
        client = create_app(self.models).test_client()
        rows = client.get("/api/models").get_json()["models"]
        self.assertEqual({m["key"] for m in rows}, set(MANIFEST))
        res = client.post("/api/task", json={"action": "install", "keys": ["py_core"]})
        self.assertEqual(res.status_code, 400)
        with self.assertRaises(RuntimeError):
            runtime.repair("py_core", self.models, lambda *_: None)

    def test_select_only_needed_components(self):
        self.marker.touch()
        client = create_app(self.models).test_client()
        with patch(
            "A_coreUtils.model_check_app.ModelTasks.start", return_value={}
        ) as start:
            res = client.post(
                "/api/task", json={"action": "install", "keys": ["ming_layer", "qwen"]}
            )
            self.assertEqual(res.status_code, 202)
            self.assertEqual(
                start.call_args.args[1],
                [
                    "py_core",
                    "py_gpu",
                    "py_image",
                    "comfy_runtime",
                    "ming_layer",
                    "qwen",
                ],
            )
        self.assertIn("clip_query", runtime.expand(["clip"]))
        self.assertIn("ffmpeg", runtime.expand(["py_video"]))
        with patch.object(runtime, "MODELS", self.models):
            self.assertIn(MANIFEST["ffmpeg"]["label"], runtime.missing_for("py_video"))

    def test_repair_damaged_files_offline(self):
        self.marker.touch()
        wheel = self.models / ".downloads/python/demo.whl"
        wheel.parent.mkdir(parents=True)
        with ZipFile(wheel, "w") as archive:
            archive.writestr("example/main.py", b"valid")
        with ZipFile(wheel) as archive:
            spec = {
                "filename": wheel.name,
                "urls": [],
                "size": wheel.stat().st_size,
                "sha256": hashlib.sha256(wheel.read_bytes()).hexdigest(),
                "receipt": receipt_hash(archive),
            }
        self.enterContext(
            patch.dict(runtime.GROUPS, demo={"files": [spec], "label": "test"})
        )
        self.assertTrue(
            runtime.repair("demo", self.models, lambda *_: None)["verified"]
        )
        target = self.marker.parent / "Lib/ase/example/main.py"
        target.write_bytes(b"wrong")
        self.assertTrue(runtime.inventory("demo", self.models)["ready"])
        self.assertFalse(runtime.inventory("demo", self.models, deep=True)["ready"])
        runtime.repair("demo", self.models, lambda *_: None)
        self.assertEqual(target.read_bytes(), b"valid")
        target.unlink()
        wheel.write_bytes(b"broken")
        with self.assertRaisesRegex(RuntimeError, "下载失败"):
            runtime.repair("demo", self.models, lambda *_: None)
        self.assertFalse(target.exists())

    def test_invalid_wheel_path(self):
        with ZipFile(self.folder / "invalid.whl", "w") as archive:
            archive.writestr("../outside.py", b"bad")
            with self.assertRaises(ValueError):
                receipt_hash(archive)
