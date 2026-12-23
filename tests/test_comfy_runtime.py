"""An intact archive should repair missing and silently damaged engine files offline."""

import hashlib
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch
from zipfile import ZipFile

from A_coreUtils.manga_studio.model_download import install
from A_coreUtils.manga_studio.model_registry import MANIFEST, inventory


class RuntimeInstallTests(unittest.TestCase):
    def test_repair_from_local_packages(self):
        root = Path(self.enterContext(TemporaryDirectory()))
        key = "comfy_runtime"
        model = MANIFEST[key]
        folder = root / model["directory"]
        folder.mkdir()
        packages = []
        for spec in model["files"]:
            archive = folder / spec["remote"]
            with ZipFile(archive, "w") as bundle:
                if archive.suffix == ".zip":
                    prefix = "ComfyUI-" + model["revision"] + "/"
                    bundle.writestr(prefix + "comfyui_version.py", b"valid")
                    bundle.writestr(prefix + "main.py", b"server")
                else:
                    bundle.writestr(archive.stem + "/kernel.pyd", b"kernel")
            packages.append(
                {
                    **spec,
                    "size": archive.stat().st_size,
                    "sha256": hashlib.sha256(archive.read_bytes()).hexdigest(),
                }
            )
        self.enterContext(patch.dict(model, files=packages))
        self.enterContext(
            patch("requests.get", side_effect=AssertionError("unexpected download"))
        )
        self.assertFalse(inventory(key, root)["ready"])
        install(key, root)
        engine = folder / "engine"
        self.assertFalse((engine / "main.py").exists())
        self.assertTrue(inventory(key, root, deep=True)["verified"])
        version = engine / "comfyui_version.py"
        version.write_bytes(b"wrong")
        self.assertFalse(inventory(key, root, deep=True)["ready"])
        kernel = next(engine.glob("*/kernel.pyd"))
        kernel.unlink()
        self.assertFalse(inventory(key, root)["ready"])
        install(key, root)
        self.assertEqual(version.read_bytes(), b"valid")
        self.assertEqual(kernel.read_bytes(), b"kernel")
        self.assertTrue(inventory(key, root, deep=True)["verified"])
