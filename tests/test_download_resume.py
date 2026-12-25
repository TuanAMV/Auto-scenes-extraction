"""Exercise real HTTP disconnects, Range negotiation and SHA-256 before publication."""

import hashlib
import threading
import unittest
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from tempfile import TemporaryDirectory

from A_coreUtils.manga_studio.model_download import DownloadError, fetch

PAYLOAD = bytes(range(251)) * 4096
SPEC = {"size": len(PAYLOAD), "sha256": hashlib.sha256(PAYLOAD).hexdigest()}


class Mirror(BaseHTTPRequestHandler):
    def log_message(self, *args):
        pass

    def do_GET(self):
        requested = self.headers.get("Range")
        self.server.events.append((self.path, requested))
        offset = int(requested[6:-1]) if requested else 0
        if self.path == "/reject" and requested:
            self.send_error(416)
            return
        if self.path == "/ignore":
            offset = 0
        self.send_response(206 if offset else 200)
        if offset:
            start = offset + (self.path == "/wrong")
            self.send_header("Content-Range", f"bytes {start}-{len(PAYLOAD)-1}/{len(PAYLOAD)}")
        self.send_header("Content-Length", str(len(PAYLOAD)-offset))
        self.end_headers()
        data = PAYLOAD[offset:]
        if self.path == "/break":
            data = data[:262144]
        if self.path == "/corrupt":
            data = b"!" + data[1:]
        try:
            self.wfile.write(data)
        except ConnectionError:
            pass


class ResumeTests(unittest.TestCase):
    def setUp(self):
        self.dest = Path(self.enterContext(TemporaryDirectory())) / "item.bin"
        self.part = self.dest.with_name(f"item.bin.{SPEC['sha256'][:16]}.part")
        server = self.enterContext(ThreadingHTTPServer(("127.0.0.1", 0), Mirror))
        self.events = server.events = []
        self.url = "http://127.0.0.1:" + str(server.server_port)
        threading.Thread(target=server.serve_forever, args=(0.02,), daemon=True).start()
        self.addCleanup(server.shutdown)

    def test_disconnection_followed_by_new_download_task(self):
        with self.assertRaises(DownloadError):
            fetch(self.dest, SPEC, [self.url + "/break"])
        self.assertFalse(self.dest.exists())
        saved = self.part.stat().st_size
        self.assertGreater(saved, 0)
        self.assertEqual(self.part.read_bytes(), PAYLOAD[:saved])
        fetch(self.dest, SPEC, [self.url + "/resume"])
        self.assertEqual(self.events[-1], ("/resume", f"bytes={saved}-"))
        self.assertFalse(self.part.exists())
        self.assertEqual(self.dest.read_bytes(), PAYLOAD)

    def test_use_range_mirror_before_restarting(self):
        self.part.write_bytes(PAYLOAD[:333333])
        fetch(self.dest, SPEC, [self.url + "/ignore", self.url + "/resume"])
        self.assertEqual(self.events[-1], ("/resume", "bytes=333333-"))
        self.assertEqual(self.dest.read_bytes(), PAYLOAD)

    def test_server_without_range_can_still_finish(self):
        for endpoint in ("/reject", "/ignore"):
            with self.subTest(endpoint=endpoint):
                self.dest.unlink(missing_ok=True)
                self.part.write_bytes(PAYLOAD[:54321])
                fetch(self.dest, SPEC, [self.url + endpoint])
                self.assertEqual(self.dest.read_bytes(), PAYLOAD)
                self.assertFalse(self.part.exists())

    def test_bad_range_and_bad_digest_never_publish(self):
        self.dest.write_bytes(b"existing")
        self.part.write_bytes(PAYLOAD[:77777])
        with self.assertRaises(DownloadError):
            fetch(self.dest, SPEC, [self.url + "/wrong"])
        self.assertEqual(self.part.read_bytes(), PAYLOAD[:77777])
        with self.assertRaisesRegex(DownloadError, "SHA-256"):
            fetch(self.dest, SPEC, [self.url + "/corrupt"])
        self.assertFalse(self.part.exists())
        self.assertEqual(self.dest.read_bytes(), b"existing")
