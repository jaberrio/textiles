#!/usr/bin/env python3
"""Checks when prepare_weights.py reuses or replaces a cached DINOv3 file. Needs no weights or network."""
import http.server
import json
import struct
import tempfile
import threading
import unittest
from pathlib import Path

import prepare_weights as pw

FILE = "model.safetensors"


def safetensors(fill):
    header = json.dumps({"x": {"dtype": "U8", "shape": [64], "data_offsets": [0, 64]}}).encode()
    return struct.pack("<Q", len(header)) + header + bytes([fill]) * 64


class Server(http.server.BaseHTTPRequestHandler):
    files = {"/org/a/resolve/rev1/" + FILE: safetensors(1), "/org/a/resolve/rev2/" + FILE: safetensors(2),
             "/org/b/resolve/rev1/" + FILE: safetensors(3)}
    requests = []

    def do_GET(self):
        self.requests.append(self.path)
        body = self.files.get(self.path)
        self.send_response(200 if body else 404)
        self.send_header("Content-Length", str(len(body or b"")))
        self.end_headers()
        self.wfile.write(body or b"")

    def log_message(self, *args):
        pass


class CacheTest(unittest.TestCase):
    def setUp(self):
        self.server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), Server)
        threading.Thread(target=self.server.serve_forever, args=(0.01,), daemon=True).start()
        self.base = f"http://127.0.0.1:{self.server.server_port}"
        self.tmp = tempfile.TemporaryDirectory()
        self.dst = Path(self.tmp.name) / "dinov3" / FILE
        Server.requests.clear()
        self.fetch("org/a", "rev1")
        self.assertEqual(self.dst.read_bytes(), safetensors(1))
        Server.requests.clear()

    def tearDown(self):
        self.server.shutdown()
        self.server.server_close()
        self.tmp.cleanup()

    def fetch(self, repo, rev):
        pw.download_url(f"{self.base}/{repo}/resolve/{rev}/{FILE}", self.dst,
                        source={"repository": repo, "revision": rev, "file": FILE})

    def test_same_pin_is_reused(self):
        self.fetch("org/a", "rev1")
        self.assertEqual(Server.requests, [])

    def test_changed_revision_is_downloaded(self):
        self.fetch("org/a", "rev2")
        self.assertEqual(self.dst.read_bytes(), safetensors(2))

    def test_changed_repository_is_downloaded(self):
        self.fetch("org/b", "rev1")
        self.assertEqual(self.dst.read_bytes(), safetensors(3))

    def test_damaged_cache_is_downloaded(self):
        for damaged in (b"abc", safetensors(1)[:-1], b"\xff" * 200, struct.pack("<Q", 2) + b"[]"):
            with self.subTest(size=len(damaged)):
                self.dst.write_bytes(damaged)
                self.fetch("org/a", "rev1")
                self.assertEqual(self.dst.read_bytes(), safetensors(1))

    def test_cache_without_record_is_downloaded(self):
        self.dst.with_name(FILE + ".source.json").unlink()
        self.fetch("org/a", "rev1")
        self.assertEqual(len(Server.requests), 1)

    def test_failed_refresh_does_not_relabel_the_old_file(self):
        with self.assertRaises(SystemExit):
            self.fetch("org/a", "missing")
        self.assertEqual(self.dst.read_bytes(), safetensors(1))
        self.fetch("org/a", "rev1")
        self.assertEqual(len(Server.requests), 1)

    def test_offline_rejects_a_changed_pin(self):
        pin = {"repository": "org/a", "revision": "rev1", "file": FILE}
        pw.check_offline_source(self.dst, pin)
        with self.assertRaises(SystemExit):
            pw.check_offline_source(self.dst, {**pin, "revision": "rev2"})


if __name__ == "__main__":
    unittest.main()
