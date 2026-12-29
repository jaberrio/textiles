"""Check the default package, or list unreferenced exports with --audit-kernels."""
from collections import Counter
import hashlib
import json
from pathlib import Path
import re
import subprocess
import sys
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[1]
EXPECTED_LLM_SHA256 = "64ad4e4f6966cef6a9f590826586a7710da95b331a61899878587f5e3873bfa1"


def unreferenced_exports():
    """Find candidates. External callers and constructed names need review."""
    repo = ROOT.parents[2]
    graph = ROOT / "program/llm.loom"
    text = graph.read_text(encoding="utf-8")
    declaration = re.compile(r'^kernel\.def (?:target\(@\w+\) )?export\("(\w+)"\) @\1\(', re.M | re.ASCII)
    exports = Counter(declaration.findall(text))
    words = re.compile(r"\b\w+\b", re.ASCII)
    refs = Counter(m[0] for m in words.finditer(text) if m[0] in exports)
    # Each definition contains its export name and its symbol.
    candidates = {name for name, count in exports.items() if count == 1 and refs[name] == 2}
    text_extensions = {".in", ".jinja", ".json", ".loom", ".md", ".patch", ".py", ".sh", ".toml", ".yaml", ".yml"}
    for directory in (ROOT, repo / "tools", repo / "docs", repo / ".github"):
        for path in directory.rglob("*"):
            if not candidates:
                return candidates
            if path != graph and path.suffix in text_extensions and path.is_file():
                candidates.difference_update(m[0] for m in words.finditer(path.read_text(encoding="utf-8")))
    return candidates


class PackageTests(unittest.TestCase):
    def test_default_package(self):
        from loom.model import ModelCard

        with tempfile.TemporaryDirectory() as tmp:
            dest = Path(tmp) / "nemochonk"
            args = [sys.executable, "-B", ROOT / "variants/export.py", dest]
            subprocess.run(args, check=True)
            card = (dest / "model.json").read_text()
            selection = ModelCard.parse(card).select(preset="chat")
            parsed = json.loads(card)
            self.assertEqual(parsed["model"]["id"], "Quat3rnion/nemochonk")
            exec_cfg = parsed["presets"]["chat"]["execution"]
            self.assertEqual(exec_cfg["rows"], 8)
            self.assertEqual(exec_cfg["max_sessions"], 16)
            self.assertEqual(exec_cfg["context_capacity"], 1048576)
            self.assertEqual(exec_cfg["prefill_capacity"], 8192)
            self.assertEqual(exec_cfg["draft_depth"], 7)
            self.assertEqual(exec_cfg["prefix_cache_capacity"], 2)
            self.assertEqual(exec_cfg["session_cache_capacity"], 0)
            weights = [p for p in selection.files if p.startswith("parameter/")]
            self.assertEqual(weights.count("parameter/vision.safetensors"), 1)
            self.assertEqual(len(weights), 32)  # 31 text shards and Pixtral
            self.assertNotIn("parameter/ppw2.safetensors", weights)
            for p in selection.files:
                if p not in weights:
                    self.assertTrue((dest / p).is_file(), p)
            self.assertFalse((dest / "parameter").exists())
            for name in ("ATTENTION-LICENSE", "ATTENTION-CREDITS.md"):
                self.assertTrue((dest / name).is_file())
            for name in ("tokenizer.json", "tokenizer_config.json", "chat_template.jinja"):
                self.assertTrue((dest / "tekken" / name).is_file())
            program = (dest / "program/llm.loom").read_bytes().replace(b"\r\n", b"\n")
            self.assertEqual(hashlib.sha256(program).hexdigest(), EXPECTED_LLM_SHA256)

    def test_refuse_overwrite(self):
        with tempfile.TemporaryDirectory() as tmp:
            dest = Path(tmp) / "out"
            args = [sys.executable, "-B", ROOT / "variants/export.py", dest]
            dest.mkdir()
            self.assertNotEqual(subprocess.run(args, capture_output=True).returncode, 0)
            self.assertEqual(list(dest.iterdir()), [])


if __name__ == "__main__":
    if sys.argv[1:] == ["--audit-kernels"]:
        for name in sorted(unreferenced_exports()):
            print(name)
    else:
        unittest.main()
