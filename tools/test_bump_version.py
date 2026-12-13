"""Run with python tools/test_bump_version.py against tiny release fixtures."""

from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import bump_version as bump


class ReleaseTests(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        root = Path(tmp.name)
        self.notes = root / "CHANGELOG.md"
        self.manifest = root / "engine/Cargo.toml"
        self.lock = root / "Cargo.lock"
        self.manifest.parent.mkdir()
        self.manifest.write_bytes(b'[package]\r\nname = "engine"\r\nversion = "0.1.0" # generated\r\n')
        self.other = b'[[package]]\nname = "example"\nversion = "0.1.0"\n'
        self.lock.write_bytes(b'[[package]]\nname = "engine"\nversion = "0.1.0"\n\n' + self.other)
        self.base = "## 0.999 (old)\n"
        self.notes.write_text(self.base)
        patches = patch.multiple(bump, ROOT=root, CHANGELOG=self.notes, base_text=lambda _: self.base)
        patches.start()
        self.addCleanup(patches.stop)

    def test_rollover_and_renumber_only_touch_engine(self):
        bump.add(["First"])
        bump.check("main")
        self.assertIn(b' "1.0.0" # generated\r\n', self.manifest.read_bytes())
        self.base = "## 1.008 (base)\n"
        self.notes.write_text("## 1.008 (ours)\n" + self.base)
        bump.renumber("main")
        bump.check("main")
        self.assertIn(b' "1.9.0" # generated\r\n', self.manifest.read_bytes())
        self.assertEqual(self.lock.read_bytes(),
                         b'[[package]]\nname = "engine"\nversion = "1.9.0"\n\n' + self.other)

    def test_check_rejects_drift_without_repair(self):
        bump.add(["First"])
        for path in (self.manifest, self.lock):
            original = path.read_bytes()
            drift = original.replace(b'1.0.0', b'0.1.0')
            path.write_bytes(drift)
            with self.assertRaisesRegex(SystemExit, path.name):
                bump.check("main")
            self.assertEqual(path.read_bytes(), drift)
            path.write_bytes(original)

    def test_missing_package_aborts_before_any_write(self):
        self.lock.write_bytes(self.other)
        before = self.manifest.read_bytes()
        with self.assertRaisesRegex(SystemExit, "Cargo.lock"):
            bump.add(["First"])
        self.assertEqual(self.manifest.read_bytes(), before)
        self.assertEqual(self.notes.read_text(), self.base)


if __name__ == "__main__":
    unittest.main()
