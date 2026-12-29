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
        self.notes.write_text("## 0.999 (old)\n")
        root_patch = patch.object(bump, "ROOT", root)
        root_patch.start()
        self.addCleanup(root_patch.stop)

    def test_a_release_only_touches_engine(self):
        bump.release("## 1.009 (new)\n## 1.008 (old)\n")
        bump.release(self.notes.read_text(), check_only=True)
        self.assertIn(b' "1.9.0" # generated\r\n', self.manifest.read_bytes())
        self.assertEqual(self.lock.read_bytes(),
                         b'[[package]]\nname = "engine"\nversion = "1.9.0"\n\n' + self.other)

    def test_a_branchs_own_entry_has_no_version_yet(self):
        self.assertEqual(bump.newest("## next\n\n- Mine.\n\n## 0.630 (old)\n"), 630)

    def test_check_rejects_drift_without_repair(self):
        for path in (self.manifest, self.lock):
            bump.release("## 1.000 (new)\n")
            drift = path.read_bytes().replace(b'1.0.0', b'0.1.0')
            path.write_bytes(drift)
            with self.assertRaisesRegex(SystemExit, path.name):
                bump.release(self.notes.read_text(), check_only=True)
            self.assertEqual(path.read_bytes(), drift)

    def test_missing_package_aborts_before_any_write(self):
        self.lock.write_bytes(self.other)
        before = self.manifest.read_bytes()
        with self.assertRaisesRegex(SystemExit, "Cargo.lock"):
            bump.release("## 1.000 (new)\n")
        self.assertEqual(self.manifest.read_bytes(), before)
        self.assertEqual(self.notes.read_text(), "## 0.999 (old)\n")


if __name__ == "__main__":
    unittest.main()
