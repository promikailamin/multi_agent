"""Tests for PatchManager unified diff validation and application."""

import tempfile
import unittest
from pathlib import Path

from client.file_operations import FileOperations
from client.patch_manager import PatchError, PatchManager


class TestPatchManager(unittest.TestCase):
    def test_valid_patch_applies_cleanly(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            target = root / "hello.py"
            target.write_text("def greet():\n    return 'hi'\n", encoding="utf-8")

            ops = FileOperations(root)
            pm = PatchManager(ops)
            diff = (
                "--- a/hello.py\n"
                "+++ b/hello.py\n"
                "@@ -1,2 +1,2 @@\n"
                " def greet():\n"
                "-    return 'hi'\n"
                "+    return 'hello world'\n"
            )
            updated = pm.apply_patch("hello.py", diff, owned_files=["hello.py"])
            self.assertIn("hello world", updated)
            self.assertEqual(target.read_text(encoding="utf-8"), updated)

    def test_rejects_unowned_file_and_stale_commit(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "a.py").write_text("x = 1\n", encoding="utf-8")
            ops = FileOperations(root)
            pm = PatchManager(ops)
            diff = "@@ -1,1 +1,1 @@\n-x = 1\n+x = 2\n"

            ok, reason = pm.validate_patch("a.py", diff, owned_files=["b.py"])
            self.assertFalse(ok)
            self.assertIn("owned_files", reason)

            ok, reason = pm.validate_patch(
                "a.py", diff, base_commit="old123", current_commit="new456"
            )
            self.assertFalse(ok)
            self.assertIn("stale", reason)

    def test_rejects_context_mismatch(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "a.py").write_text("x = 999\n", encoding="utf-8")
            ops = FileOperations(root)
            pm = PatchManager(ops)
            diff = "@@ -1,1 +1,1 @@\n-x = 1\n+x = 2\n"
            with self.assertRaises(PatchError):
                pm.apply_patch("a.py", diff)


if __name__ == "__main__":
    unittest.main()
