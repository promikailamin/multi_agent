"""Tests for FileOperations path confinement, delete approval, and rollback."""

import tempfile
import unittest
from pathlib import Path

from client.file_operations import FileOperations, PathSafetyError


class TestFileOperations(unittest.TestCase):
    def test_rejects_traversal_and_protected_paths(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            ops = FileOperations(Path(tmp))
            with self.assertRaises(PathSafetyError):
                ops.resolve_safe_path("../outside.txt")
            with self.assertRaises(PathSafetyError):
                ops.resolve_safe_path("/etc/passwd")
            with self.assertRaises(PathSafetyError):
                ops.resolve_safe_path(".git/config")
            with self.assertRaises(PathSafetyError):
                ops.resolve_safe_path(".env")

    def test_create_edit_move_delete_and_rollback(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            ops = FileOperations(root)

            ops.create_file("src/mod.py", "a = 1\n")
            snap = ops.snapshot_files(["src/mod.py", "src/new.py"])

            ops.edit_file("src/mod.py", "a = 2\n", expected_original="a = 1\n")
            ops.create_file("src/new.py", "b = 3\n")
            self.assertEqual(ops.read_file("src/mod.py"), "a = 2\n")

            ops.restore_snapshot(snap)
            self.assertEqual(ops.read_file("src/mod.py"), "a = 1\n")
            self.assertFalse((root / "src" / "new.py").exists())

            ops.move_file("src/mod.py", "src/renamed.py")
            with self.assertRaises(PermissionError):
                ops.delete_file("src/renamed.py", approved=False)
            ops.delete_file("src/renamed.py", approved=True)
            self.assertFalse((root / "src" / "renamed.py").exists())


if __name__ == "__main__":
    unittest.main()
