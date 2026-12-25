"""Tests for file safety, unified-diff application, and task queue scheduling."""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

from client.file_operations import FileOperations, PathSafetyError, normalize_rel_path
from client.patch_manager import PatchError, PatchManager, apply_hunks_to_text, parse_unified_diff
from client.schemas import PlannedTask, TaskState
from client.task_queue import TaskQueue, TaskQueueError


class TestFileOperationsExtra(unittest.TestCase):
    def test_normalize_rel_path_preserves_hidden_directories(self) -> None:
        self.assertEqual(normalize_rel_path("./.github/workflows/ci.yml"), ".github/workflows/ci.yml")
        self.assertEqual(normalize_rel_path(".\\src\\app.py"), "src/app.py")
        self.assertEqual(normalize_rel_path(".env"), ".env")

    def test_read_rejects_protected_missing_directory_large_and_binary(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            ops = FileOperations(root, max_file_bytes=4)
            (root / ".env").write_text("SECRET=1\n", encoding="utf-8")
            (root / "big.txt").write_text("12345", encoding="utf-8")
            (root / "binary.bin").write_bytes(b"a\x00b")
            (root / "dir").mkdir()

            with self.assertRaisesRegex(PathSafetyError, "protected"):
                ops.read_file(".env")
            with self.assertRaises(FileNotFoundError):
                ops.read_file("missing.txt")
            with self.assertRaises(FileNotFoundError):
                ops.read_file("dir")
            with self.assertRaisesRegex(PathSafetyError, "size limit"):
                ops.read_file("big.txt")
            with self.assertRaisesRegex(PathSafetyError, "Binary"):
                ops.read_file("binary.bin")
            (root / "ok.txt").write_text("1234", encoding="utf-8")
            self.assertEqual(ops.read_file("ok.txt"), "1234")

    def test_create_edit_and_overwrite_semantics(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            ops = FileOperations(root)
            target = ops.create_file("src/a.txt", "one\n")
            self.assertEqual(target, root / "src" / "a.txt")
            with self.assertRaises(FileExistsError):
                ops.create_file("src/a.txt", "two\n")
            ops.create_file("src/a.txt", "two\n", overwrite=True)
            self.assertEqual(ops.read_file("src/a.txt"), "two\n")

            (root / "dir").mkdir()
            with self.assertRaises(IsADirectoryError):
                ops.create_file("dir", "x", overwrite=True)

            ops.edit_file("src/a.txt", "three\n")
            self.assertEqual(ops.read_file("src/a.txt"), "three\n")
            with self.assertRaises(ValueError):
                ops.edit_file("src/a.txt", "four\n", expected_original="stale\n")
            with self.assertRaises(FileNotFoundError):
                ops.edit_file("missing.txt", "x")
            ops.create_file("binary.bin", "x")
            (root / "binary.bin").write_bytes(b"\x00\x01")
            with self.assertRaisesRegex(PathSafetyError, "binary"):
                ops.edit_file("binary.bin", "y")

    def test_symlink_escape_is_rejected_and_internal_symlink_allowed(self) -> None:
        with tempfile.TemporaryDirectory() as tmp, tempfile.TemporaryDirectory() as outside_tmp:
            root = Path(tmp)
            outside = Path(outside_tmp) / "secret.txt"
            outside.write_text("secret\n", encoding="utf-8")
            (root / "inside.txt").write_text("inside\n", encoding="utf-8")
            (root / "escape-link").symlink_to(outside)
            (root / "inside-link").symlink_to(root / "inside.txt")
            ops = FileOperations(root)

            with self.assertRaisesRegex(PathSafetyError, "escapes project root"):
                ops.resolve_safe_path("escape-link")
            self.assertEqual(ops.resolve_safe_path("inside-link"), (root / "inside.txt").resolve())
            with self.assertRaisesRegex(PathSafetyError, "Null byte|Invalid path"):
                ops.resolve_safe_path("bad\x00name")

    def test_move_and_delete_errors_and_backup(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            ops = FileOperations(root)
            ops.create_file("a.txt", "a\n")
            ops.create_file("b.txt", "b\n")
            ops.create_file("dir/c.txt", "c\n")
            with self.assertRaises(FileNotFoundError):
                ops.move_file("missing.txt", "x.txt")
            with self.assertRaises(IsADirectoryError):
                ops.move_file("dir", "newdir")
            with self.assertRaises(FileExistsError):
                ops.move_file("a.txt", "b.txt")
            moved = ops.move_file("a.txt", "nested/a-moved.txt")
            self.assertEqual(moved, root / "nested" / "a-moved.txt")
            self.assertFalse((root / "a.txt").exists())

            with self.assertRaises(PermissionError):
                ops.delete_file("b.txt")
            with self.assertRaises(FileNotFoundError):
                ops.delete_file("missing.txt", approved=True)
            backup_dir = root / "backup"
            ops.delete_file("b.txt", approved=True, backup_dir=backup_dir)
            self.assertFalse((root / "b.txt").exists())
            self.assertEqual((backup_dir / "b.txt").read_text(encoding="utf-8"), "b\n")

    def test_snapshot_and_restore_round_trip(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            ops = FileOperations(root)
            ops.create_file("existing.txt", "orig\n")
            ops.create_file("binary.bin", "x")
            (root / "binary.bin").write_bytes(b"\x00\x01")
            (root / ".env").write_text("SECRET=1\n", encoding="utf-8")
            (root / "dir").mkdir()

            snapshot = ops.snapshot_files(["existing.txt", "created.txt", "binary.bin", ".env", "dir"])
            self.assertEqual(
                snapshot,
                {
                    "existing.txt": "orig\n",
                    "created.txt": None,
                    "binary.bin": None,
                    "dir": None,
                },
            )
            ops.edit_file("existing.txt", "changed\n")
            ops.create_file("created.txt", "new\n")
            ops.restore_snapshot(snapshot)
            self.assertEqual(ops.read_file("existing.txt"), "orig\n")
            self.assertFalse((root / "created.txt").exists())

            with self.assertRaises(IsADirectoryError):
                ops.restore_snapshot({"dir": "content"})
            # Snapshot entries with None only unlink files, never directories.
            ops.restore_snapshot({"dir": None})
            self.assertTrue((root / "dir").is_dir())


class TestPatchManagerExtra(unittest.TestCase):
    def test_apply_empty_file_creation_all_lines_deletion_and_no_trailing_newline(self) -> None:
        create = parse_unified_diff("@@ -0,0 +1,2 @@\n+a\n+b\n")
        self.assertEqual(apply_hunks_to_text("", create), "a\nb\n")

        delete_all = parse_unified_diff("@@ -1,2 +0,0 @@\n-a\n-b\n")
        self.assertEqual(apply_hunks_to_text("a\nb\n", delete_all), "")

        no_trailing = parse_unified_diff("@@ -1 +1 @@\n-a\n+b\n")
        self.assertEqual(apply_hunks_to_text("a", no_trailing), "b")

        insertion_at_end = parse_unified_diff("@@ -2,0 +3,1 @@\n+c\n")
        self.assertEqual(apply_hunks_to_text("a\nb\n", insertion_at_end), "a\nb\nc\n")

    def test_malformed_hunks_raise_patch_error(self) -> None:
        with self.assertRaisesRegex(PatchError, "no valid diff hunks"):
            apply_hunks_to_text("a\n", parse_unified_diff("not a diff"))

        wrong_new_count = parse_unified_diff("@@ -1,1 +1,3 @@\n-a\n+b\n")
        with self.assertRaisesRegex(PatchError, "new line count mismatch"):
            apply_hunks_to_text("a\n", wrong_new_count)

        zero_start_nonempty = parse_unified_diff("@@ -0,0 +1,1 @@\n+x\n")
        with self.assertRaisesRegex(PatchError, "old_start=0"):
            apply_hunks_to_text("a\n", zero_start_nonempty)

        beyond_eof = parse_unified_diff("@@ -5,1 +5,1 @@\n-a\n+b\n")
        with self.assertRaisesRegex(PatchError, "exceeds file length"):
            apply_hunks_to_text("a\n", beyond_eof)

        overlapping = parse_unified_diff(
            "@@ -1,1 +1,1 @@\n-a\n+b\n@@ -1,1 +1,1 @@\n-a\n+c\n"
        )
        with self.assertRaisesRegex(PatchError, "Overlapping hunks"):
            apply_hunks_to_text("a\n", overlapping)

        deletion_mismatch = parse_unified_diff("@@ -1,1 +1,1 @@\n-x\n+b\n")
        with self.assertRaisesRegex(PatchError, "Deletion mismatch"):
            apply_hunks_to_text("a\n", deletion_mismatch)

    def test_validate_rejects_protected_binary_directory_and_unowned(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / ".env").write_text("SECRET=1\n", encoding="utf-8")
            (root / "binary.bin").write_bytes(b"\x00\x01")
            (root / "dir").mkdir()
            (root / ".github").mkdir()
            (root / ".github" / "ci.yml").write_text("name: CI\n", encoding="utf-8")
            pm = PatchManager(FileOperations(root))

            ok, reason = pm.validate_patch(".env", "@@ -1,1 +1,1 @@\n-SECRET=1\n+SECRET=2\n")
            self.assertFalse(ok)
            self.assertIn("protected", reason)
            ok, reason = pm.validate_patch("binary.bin", "@@ -0,0 +1,1 @@\n+x\n")
            self.assertFalse(ok)
            self.assertIn("binary", reason.lower())
            ok, reason = pm.validate_patch("dir", "@@ -0,0 +1,1 @@\n+x\n")
            self.assertFalse(ok)
            self.assertIn("directory", reason)
            ok, reason = pm.validate_patch(
                ".github/ci.yml",
                "@@ -1,1 +1,1 @@\n-name: CI\n+name: CI2\n",
                owned_files=["./.github/ci.yml"],
            )
            self.assertTrue(ok, reason)

            ok, reason = pm.validate_patch(
                ".github/ci.yml",
                "@@ -1,1 +1,1 @@\n-name: CI\n+name: CI2\n",
                owned_files=["github/ci.yml"],
            )
            self.assertFalse(ok)
            self.assertIn("owned_files", reason)

    def test_apply_patch_creates_new_file_and_raises_on_invalid(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            pm = PatchManager(FileOperations(root))
            updated = pm.apply_patch("new/module.py", "@@ -0,0 +1,2 @@\n+x = 1\n+y = 2\n")
            self.assertEqual(updated, "x = 1\ny = 2\n")
            self.assertEqual((root / "new" / "module.py").read_text(encoding="utf-8"), updated)
            with self.assertRaisesRegex(PatchError, "mismatch"):
                pm.apply_patch("new/module.py", "@@ -1,1 +1,1 @@\n-x = 99\n+z = 3\n")


class TestTaskQueueExtra(unittest.TestCase):
    def test_duplicate_unknown_and_invalid_transitions(self) -> None:
        task = PlannedTask(task_id="t1", title="T", description="d", owned_files=["a.py"])
        queue = TaskQueue([task])
        with self.assertRaisesRegex(TaskQueueError, "Duplicate"):
            queue.add_task(PlannedTask(task_id="t1", title="T2", description="d"))
        with self.assertRaisesRegex(TaskQueueError, "Unknown"):
            queue.get("missing")
        with self.assertRaisesRegex(TaskQueueError, "Invalid state transition"):
            queue.transition("t1", TaskState.MERGED)
        queue.transition("t1", TaskState.READY)
        self.assertTrue(queue.has_incomplete())
        queue.mark_blocked_tasks("stop")
        self.assertEqual(task.state, TaskState.BLOCKED)
        self.assertEqual(task.last_error, "stop")
        self.assertFalse(queue.has_incomplete())

    def test_detect_conflicts_handles_windows_and_hidden_paths(self) -> None:
        queue = TaskQueue()
        a = PlannedTask(task_id="a", title="A", description="d", owned_files=[".github/ci.yml", "src\\a.py"])
        b = PlannedTask(task_id="b", title="B", description="d", owned_files=["github/ci.yml", "src/a.py"])
        c = PlannedTask(task_id="c", title="C", description="d", owned_files=[".github/ci.yml", "other.py"])
        conflicts = queue.detect_ownership_conflicts([a, b, c])
        self.assertEqual(len(conflicts), 2)
        self.assertTrue(any("src/a.py" in item and "a" in item and "b" in item for item in conflicts))
        self.assertTrue(any(".github/ci.yml" in item and "a" in item and "c" in item for item in conflicts))

    def test_running_task_excludes_conflicting_files_and_empty_ownership_is_exclusive(self) -> None:
        t1 = PlannedTask(task_id="t1", title="One", description="d", owned_files=["a.py"])
        t2 = PlannedTask(task_id="t2", title="Two", description="d", owned_files=["a.py"])
        t3 = PlannedTask(task_id="t3", title="Three", description="d", owned_files=["b.py"])
        queue = TaskQueue([t1, t2, t3])
        ready = queue.get_ready_tasks(max_parallel=0)
        self.assertEqual([t.task_id for t in ready], ["t1"])
        queue.transition("t1", TaskState.RUNNING)
        ready = queue.get_ready_tasks(max_parallel=2)
        self.assertEqual([t.task_id for t in ready], ["t3"])

        exclusive = PlannedTask(task_id="e1", title="Exclusive", description="d", owned_files=[])
        other = PlannedTask(task_id="e2", title="Other", description="d", owned_files=["z.py"])
        q2 = TaskQueue([exclusive, other])
        self.assertEqual([t.task_id for t in q2.get_ready_tasks()], ["e1"])
        q2.transition("e1", TaskState.RUNNING)
        self.assertEqual(q2.get_ready_tasks(), [])
        q2.transition("e1", TaskState.PROPOSED)
        q2.transition("e1", TaskState.VALIDATING)
        q2.transition("e1", TaskState.ACCEPTED)
        q2.transition("e1", TaskState.MERGED)
        self.assertEqual([t.task_id for t in q2.get_ready_tasks()], ["e2"])

    def test_dependencies_missing_depends_and_cycle_blocked(self) -> None:
        t1 = PlannedTask(task_id="t1", title="Cycle A", description="d", depends_on=["t2"], owned_files=["a.py"])
        t2 = PlannedTask(task_id="t2", title="Cycle B", description="d", depends_on=["t1"], owned_files=["b.py"])
        t3 = PlannedTask(task_id="t3", title="Missing", description="d", depends_on=["nope"], owned_files=["c.py"])
        queue = TaskQueue([t1, t2, t3])
        self.assertEqual(queue.get_ready_tasks(), [])
        blocked = queue.mark_blocked_tasks("cycle")
        self.assertEqual(blocked, ["t1", "t2", "t3"])
        self.assertTrue(all(t.state == TaskState.BLOCKED for t in queue.all_tasks()))


if __name__ == "__main__":
    unittest.main()
