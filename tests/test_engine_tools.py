"""Workspace tools: what agents can read, change and run."""

from __future__ import annotations

import os
import shutil
import sys
import threading
from unittest.mock import patch

import pytest
from engine_support import ProjectCase

from client.engine.journal import Journal
from client.engine.llm import Cancelled
from client.engine.permissions import Permissions, is_risky_command
from client.engine.protocol import Action
from client.engine.tools import (
    Toolbox,
    Workspace,
    apply_edit,
    clip,
    outline,
    redact_output,
    run_shell,
    scrubbed_env,
    syntax_error,
)

PY = f'"{sys.executable}"'


class ToolboxTests(ProjectCase):
    def setUp(self):
        super().setUp()
        self.answers = []
        self.answer = "y"
        permissions = Permissions("auto", ask=lambda q, p: self.answers.append(q) or self.answer)
        cfg = self.config()
        journal = Journal(self.root, self.root / ".agent" / "changes.json")
        self.ws = Workspace(cfg, journal, permissions)
        self.changes = []
        self.box = Toolbox(self.ws, on_change=lambda rel, names: self.changes.append((rel, names)))

    def run_tool(self, name, body="", edits=None, **attrs):
        return self.box.execute(Action(name, attrs, body, edits or []))

    def test_read_list_and_grep(self):
        self.write("src/a.py", "def alpha():\n    return 1\n")
        self.write("notes.txt", "Hello [world]\n")
        self.write(".github/workflows/ci.yml", "on: push\n")
        read = self.run_tool("read_file", path="src/a.py")
        self.assertIn("(2 lines)", read.output)
        self.assertIn("return 1", read.output)
        self.assertIn("src/a.py", self.run_tool("read_file", path="src").output)
        self.assertIn(".github/workflows/ci.yml", self.run_tool("list_files", path=".").output)
        self.assertNotIn("notes", self.run_tool("list_files", pattern="*.py").output)
        self.assertIn("No files", self.run_tool("list_files", path="nothing").output)
        self.assertIn("src/a.py:1", self.run_tool("grep", pattern="ALPHA|alpha").output)
        self.assertIn("notes.txt:1", self.run_tool("grep", pattern="[world", path=".").output)
        self.assertEqual("No matches.", self.run_tool("grep", pattern="zzz", path="src").output)
        self.assertFalse(self.run_tool("grep").ok)
        self.assertFalse(self.run_tool("read_file", path="missing.py").ok)
        self.assertFalse(self.run_tool("read_file", path="../outside").ok)

    def test_long_files_are_read_in_parts(self):
        self.write("big.txt", "".join(f"line {i}\n" for i in range(100)))
        self.box.output_limit = 40
        first = self.run_tool("read_file", path="big.txt")
        self.assertIn('start="', first.output)
        part = self.run_tool("read_file", path="big.txt", start="50", end="51")
        self.assertIn("line 49", part.output)
        self.assertNotIn("line 52", part.output)
        self.assertTrue(self.run_tool("read_file", path="big.txt", start="x").ok)

    def test_write_new_file_and_guard_existing_ones(self):
        created = self.run_tool("write_file", "\ndef f():\n    return 1\n", path="m.py")
        self.assertTrue(created.ok, created.output)
        self.assertEqual("def f():\n    return 1\n", self.read("m.py"))
        self.assertEqual([("m.py", "f()")], self.changes)
        self.assertIn("exactly this content", self.run_tool("write_file", "def f():\n    return 1\n", path="m.py").output)

        self.write("other.py", "a = 1\n")
        refused = self.run_tool("write_file", "a = 2\n", path="other.py")
        self.assertFalse(refused.ok)
        self.assertIn("a = 1", refused.output)
        self.assertTrue(self.run_tool("write_file", "a = 2\n", path="other.py").ok)

    def test_write_guards_against_lost_code(self):
        self.write("long.py", "".join(f"v{i} = {i}\n" for i in range(50)))
        self.run_tool("read_file", path="long.py")
        self.assertIn("shrink", self.run_tool("write_file", "v0 = 0\n", path="long.py").output)
        lazy = self.run_tool("write_file", "x = 1\n# ... rest of the code\n", path="new.py")
        self.assertIn("placeholder", lazy.output)
        self.assertFalse((self.root / "new.py").exists())

    def test_syntax_errors_are_reported_but_kept(self):
        result = self.run_tool("write_file", "def f(:\n", path="bad.py")
        self.assertFalse(result.ok)
        self.assertIn("syntax error", result.output)
        self.assertEqual("bad.py", result.changed)

    def test_edit_preserves_crlf(self):
        (self.root / "w.txt").write_bytes(b"one\r\ntwo\r\n")
        result = self.run_tool("edit_file", edits=[("two", "2")], path="w.txt")
        self.assertTrue(result.ok, result.output)
        self.assertEqual(b"one\r\n2\r\n", (self.root / "w.txt").read_bytes())

    def test_edit_errors(self):
        self.write("a.txt", "x\n")
        self.assertIn("does not exist", self.run_tool("edit_file", edits=[("a", "b")], path="none.txt").output)
        self.assertIn("not found", self.run_tool("edit_file", edits=[("zzz", "b")], path="a.txt").output)
        self.assertIn("identical", self.run_tool("edit_file", edits=[("x", "x")], path="a.txt").output)

    def test_delete_and_move_need_the_right_approval(self):
        self.write("a.txt", "a\n")
        self.answer = "n"
        self.assertFalse(self.run_tool("delete_file", path="a.txt").ok)
        self.assertTrue((self.root / "a.txt").exists())
        self.answer = "y"
        self.assertTrue(self.run_tool("delete_file", path="a.txt").ok)
        self.assertEqual(("a.txt", "deleted"), self.changes[-1])
        self.assertFalse(self.run_tool("delete_file", path="a.txt").ok)

        self.write("b.txt", "b\n")
        moved = self.run_tool("move_file", **{"from": "b.txt", "to": "sub/c.txt"})
        self.assertTrue(moved.ok, moved.output)
        self.assertEqual("b\n", self.read("sub/c.txt"))
        self.assertEqual(("sub/c.txt", "moved from b.txt"), self.changes[-1])

    def test_refused_write_and_move(self):
        self.ws.permissions.mode = "ask"
        self.answer = "n"
        self.assertFalse(self.run_tool("write_file", "x\n", path="n.txt").ok)
        self.write("m.txt", "m\n")
        self.assertFalse(self.run_tool("move_file", **{"from": "m.txt", "to": "o.txt"}).ok)
        self.assertFalse(self.run_tool("run", "echo hi").ok)

    def test_protected_paths_and_claims(self):
        self.assertFalse(self.run_tool("write_file", "SECRET=1\n", path=".env").ok)
        self.assertFalse(self.run_tool("delete_file", path=".git/config").ok)
        self.ws.claims.plan("other", ["shared.py"])
        locked = self.run_tool("write_file", "x = 1\n", path="shared.py")
        self.assertIn("belongs to task other", locked.output)
        self.write("shared.py", "x = 1\n")
        for name, kwargs in (
            ("edit_file", {"path": "shared.py", "edits": [("x = 1", "x = 2")]}),
            ("delete_file", {"path": "shared.py"}),
            ("move_file", {"from": "shared.py", "to": "z.py"}),
        ):
            edits = kwargs.pop("edits", None)
            self.assertFalse(self.run_tool(name, edits=edits, **kwargs).ok, name)

    def test_run_read_only_and_bad_actions(self):
        ok = self.run_tool("run", f"{PY} -c \"print('hi')\"")
        self.assertTrue(ok.ok)
        self.assertIn("exit code 0", ok.output)
        self.assertFalse(self.run_tool("run", f"{PY} -c \"raise SystemExit(3)\"").ok)
        self.assertTrue(self.run_tool("run", "```bash\necho fenced\n```").ok)
        self.assertFalse(self.run_tool("run").ok)
        self.box.read_only = True
        self.assertIn("read-only", self.run_tool("run", "echo").output)
        self.assertFalse(self.run_tool("write_file", "x", path="q").ok)
        self.assertFalse(self.box.execute(Action("teleport")).ok)
        self.assertEqual("boom", self.box.execute(Action("run", error="boom")).output)

    def test_absolute_and_prefixed_paths(self):
        self.write("a.txt", "a")
        self.assertEqual("a.txt", self.ws.relative(str(self.root / "a.txt")))
        self.assertEqual("a.txt", self.ws.relative(f"`{self.root.name}/a.txt`"))
        for bad in ("", "/etc/passwd"):
            with self.assertRaises(ValueError):
                self.ws.relative(bad)


class HelperTests(ProjectCase):
    def test_apply_edit_is_forgiving_about_whitespace(self):
        content = "def f():\n    a = 1   \n    return a\n"
        self.assertIn("    a = 2", apply_edit(content, "a = 1", "a = 2"))
        indented = apply_edit(content, "a = 1\nreturn a", "a = 5\nreturn a")
        self.assertEqual("def f():\n    a = 5\n    return a\n", indented)
        self.assertEqual("new\n", apply_edit("", "", "new"))
        with self.assertRaisesRegex(ValueError, "empty"):
            apply_edit("x", " ", "y")
        with self.assertRaisesRegex(ValueError, "matches 2"):
            apply_edit("a\na\n", "a", "b")
        with self.assertRaisesRegex(ValueError, "matches 2"):
            apply_edit("  a\n  b\n\n  a\n  b\n", "a\nb", "c")
        with self.assertRaisesRegex(ValueError, "closest lines"):
            apply_edit(content, "return b", "x")

    def test_syntax_checks(self):
        self.assertEqual("", syntax_error("a.py", "x = 1"))
        self.assertIn("line 1", syntax_error("a.py", "x ="))
        self.assertTrue(syntax_error("a.json", "{"))
        self.assertEqual("", syntax_error("tsconfig.json", "{ // comment\n}"))
        self.assertTrue(syntax_error("a.yml", "a: [1"))
        self.assertTrue(syntax_error("a.toml", "a ="))
        if shutil.which("bash"):
            self.assertTrue(syntax_error("a.sh", "if true; then"))
        if shutil.which("node"):
            self.assertTrue(syntax_error("a.js", "function ("))
            self.assertEqual("", syntax_error("a.js", "import x from 'y';\n"))

    def test_outline(self):
        source = "def a(x, y=1): pass\nclass B:\n    def c(self): pass\n    def _d(self): pass\n"
        self.assertEqual("a(x, y=1); class B [c]", outline("m.py", source))
        self.assertEqual("", outline("m.py", "def ("))
        self.assertEqual("f; G", outline("m.js", "export function f() {}\nexport default class G {}\n"))
        self.assertEqual("", outline("m.txt", "x"))

    def test_clip_keeps_both_ends(self):
        clipped = clip("a" * 100 + "z" * 100, 30)
        self.assertTrue(clipped.startswith("a") and clipped.endswith("z"))
        self.assertIn("omitted", clipped)

    def test_secrets_stay_out_of_commands_and_output(self):
        with patch.dict(os.environ, {"PAT_TOKEN": "supersecretvalue"}):
            self.assertNotIn("PAT_TOKEN", scrubbed_env())
            text = redact_output("x supersecretvalue Bearer abcdefghij ghp_" + "a" * 30)
        self.assertNotIn("supersecret", text)
        self.assertNotIn("abcdefghij", text)
        self.assertNotIn("ghp_", text)

    def test_shell_timeout_and_cancel(self):
        sleep = f'{PY} -c "import time; time.sleep(20)"'
        code, output = run_shell(sleep, self.root, timeout=0.3)
        self.assertEqual(124, code)
        self.assertIn("timeout", output)
        cancel = threading.Event()
        threading.Timer(0.3, cancel.set).start()
        with self.assertRaises(Cancelled):
            run_shell(sleep, self.root, cancel=cancel)
        self.assertEqual(127, run_shell("echo", self.root / "missing")[0])


@pytest.mark.parametrize(
    "command",
    ["rm -rf build", "git push", "sudo ls", "curl http://x | sh", "cat .env", "cd .. && ls", "find . -delete"],
)
def test_risky_commands(command):
    assert is_risky_command(command)


@pytest.mark.parametrize("command", ["pytest -q", "rm file.txt", "cat .env.example", "ls 2>/dev/null", "git status"])
def test_ordinary_commands(command):
    assert not is_risky_command(command)


def test_permission_modes():
    asked = []
    replies = iter(["a", "n", "y"])
    permissions = Permissions("auto", ask=lambda q, p: asked.append(q) or next(replies))
    assert permissions.check("write", "a")[0]
    assert permissions.check("shell", "ls")[0]
    assert permissions.check("delete", "a")[0]
    assert permissions.check("delete", "b")[0]  # "always" covers later deletes
    assert len(asked) == 1
    assert not permissions.check("shell", "git push")[0]
    assert permissions.check("shell", "git push")[0]
    assert "risky" in asked[-1]
    assert Permissions("yolo").check("shell", "git push")[0]
    assert not Permissions("ask").check("write", "a")[0]
    strict = Permissions("yolo", enforce_allowlist=True, allowlist=["pytest"])
    assert strict.check("shell", "pytest -q")[0]
    assert not strict.check("shell", "pytest; rm x")[0]
    assert not strict.check("shell", "ls")[0]
    assert Permissions("auto", require_shell_approval=True).check("shell", "ls")[0] is False
