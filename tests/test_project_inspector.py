"""Tests for ProjectInspector ignore rules and manifest detection."""

import tempfile
import unittest
from pathlib import Path

from client.project_inspector import ProjectInspector


class TestProjectInspector(unittest.TestCase):
    def test_detects_python_project_and_respects_ignores(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "pyproject.toml").write_text("[project]\nname='demo'\n", encoding="utf-8")
            (root / "README.md").write_text("# Demo Project\n", encoding="utf-8")
            (root / ".gitignore").write_text("secret.log\nignored_dir/\n", encoding="utf-8")
            (root / "src").mkdir()
            (root / "src" / "app.py").write_text("print('hello')\n", encoding="utf-8")
            (root / "ignored_dir").mkdir()
            (root / "ignored_dir" / "junk.py").write_text("x = 1\n", encoding="utf-8")
            (root / "secret.log").write_text("token=123\n", encoding="utf-8")
            (root / ".env").write_text("API_KEY=nope\n", encoding="utf-8")

            inspector = ProjectInspector(root)
            snap = inspector.inspect()

            self.assertEqual(snap.project_type, "python")
            self.assertIn("pyproject.toml", snap.manifests)
            self.assertIn("src/app.py", snap.files)
            self.assertNotIn("ignored_dir/junk.py", snap.files)
            self.assertNotIn("secret.log", snap.files)
            self.assertNotIn(".env", snap.files)
            self.assertIn("src/", snap.tree)


if __name__ == "__main__":
    unittest.main()
