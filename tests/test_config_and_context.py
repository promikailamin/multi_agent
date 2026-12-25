"""Tests for configuration loading, .env support, context assembly, and approvals."""

import os
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from client.approvals import ApprovalManager
from client.config import (
    DEFAULT_WORKERS,
    load_config,
    save_config_value,
)
from client.context_builder import ContextBuilder, estimate_tokens
from client.file_operations import FileOperations
from client.logging_config import redact_sensitive_text
from client.schemas import ProjectSnapshot


class TestConfigLoading(unittest.TestCase):
    def test_project_dotenv_is_loaded_without_overriding_process_environment(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / ".env").write_text(
                "\n".join(
                    [
                        "# comment",
                        "ARCHITECT_URL=https://from-dotenv.trycloudflare.com/",
                        'DEVELOPER_URL="https://developer.trycloudflare.com/"',
                        "export REVIEWER_URL='https://reviewer.trycloudflare.com/' # trailing comment",
                        "TESTER_URL=https://tester.trycloudflare.com/ # inline comment",
                        "WORKER_URL=https://worker.trycloudflare.com/",
                        "DEBUGGER_URL=https://debugger.trycloudflare.com/",
                        "IGNORED_LINE_WITHOUT_EQUALS",
                        "BAD-KEY=ignored",
                    ]
                )
                + "\n",
                encoding="utf-8",
            )
            env = {"ARCHITECT_URL": "https://from-process.trycloudflare.com"}
            with patch.dict(os.environ, env, clear=True):
                cfg = load_config(config_path=root / "missing.yml", project_root=root)

                self.assertEqual(cfg.workers["architect"].url, "https://from-process.trycloudflare.com")
                self.assertEqual(cfg.workers["developer"].url, "https://developer.trycloudflare.com")
                self.assertEqual(cfg.workers["reviewer"].url, "https://reviewer.trycloudflare.com")
                self.assertEqual(cfg.workers["tester"].url, "https://tester.trycloudflare.com")
                self.assertEqual(cfg.workers["worker"].url, "https://worker.trycloudflare.com")
                self.assertEqual(cfg.workers["debugger"].url, "https://debugger.trycloudflare.com")

    def test_env_url_expansion(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            env = {
                "ARCHITECT_URL": "https://${TUNNEL_HOST}/",
                "TUNNEL_HOST": "tunnel.example.test",
            }
            with patch.dict(os.environ, env, clear=True):
                cfg = load_config(config_path=root / "missing.yml", project_root=root)
                self.assertEqual(cfg.workers["architect"].url, "https://tunnel.example.test")

    def test_unresolved_url_placeholder_is_cleared(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            with patch.dict(os.environ, {}, clear=True):
                save_config_value("architect_url", "${MISSING_URL}", config_path=root / "config.yml")
                cfg = load_config(config_path=root / "config.yml", project_root=root)
                self.assertEqual(cfg.workers["architect"].url, "")

    def test_user_yaml_overrides_defaults_and_nested_values(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            cfg_path = root / "config.yml"
            save_config_value("orchestrator.apply_mode", "auto", config_path=cfg_path)
            save_config_value("orchestrator.max_parallel_tasks", "3", config_path=cfg_path)
            save_config_value("orchestrator.require_approval_for_overwrite", "no", config_path=cfg_path)
            save_config_value("commands.timeout_seconds", "30", config_path=cfg_path)
            save_config_value("project.protected_paths", "ignored-not-a-list", config_path=cfg_path)
            save_config_value("architect_url", "https://architect.example.test///", config_path=cfg_path)
            save_config_value("workers.developer.model", "custom-model", config_path=cfg_path)
            with patch.dict(os.environ, {}, clear=True):
                cfg = load_config(config_path=cfg_path, project_root=root)
            self.assertEqual(cfg.apply_mode, "auto")
            self.assertEqual(cfg.max_parallel_tasks, 3)
            self.assertFalse(cfg.require_approval_for_overwrite)
            self.assertEqual(cfg.command_timeout_seconds, 30)
            self.assertEqual(cfg.workers["architect"].url, "https://architect.example.test")
            self.assertEqual(cfg.workers["developer"].model, "custom-model")

    def test_save_config_rejects_secrets_and_unknown_worker_urls(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            cfg_path = Path(tmp) / "config.yml"
            for key in (
                "architect_token",
                "workers.developer.password",
                "openai_api_key",
                "service.auth",
                "nope_url",
            ):
                with self.subTest(key=key), self.assertRaises(ValueError):
                    save_config_value(key, "value", config_path=cfg_path)
            self.assertFalse(cfg_path.exists())

    def test_default_worker_models_and_paths_are_loaded_from_safety_yaml(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            with patch.dict(os.environ, {}, clear=True):
                cfg = load_config(config_path=root / "missing.yml", project_root=root)
            self.assertEqual(set(cfg.workers), set(DEFAULT_WORKERS))
            self.assertEqual(
                cfg.workers["architect"].model, "qwen2.5-coder:7b-instruct-q4_K_M"
            )
            self.assertEqual(cfg.workers["developer"].model, "qwen2.5-coder:7b-instruct-q4_K_M")
            for role in ("debugger", "worker", "reviewer", "tester"):
                self.assertEqual(cfg.workers[role].model, "qwen2.5-coder:3b-instruct-q4_K_M")
            self.assertIn(".git/", cfg.protected_paths)
            self.assertIn(".github/", cfg.default_exclusions)
            self.assertEqual(cfg.max_file_bytes, 200_000)
            self.assertFalse(cfg.require_approval_for_shell)
            self.assertFalse(cfg.enforce_allowlist)
            self.assertEqual(cfg.apply_mode, "review")


class TestContextBuilder(unittest.TestCase):
    def _snapshot(self, root: Path) -> ProjectSnapshot:
        files = ["README.md", "src/app.py", ".env", "secret.bin"]
        (root / "README.md").write_text("# Demo\n" * 50, encoding="utf-8")
        (root / "src").mkdir()
        (root / "src" / "app.py").write_text("value = 1\n" * 20, encoding="utf-8")
        (root / ".env").write_text("TOKEN=hidden\n", encoding="utf-8")
        (root / "secret.bin").write_bytes(b"\x00\x01\x02")
        return ProjectSnapshot(
            root=str(root),
            project_type="python",
            git_commit="abc1234",
            git_status=" M src/app.py",
            manifests=["pyproject.toml"],
            files=files,
            readme_summary=(root / "README.md").read_text(encoding="utf-8")[:500],
            tree="demo/\n  README.md\n  src/\n    app.py\n",
        )

    def test_builds_context_skips_protected_missing_and_binary_files(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            snapshot = self._snapshot(root)
            builder = ContextBuilder(FileOperations(root), max_context_tokens=24_000)
            ctx = builder.build_context(
                snapshot,
                requested_files=["./src/app.py", ".env", "secret.bin", "missing.py", "../escape.py"],
                extra_summary="Retry after failed checks.",
            )
            self.assertEqual([f["path"] for f in ctx["relevant_files"]], ["src/app.py"])
            self.assertIn("Retry after failed checks.", ctx["project_summary"])
            self.assertIn("Git commit: abc1234", ctx["project_summary"])
            self.assertIn("Manifests: pyproject.toml", ctx["project_summary"])
            self.assertEqual(ctx["git_commit"], "abc1234")

    def test_context_respects_token_budget_and_truncates(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            snapshot = self._snapshot(root)
            builder = ContextBuilder(FileOperations(root), max_context_tokens=80)
            ctx = builder.build_context(snapshot, requested_files=["src/app.py"])
            self.assertGreater(len(ctx["directory_tree"]), 0)
            files = ctx["relevant_files"]
            if files:
                self.assertIn("content", files[0])
                self.assertLessEqual(len(files[0]["content"]), 400)
            self.assertEqual(estimate_tokens("abcd"), 1)
            self.assertEqual(estimate_tokens("a" * 40), 10)

    def test_context_budget_can_drop_large_file_completely(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            snapshot = self._snapshot(root)
            builder = ContextBuilder(FileOperations(root), max_context_tokens=1)
            ctx = builder.build_context(snapshot, requested_files=["src/app.py"])
            self.assertEqual(ctx["relevant_files"], [])


class TestApprovalAndRedaction(unittest.TestCase):
    def test_approval_manager_auto_and_custom_prompter(self) -> None:
        self.assertTrue(ApprovalManager(auto_approve=True).request_approval("delete file", "a.py"))
        prompts = []

        def prompter(message: str) -> bool:
            prompts.append(message)
            return False

        mgr = ApprovalManager(prompter=prompter)
        self.assertFalse(mgr.request_approval("shell command", "rm -rf /tmp/x"))
        self.assertIn("shell command", prompts[0])
        self.assertIn("rm -rf", prompts[0])

    def test_default_prompt_handles_eof(self) -> None:
        with patch("builtins.input", side_effect=EOFError):
            self.assertFalse(ApprovalManager().request_approval("apply changes"))
        with patch("builtins.input", return_value="YES"):
            self.assertTrue(ApprovalManager().request_approval("apply changes"))

    def test_redact_sensitive_text_variants(self) -> None:
        token = "github_pat_" + "b" * 30
        text = (
            "Authorization: Bearer abc.def-123 "
            f"token={token} PASSWORD: hunter2 API_KEY='xyz' "
            "ghp_" + "c" * 30
        )
        redacted = redact_sensitive_text(text)
        for secret in ("abc.def-123", token, "hunter2", "xyz", "c" * 30):
            self.assertNotIn(secret, redacted)
        self.assertGreaterEqual(redacted.count("[REDACTED]"), 5)


if __name__ == "__main__":
    unittest.main()
