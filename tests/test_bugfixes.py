"""Regression tests verifying all 27 deep-audit bug fixes."""

import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from fastapi.testclient import TestClient

from client.command_runner import CommandRunner
from client.config import load_config, save_config_value
from client.logging_config import configure_logging, redact_sensitive_text
from client.orchestrator import Orchestrator
from client.patch_manager import PatchError, apply_hunks_to_text, parse_unified_diff
from client.project_inspector import _matches_ignore
from client.release_discovery import scan_release_models, wait_for_all_models
from client.schemas import PlannedTask, TaskState, WorkerResponse
from client.task_queue import TaskQueue
from server import worker_api
from server.github_release import GitHubReleaseError
from server.tunnel import redact_secrets


class TestAllBugFixes(unittest.TestCase):
    def test_worker_api_size_limit_returns_413_json(self) -> None:
        client = TestClient(worker_api.app)
        oversized = "x" * (worker_api.MAX_REQUEST_BYTES + 10)
        resp = client.post("/v1/validate", content=oversized, headers={"Content-Type": "application/json"})
        self.assertEqual(resp.status_code, 413)

    def test_extract_json_object_handles_trailing_braces(self) -> None:
        raw = 'Here is output:\n{"worker_id": "dev", "task_id": "t1", "status": "completed", "summary": "ok"} note: {extra}'
        obj = worker_api._extract_json_object(raw)
        self.assertEqual(obj["summary"], "ok")

    def test_worker_api_health_503_when_degraded(self) -> None:
        async def _fake_health():
            return {"reachable": True, "model_loaded": False, "available_models": []}

        with patch.object(worker_api._ollama, "health", side_effect=_fake_health):
            client = TestClient(worker_api.app)
            resp = client.get("/health")
            self.assertEqual(resp.status_code, 503)
            self.assertEqual(resp.json()["status"], "degraded")

    def test_config_bool_false_string_and_nested_dotted_keys(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            cfg_path = Path(tmp) / "config.yml"
            save_config_value("orchestrator.require_approval_for_delete", "false", config_path=cfg_path)
            save_config_value("commands.timeout_seconds", "45", config_path=cfg_path)
            cfg = load_config(config_path=cfg_path, project_root=Path(tmp))
            self.assertFalse(cfg.require_approval_for_delete)
            self.assertEqual(cfg.command_timeout_seconds, 45)
            with self.assertRaises(ValueError):
                save_config_value("service.api_key", "nope", config_path=cfg_path)

    def test_command_runner_blocks_newline_and_redirect_in_allowlist_mode(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            runner = CommandRunner(
                Path(tmp),
                allowlist=["python -m unittest"],
                enforce_allowlist=True,
                require_approval=False,
            )
            self.assertFalse(runner.is_allowed("python -m unittest\necho pwned"))
            self.assertFalse(runner.is_allowed("python -m unittest > out.txt"))

    def test_patch_manager_validates_hunk_counts_and_preserves_crlf(self) -> None:
        with self.assertRaises(PatchError):
            bad_hunks = parse_unified_diff("@@ -1,3 +1,1 @@\n-a\n+b\n")
            apply_hunks_to_text("a\n", bad_hunks)

        with self.assertRaises(PatchError):
            hunks = parse_unified_diff("@@ -0,0 +1,1 @@\n+x\n")
            apply_hunks_to_text("existing\n", hunks)

        hunks = parse_unified_diff("@@ -1,1 +1,1 @@\n-a\n+b\n")
        self.assertEqual(apply_hunks_to_text("a\r\n", hunks), "b\r\n")

    def test_gitignore_root_anchor_and_negation(self) -> None:
        patterns = ["/build/", "*.log", "!keep.log"]
        self.assertTrue(_matches_ignore("build", is_dir=True, patterns=patterns))
        self.assertFalse(_matches_ignore("src/build", is_dir=True, patterns=patterns))
        self.assertTrue(_matches_ignore("debug.log", is_dir=False, patterns=patterns))
        self.assertFalse(_matches_ignore("keep.log", is_dir=False, patterns=patterns))

    def test_task_queue_exclusive_empty_owned_and_mark_blocked(self) -> None:
        t1 = PlannedTask(task_id="t1", title="No files 1", description="d", owned_files=[])
        t2 = PlannedTask(task_id="t2", title="No files 2", description="d", owned_files=[])
        q = TaskQueue([t1, t2])
        ready = q.get_ready_tasks(max_parallel=2)
        self.assertEqual([t.task_id for t in ready], ["t1"])

        t3 = PlannedTask(task_id="t3", title="Cyclic", description="d", depends_on=["missing"])
        q2 = TaskQueue([t3])
        blocked = q2.mark_blocked_tasks("missing dep")
        self.assertEqual(blocked, ["t3"])
        self.assertEqual(q2.get("t3").state, TaskState.BLOCKED)

    def test_orchestrator_enforces_ownership_on_create_edit_delete(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            cfg = load_config(project_root=root)
            orch = Orchestrator(cfg)
            sdir = orch.init_session("test")
            task = PlannedTask(task_id="t1", title="Scoped", description="d", owned_files=["allowed.py"])
            resp = WorkerResponse(
                worker_id="worker",
                task_id="t1",
                status="completed",
                files_to_create=[{"path": "other.py", "content": "x = 1"}],
                files_to_edit=[{"path": "other.py", "content": "x = 2"}],
                files_to_delete=["other.py"],
            )
            staged = orch.stage_response_changes(sdir, task, resp, None)
            self.assertEqual(len(staged["errors"]), 3)
            self.assertEqual(staged["files_to_create"], [])
            self.assertEqual(staged["files_to_edit"], [])
            self.assertEqual(staged["files_to_delete"], [])

    def test_orchestrator_preserves_original_rollback_snapshot_and_rolls_back_on_error(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "a.py").write_text("orig\n", encoding="utf-8")
            cfg = load_config(project_root=root)
            orch = Orchestrator(cfg)
            sdir = orch.init_session("test")
            (sdir / "patches" / "t1.json").write_text(
                json.dumps({
                    "patches": [],
                    "files_to_create": [{"path": "new.py", "content": "hello\n"}],
                    "files_to_edit": [{"path": "missing.py", "content": "boom\n"}],
                    "files_to_delete": [],
                }),
                encoding="utf-8",
            )
            outcome = orch.apply_staged_changes(sdir)
            self.assertTrue(outcome["rolled_back"])
            self.assertFalse((root / "new.py").exists())

    def test_secret_redaction_and_logging_handler_preservation(self) -> None:
        gh_tok = "ghp_" + "A" * 30
        self.assertEqual(redact_secrets(f"token is {gh_tok}"), "token is [REDACTED]")
        self.assertEqual(redact_sensitive_text(f"leak {gh_tok}"), "leak [REDACTED]")

        with tempfile.TemporaryDirectory() as tmp:
            lf = Path(tmp) / "agent.log"
            logger1 = configure_logging(log_file=lf, reset=True)
            count_before = len(logger1.handlers)
            logger2 = configure_logging()
            self.assertEqual(len(logger2.handlers), count_before)

    def test_release_discovery_tolerates_transient_error_and_validates_urls(self) -> None:
        with patch("client.release_discovery.fetch_release_models", return_value={"model_1": "https://"}):
            res = scan_release_models("owner/repo")
            self.assertEqual(res.ready_count, 0)

        calls = {"n": 0}
        def _flaky(*args, **kwargs):
            calls["n"] += 1
            if calls["n"] == 1:
                raise GitHubReleaseError("502 Bad Gateway")
            return {f"model_{i}": f"https://m{i}.trycloudflare.com" for i in range(1, 7)}

        with patch("client.release_discovery.fetch_release_models", side_effect=_flaky), patch(
            "client.release_discovery.time.sleep", return_value=None
        ):
            res = wait_for_all_models("owner/repo", timeout_seconds=5, poll_interval=0)
            self.assertTrue(res.all_ready)
            self.assertEqual(calls["n"], 2)


if __name__ == "__main__":
    unittest.main()
