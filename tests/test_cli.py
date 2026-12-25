"""CLI tests covering review commands, discovery, configuration, and exit codes."""

from __future__ import annotations

import json
import os
import tempfile
import unittest
from pathlib import Path
from unittest.mock import MagicMock, patch

from click.testing import CliRunner

from client.cli import main
from client.config import AgentConfig, WorkerEndpointConfig
from client.orchestrator import Orchestrator
from client.release_discovery import EXPECTED_SLOTS, ReleaseDiscoveryResult
from client.schemas import WorkerHealth


def _orch_for(root: Path) -> Orchestrator:
    with patch.dict(os.environ, {}, clear=True):
        from client.config import load_config

        cfg = load_config(config_path=root / "no-config.yml", project_root=root)
    return Orchestrator(cfg, worker_client=MagicMock())


def _discovery_result(all_ready: bool = True) -> ReleaseDiscoveryResult:
    models = {slot: f"https://{slot}.trycloudflare.com" for slot in EXPECTED_SLOTS}
    if not all_ready:
        models.pop("model_6")
    return ReleaseDiscoveryResult(
        repo="promikailamin/multi_agent",
        tag="models-list",
        models=models,
        ready_count=len(models),
        total_expected=len(EXPECTED_SLOTS),
        all_ready=all_ready,
        missing_slots=[] if all_ready else ["model_6"],
    )


class TestCLIWorkspaceCommands(unittest.TestCase):
    def setUp(self) -> None:
        self.runner = CliRunner()

    def test_start_status_inspect_tree_and_logs(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "app.py").write_text("value = 1\n", encoding="utf-8")

            result = self.runner.invoke(main, ["start", "--root", str(root)])
            self.assertEqual(result.exit_code, 0, result.output)
            self.assertIn("Initialized agent workspace", result.output)

            result = self.runner.invoke(main, ["status", "--root", str(root)])
            self.assertEqual(result.exit_code, 0)
            self.assertIn("No agent sessions found", result.output)

            orch = _orch_for(root)
            session = orch.init_session("demo prompt")
            (session / "tasks.json").write_text(
                json.dumps(
                    [
                        {
                            "task_id": "t1",
                            "state": "READY",
                            "assigned_worker": "developer",
                            "title": "Demo",
                        }
                    ]
                ),
                encoding="utf-8",
            )
            result = self.runner.invoke(main, ["status", "--root", str(root)])
            self.assertEqual(result.exit_code, 0)
            self.assertIn("Latest session", result.output)
            self.assertIn("t1 [READY] (developer): Demo", result.output)
            (session / "tasks.json").unlink()
            result = self.runner.invoke(main, ["status", "--root", str(root)])
            self.assertIn("No tasks recorded yet", result.output)

            result = self.runner.invoke(main, ["inspect", "--root", str(root)])
            self.assertEqual(result.exit_code, 0)
            self.assertIn("Project type:", result.output)
            self.assertIn("Files:", result.output)

            result = self.runner.invoke(main, ["tree", "--root", str(root)])
            self.assertEqual(result.exit_code, 0)
            self.assertIn("app.py", result.output)

            result = self.runner.invoke(main, ["logs", "--root", str(root)])
            self.assertEqual(result.exit_code, 0)
            self.assertIn(session.name, result.output)

    def test_workers_prints_health_and_reported_model(self) -> None:
        cfg = AgentConfig(
            workers={
                "architect": WorkerEndpointConfig(
                    worker_id="architect", url="https://arch.test", model="expected:7b"
                ),
                "worker": WorkerEndpointConfig(worker_id="worker", url="", model="expected:3b"),
            }
        )
        health = [
            WorkerHealth(
                worker_id="architect",
                url="https://arch.test",
                expected_model="expected:7b",
                reported_model="actual:7b",
                status="stale",
                detail="Model mismatch",
            ),
            WorkerHealth(
                worker_id="worker",
                url="",
                expected_model="expected:3b",
                status="unconfigured",
                detail="No URL configured.",
            ),
        ]
        with patch("client.cli.load_config", return_value=cfg), patch(
            "client.cli.WorkerClient"
        ) as client_cls:
            client_cls.return_value.check_all_health.return_value = health
            result = self.runner.invoke(main, ["workers"])
        self.assertEqual(result.exit_code, 0, result.output)
        self.assertIn("architect", result.output)
        self.assertIn("stale", result.output)
        self.assertIn("actual:7b", result.output)
        self.assertIn("(not configured)", result.output)


class TestCLIDiscoverAndRun(unittest.TestCase):
    def setUp(self) -> None:
        self.runner = CliRunner()

    def test_discover_can_save_urls_and_skip_health_check(self) -> None:
        with patch.dict(os.environ, {}, clear=True), patch(
            "client.release_discovery.scan_release_models", return_value=_discovery_result()
        ), patch("client.cli.save_config_value") as save:
            result = self.runner.invoke(
                main,
                ["discover", "--repo", "promikailamin/multi_agent", "--save", "--skip-health-check"],
            )
        self.assertEqual(result.exit_code, 0, result.output)
        self.assertIn("6/6 models listed", result.output)
        self.assertIn("Status: READY", result.output)
        self.assertEqual(save.call_count, 6)
        self.assertIn("Saved 6 worker URL(s)", result.output)

    def test_discover_wait_mode_uses_wait_helper(self) -> None:
        with patch.dict(os.environ, {}, clear=True), patch(
            "client.release_discovery.wait_for_all_models", return_value=_discovery_result()
        ) as wait, patch("client.cli.save_config_value"):
            result = self.runner.invoke(
                main,
                [
                    "discover",
                    "--repo",
                    "promikailamin/multi_agent",
                    "--wait",
                    "--timeout",
                    "12",
                    "--interval",
                    "2",
                    "--save",
                    "--skip-health-check",
                ],
            )
        self.assertEqual(result.exit_code, 0, result.output)
        wait.assert_called_once_with(
            repo="promikailamin/multi_agent",
            tag="models-list",
            token=None,
            timeout_seconds=12.0,
            poll_interval=2.0,
        )

    def test_discover_reports_unhealthy_and_incomplete(self) -> None:
        unhealthy = WorkerHealth(
            worker_id="architect",
            url="https://model_1.trycloudflare.com",
            expected_model="",
            status="offline",
            detail="down",
        )
        with patch.dict(os.environ, {}, clear=True), patch(
            "client.release_discovery.scan_release_models", return_value=_discovery_result()
        ), patch("client.cli.WorkerClient") as client_cls:
            client_cls.return_value.check_health.return_value = unhealthy
            result = self.runner.invoke(main, ["discover", "--repo", "promikailamin/multi_agent"])
        self.assertEqual(result.exit_code, 1)
        self.assertIn("Status: DEGRADED", result.output)
        self.assertIn("architect:offline", result.output)

        with patch.dict(os.environ, {}, clear=True), patch(
            "client.release_discovery.scan_release_models",
            return_value=_discovery_result(all_ready=False),
        ):
            result = self.runner.invoke(main, ["discover", "--repo", "promikailamin/multi_agent"])
        self.assertEqual(result.exit_code, 1)
        self.assertIn("Missing: model_6", result.output)
        self.assertIn("Status: NOT READY", result.output)

    def test_run_exit_codes_and_json_output(self) -> None:
        orch = MagicMock()
        orch.run.return_value = {"status": "completed", "session_dir": "/tmp/s", "tasks": []}
        with patch("client.cli._make_orchestrator", return_value=orch):
            result = self.runner.invoke(main, ["run", "do work", "--root", "/tmp"])
        self.assertEqual(result.exit_code, 0, result.output)
        self.assertIn('"status": "completed"', result.output)

        orch.run.return_value = {"status": "failed", "session_dir": "/tmp/s"}
        with patch("client.cli._make_orchestrator", return_value=orch):
            result = self.runner.invoke(main, ["run", "do work", "--root", "/tmp"])
        self.assertEqual(result.exit_code, 1)


class TestCLIReviewCommands(unittest.TestCase):
    def setUp(self) -> None:
        self.runner = CliRunner()

    def test_diff_only_shows_pending_patch_files(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            orch = _orch_for(root)
            session = orch.init_session("prompt")
            patches = session / "patches"
            (patches / "applied.json").write_text(
                json.dumps({"applied": True, "task_id": "done"}), encoding="utf-8"
            )
            (patches / "pending.json").write_text(
                json.dumps({"applied": False, "task_id": "pending-task"}), encoding="utf-8"
            )
            (patches / "broken.json").write_text("{broken", encoding="utf-8")

            result = self.runner.invoke(main, ["diff", "--root", str(root)])
            self.assertEqual(result.exit_code, 0, result.output)
            self.assertIn("=== pending.json ===", result.output)
            self.assertIn("=== broken.json ===", result.output)
            self.assertNotIn("=== applied.json ===", result.output)

            for name in ("pending.json", "broken.json"):
                (patches / name).unlink()
            result = self.runner.invoke(main, ["diff", "--root", str(root)])
            self.assertIn("No pending staged patches", result.output)

    def test_approve_passes_flags_and_fails_on_errors(self) -> None:
        orch = MagicMock()
        session = Path("/tmp/session-demo")
        orch.get_latest_session_dir.return_value = session
        orch.apply_staged_changes.return_value = {"applied": 1, "rolled_back": False, "errors": []}
        with patch("client.cli._make_orchestrator", return_value=orch):
            result = self.runner.invoke(main, ["approve", "--root", "/tmp", "--allow-delete"])
        self.assertEqual(result.exit_code, 0, result.output)
        orch.apply_staged_changes.assert_called_once_with(session, approve_deletes=True)
        self.assertIn('"applied": 1', result.output)

        orch.apply_staged_changes.return_value = {
            "applied": 0,
            "rolled_back": True,
            "errors": ["Verification command failed"],
        }
        with patch("client.cli._make_orchestrator", return_value=orch):
            result = self.runner.invoke(main, ["approve", "--root", "/tmp"])
        self.assertEqual(result.exit_code, 1)
        self.assertIn("Verification command failed", result.output)

        orch.get_latest_session_dir.return_value = None
        with patch("client.cli._make_orchestrator", return_value=orch):
            result = self.runner.invoke(main, ["approve", "--root", "/tmp"])
        self.assertEqual(result.exit_code, 0)
        self.assertIn("No sessions found", result.output)

    def test_reject_removes_pending_but_keeps_applied_patches(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            orch = _orch_for(root)
            session = orch.init_session("prompt")
            patches = session / "patches"
            applied = patches / "applied.json"
            pending = patches / "pending.json"
            broken = patches / "broken.json"
            applied.write_text(json.dumps({"applied": True}), encoding="utf-8")
            pending.write_text(json.dumps({"applied": False}), encoding="utf-8")
            broken.write_text("{broken", encoding="utf-8")

            result = self.runner.invoke(main, ["reject", "--root", str(root)])
            self.assertEqual(result.exit_code, 0, result.output)
            self.assertIn("Rejected and removed 2 staged patch file(s)", result.output)
            self.assertIn("Kept 1 already-applied patch file(s)", result.output)
            self.assertTrue(applied.exists())
            self.assertFalse(pending.exists())
            self.assertFalse(broken.exists())

    def test_rollback_reports_success_and_missing_snapshot(self) -> None:
        orch = MagicMock()
        session = Path("/tmp/session-demo")
        orch.get_latest_session_dir.return_value = session
        orch.rollback_session.return_value = True
        with patch("client.cli._make_orchestrator", return_value=orch):
            result = self.runner.invoke(main, ["rollback", "--root", "/tmp"])
        self.assertEqual(result.exit_code, 0)
        self.assertIn("Rolled back session session-demo", result.output)

        orch.rollback_session.return_value = False
        with patch("client.cli._make_orchestrator", return_value=orch):
            result = self.runner.invoke(main, ["rollback", "--root", "/tmp"])
        self.assertIn("No rollback snapshot found", result.output)

        orch.get_latest_session_dir.return_value = None
        with patch("client.cli._make_orchestrator", return_value=orch):
            result = self.runner.invoke(main, ["rollback", "--root", "/tmp"])
        self.assertIn("No sessions found", result.output)


class TestCLIConfig(unittest.TestCase):
    def setUp(self) -> None:
        self.runner = CliRunner()

    def test_config_show_redacts_token_presence(self) -> None:
        cfg = AgentConfig(
            workers={
                "architect": WorkerEndpointConfig(
                    worker_id="architect",
                    url="https://arch.test",
                    model="qwen2.5-coder:7b-instruct-q4_K_M",
                    token="super-secret-token",
                ),
                "developer": WorkerEndpointConfig(
                    worker_id="developer", url="", model="qwen2.5-coder:7b-instruct-q4_K_M"
                ),
            }
        )
        with tempfile.TemporaryDirectory() as tmp, patch(
            "client.cli.load_config", return_value=cfg
        ), patch("client.cli.DEFAULT_CONFIG_PATH", Path(tmp) / "config.yml"):
            result = self.runner.invoke(main, ["config", "show"])
        self.assertEqual(result.exit_code, 0, result.output)
        self.assertIn("token=set", result.output)
        self.assertIn("token=missing", result.output)
        self.assertNotIn("super-secret-token", result.output)

    def test_config_set_reports_success_and_validation_error(self) -> None:
        with patch("client.cli.save_config_value", return_value=Path("/tmp/config.yml")) as save:
            result = self.runner.invoke(
                main, ["config", "set", "architect_url", "https://arch.test"]
            )
        self.assertEqual(result.exit_code, 0, result.output)
        save.assert_called_once_with("architect_url", "https://arch.test")
        self.assertIn("Updated architect_url", result.output)

        with patch("client.cli.save_config_value", side_effect=ValueError("Refusing to write secrets")):
            result = self.runner.invoke(main, ["config", "set", "architect_token", "secret"])
        self.assertEqual(result.exit_code, 1)
        self.assertIn("Refusing to write secrets", result.output)


if __name__ == "__main__":
    unittest.main()
