"""Tests for Orchestrator, TaskQueue, CommandRunner, and tunnel URL parsing."""

import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import MagicMock

from client.command_runner import CommandRunner
from client.config import load_config
from client.orchestrator import Orchestrator
from client.schemas import PlannedTask, TaskState, WorkerHealth, WorkerResponse
from client.task_queue import TaskQueue
from server.tunnel import parse_tunnel_url, redact_secrets


class TestOrchestratorAndQueue(unittest.TestCase):
    def test_task_queue_respects_dependencies_and_file_ownership(self) -> None:
        t1 = PlannedTask(task_id="t1", title="First", description="d", owned_files=["a.py"])
        t2 = PlannedTask(task_id="t2", title="Conflict", description="d", owned_files=["a.py"])
        t3 = PlannedTask(task_id="t3", title="Independent", description="d", owned_files=["b.py"])
        t4 = PlannedTask(task_id="t4", title="Dependent", description="d", depends_on=["t1"], owned_files=["c.py"])

        q = TaskQueue([t1, t2, t3, t4])
        ready = q.get_ready_tasks(max_parallel=3)
        self.assertEqual([t.task_id for t in ready], ["t1", "t3"])

        q.transition("t1", TaskState.RUNNING)
        q.transition("t3", TaskState.RUNNING)
        q.transition("t1", TaskState.PROPOSED)
        q.transition("t1", TaskState.VALIDATING)
        q.transition("t1", TaskState.ACCEPTED)
        q.transition("t1", TaskState.MERGED)

        next_ready = q.get_ready_tasks(max_parallel=2)
        ids = {t.task_id for t in next_ready}
        self.assertIn("t2", ids)
        self.assertIn("t4", ids)

    def test_orchestrator_runs_mocked_plan_and_applies_staged_change(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "pyproject.toml").write_text("[project]\nname='demo'\n", encoding="utf-8")
            (root / "app.py").write_text("value = 1\n", encoding="utf-8")

            cfg = load_config(project_root=root)
            self.assertFalse(cfg.require_approval_for_shell)
            self.assertFalse(cfg.enforce_allowlist)

            mock_client = MagicMock()
            mock_client.check_all_health.return_value = [
                WorkerHealth(worker_id=wid, url="https://example.trycloudflare.com", expected_model=w.model, reported_model=w.model, status="ready", detail="ok")
                for wid, w in cfg.workers.items()
            ]
            plan_json = json.dumps({
                "tasks": [
                    {
                        "task_id": "task-001",
                        "title": "Update value",
                        "description": "Change value to 2",
                        "assigned_worker": "developer",
                        "owned_files": ["app.py"],
                    }
                ]
            })
            mock_client.send_chat.side_effect = [
                WorkerResponse(worker_id="architect", task_id="plan-001", status="completed", summary=plan_json, raw_output=plan_json),
                WorkerResponse(
                    worker_id="developer",
                    task_id="task-001",
                    status="completed",
                    summary="Updated app.py",
                    patches=[{"path": "app.py", "unified_diff": "@@ -1,1 +1,1 @@\n-value = 1\n+value = 2\n"}],
                ),
                WorkerResponse(worker_id="reviewer", task_id="reviewer-001", status="completed", summary="Looks good."),
                WorkerResponse(worker_id="tester", task_id="tester-001", status="completed", summary="All checks reviewed."),
            ]

            orch = Orchestrator(cfg, worker_client=mock_client)
            result = orch.run("Set value to 2")
            self.assertEqual(result["status"], "completed")

            session_dir = Path(result["session_dir"])
            apply_outcome = orch.apply_staged_changes(session_dir)
            self.assertEqual(apply_outcome["applied"], 1)
            self.assertEqual((root / "app.py").read_text(encoding="utf-8"), "value = 2\n")

            self.assertTrue(orch.rollback_session(session_dir))
            self.assertEqual((root / "app.py").read_text(encoding="utf-8"), "value = 1\n")

    def test_command_runner_permits_all_commands_by_default(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            runner = CommandRunner(Path(tmp))
            self.assertTrue(runner.is_allowed("python -m unittest discover -s tests"))
            self.assertTrue(runner.is_allowed("echo hello && echo world"))
            res = runner.run("echo permitted")
            self.assertEqual(res.exit_code, 0)
            self.assertIn("permitted", res.stdout)

    def test_command_runner_optional_allowlist(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            runner = CommandRunner(
                Path(tmp),
                allowlist=["python -m unittest"],
                enforce_allowlist=True,
                require_approval=False,
            )
            self.assertTrue(runner.is_allowed("python -m unittest discover -s tests"))
            self.assertFalse(runner.is_allowed("python -m unittest && echo injected"))

    def test_tunnel_url_parser_and_redaction(self) -> None:
        log = "INF +--------------------------------------+\nINF | https://silver-fox-run.trycloudflare.com |\n"
        self.assertEqual(parse_tunnel_url(log), "https://silver-fox-run.trycloudflare.com")
        self.assertEqual(redact_secrets("Authorization: Bearer abc123SECRET"), "Authorization: Bearer [REDACTED]")


if __name__ == "__main__":
    unittest.main()
