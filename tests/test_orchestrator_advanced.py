"""End-to-end orchestrator tests covering repair loops, approvals, and auto-apply."""

from __future__ import annotations

import json
import os
import tempfile
import unittest
from pathlib import Path
from unittest.mock import MagicMock, patch

from client.approvals import ApprovalManager
from client.config import load_config
from client.orchestrator import Orchestrator
from client.schemas import (
    FileOperation,
    PatchProposal,
    PlannedTask,
    TaskState,
    WorkerHealth,
    WorkerResponse,
)
from client.worker_client import WorkerClientError


def make_config(root: Path, **overrides):
    with patch.dict(os.environ, {}, clear=True):
        cfg = load_config(config_path=root / "no-config.yml", project_root=root)
    cfg.max_parallel_tasks = overrides.pop("max_parallel_tasks", 1)
    for key, value in overrides.items():
        setattr(cfg, key, value)
    return cfg


def health_list(cfg, ready=("architect", "developer")):
    return [
        WorkerHealth(
            worker_id=wid,
            url=f"https://{wid}.trycloudflare.com",
            expected_model=w.model,
            reported_model=w.model,
            status="ready" if wid in ready else "offline",
            detail="ok" if wid in ready else "offline",
        )
        for wid, w in cfg.workers.items()
    ]


def architect_response(tasks, summary=None, status="completed"):
    text = json.dumps({"tasks": tasks})
    return WorkerResponse(
        worker_id="architect",
        task_id="plan-001",
        status=status,
        summary=summary if summary is not None else text,
        raw_output=text,
    )


def worker_response(task_id="task-001", worker_id="developer", **overrides):
    fields = {
        "worker_id": worker_id,
        "task_id": task_id,
        "status": "completed",
        "summary": "done",
    }
    fields.update(overrides)
    return WorkerResponse(**fields)


def plan_task(**overrides):
    fields = {
        "task_id": "task-001",
        "title": "Update app",
        "description": "Change value",
        "assigned_worker": "developer",
        "owned_files": ["app.py"],
    }
    fields.update(overrides)
    return fields


class TestOrchestratorBlockedAndRepair(unittest.TestCase):
    def test_architect_unavailable_blocks_without_planning(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            cfg = make_config(root)
            client = MagicMock()
            client.check_all_health.return_value = health_list(cfg, ready=("developer",))
            orch = Orchestrator(cfg, worker_client=client)

            result = orch.run("do work")
            self.assertEqual(result["status"], "blocked")
            self.assertIn("Architect", result["reason"])
            client.send_chat.assert_not_called()
            self.assertTrue((Path(result["session_dir"]) / "final_report.md").exists())

    def test_architect_non_completed_status_blocks(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            cfg = make_config(root)
            client = MagicMock()
            client.check_all_health.return_value = health_list(cfg, ready=("architect",))
            client.send_chat.return_value = WorkerResponse(
                worker_id="architect", task_id="plan-001", status="needs_revision", summary="bad JSON"
            )
            orch = Orchestrator(cfg, worker_client=client)

            result = orch.run("do work")
            self.assertEqual(result["status"], "blocked")
            self.assertIn("usable plan", result["reason"])
            self.assertEqual(client.send_chat.call_count, 1)
            report = (Path(result["session_dir"]) / "final_report.md").read_text(encoding="utf-8")
            self.assertIn("bad JSON", report)

    def test_forbidden_file_rejection_triggers_repair_and_succeeds(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "app.py").write_text("value = 1\n", encoding="utf-8")
            (root / "README.md").write_text("# Demo\n", encoding="utf-8")
            cfg = make_config(root, max_repair_attempts=2)
            task = plan_task(owned_files=["app.py"], forbidden_files=["README.md"])
            client = MagicMock()
            client.check_all_health.return_value = health_list(cfg, ready=("architect", "developer"))
            client.send_chat.side_effect = [
                architect_response([task]),
                worker_response(files_to_edit=[{"path": "README.md", "content": "hacked\n"}]),
                worker_response(files_to_edit=[{"path": "app.py", "content": "value = 2\n"}]),
            ]
            orch = Orchestrator(cfg, worker_client=client)

            result = orch.run("change value")
            self.assertEqual(result["status"], "completed")
            self.assertEqual(result["tasks"][0]["state"], TaskState.MERGED.value)
            self.assertEqual(result["tasks"][0]["attempts"], 2)
            self.assertEqual(result["reports"][0]["status"], "rejected")
            self.assertIn("forbidden", result["reports"][0]["errors"][0])
            self.assertEqual(result["reports"][1]["status"], "accepted")

            session_dir = Path(result["session_dir"])
            outcome = orch.apply_staged_changes(session_dir)
            self.assertEqual(outcome["applied"], 1)
            self.assertEqual(outcome["errors"], [])
            self.assertEqual((root / "app.py").read_text(encoding="utf-8"), "value = 2\n")
            self.assertEqual((root / "README.md").read_text(encoding="utf-8"), "# Demo\n")

    def test_non_completed_worker_status_retries_then_fails(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "app.py").write_text("value = 1\n", encoding="utf-8")
            cfg = make_config(root, max_repair_attempts=2)
            client = MagicMock()
            client.check_all_health.return_value = health_list(cfg, ready=("architect", "developer"))
            client.send_chat.side_effect = [
                architect_response([plan_task()]),
                worker_response(status="needs_revision", summary="could not produce JSON"),
                worker_response(status="failed", summary="model crashed"),
            ]
            orch = Orchestrator(cfg, worker_client=client)

            result = orch.run("change value")
            self.assertEqual(result["status"], "failed")
            self.assertEqual(result["tasks"][0]["state"], TaskState.FAILED.value)
            self.assertEqual(result["tasks"][0]["attempts"], 2)
            self.assertIn("model crashed", result["tasks"][0]["last_error"])

    def test_architect_planning_transport_error_blocks_run(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            cfg = make_config(root)
            client = MagicMock()
            client.check_all_health.return_value = health_list(cfg, ready=("architect", "developer"))
            client.send_chat.side_effect = WorkerClientError("worker offline")
            orch = Orchestrator(cfg, worker_client=client)

            result = orch.run("do work")
            self.assertEqual(result["status"], "blocked")
            self.assertIn("worker offline", result["reason"])
            report = (Path(result["session_dir"]) / "final_report.md").read_text(encoding="utf-8")
            self.assertIn("planning request failed", report)

    def test_worker_transport_error_fails_task_and_blocks_dependents(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            cfg = make_config(root)
            tasks = [
                plan_task(task_id="t1", owned_files=["a.py"]),
                plan_task(task_id="t2", depends_on=["t1"], owned_files=["b.py"]),
            ]
            client = MagicMock()
            client.check_all_health.return_value = health_list(cfg, ready=("architect", "developer"))
            client.send_chat.side_effect = [architect_response(tasks), WorkerClientError("worker offline")]
            orch = Orchestrator(cfg, worker_client=client)

            result = orch.run("change files")
            self.assertEqual(result["status"], "failed")
            self.assertEqual(result["tasks"][0]["state"], TaskState.FAILED.value)
            self.assertEqual(result["tasks"][1]["state"], TaskState.BLOCKED.value)
            self.assertTrue(any(r.get("status") == "blocked" for r in result["reports"]))


class TestOrchestratorReviewAndAutoApply(unittest.TestCase):
    def _review_prompt(self, root: Path, cfg, command: str = "echo verified"):
        (root / "app.py").write_text("value = 1\n", encoding="utf-8")
        client = MagicMock()
        client.check_all_health.return_value = health_list(cfg, ready=("architect", "developer"))
        client.send_chat.side_effect = [
            architect_response([plan_task()]),
            worker_response(
                files_to_edit=[{"path": "app.py", "content": "value = 2\n"}],
                commands_to_run=[command],
            ),
        ]
        return Orchestrator(cfg, worker_client=client)

    def test_review_mode_defers_commands_until_approval_and_marks_applied(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            cfg = make_config(root, apply_mode="review")
            orch = self._review_prompt(root, cfg)

            result = orch.run("change value")
            self.assertEqual(result["status"], "completed")
            self.assertEqual(result["pending_commands"], ["echo verified"])
            self.assertEqual(result["commands"], [])
            self.assertEqual((root / "app.py").read_text(encoding="utf-8"), "value = 1\n")

            session_dir = Path(result["session_dir"])
            outcome = orch.apply_staged_changes(session_dir)
            self.assertEqual(outcome["applied"], 1)
            self.assertFalse(outcome["rolled_back"])
            self.assertEqual(outcome["errors"], [])
            self.assertEqual(outcome["commands"][0]["exit_code"], 0)
            self.assertIn("verified", outcome["commands"][0]["stdout"])
            self.assertEqual((root / "app.py").read_text(encoding="utf-8"), "value = 2\n")
            staged = json.loads((session_dir / "patches" / "task-001.json").read_text(encoding="utf-8"))
            self.assertTrue(staged["applied"])

            second = orch.apply_staged_changes(session_dir)
            self.assertEqual(second["applied"], 0)
            self.assertEqual(second["commands"], [])
            self.assertIn("No pending", second["message"])
            self.assertTrue(orch.rollback_session(session_dir))
            self.assertEqual((root / "app.py").read_text(encoding="utf-8"), "value = 1\n")

    def test_failed_verification_command_rolls_back_in_review_mode(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            cfg = make_config(root, apply_mode="review")
            orch = self._review_prompt(root, cfg, command="exit 3")
            result = orch.run("change value")
            session_dir = Path(result["session_dir"])

            outcome = orch.apply_staged_changes(session_dir)
            self.assertEqual(outcome["applied"], 0)
            self.assertTrue(outcome["rolled_back"])
            self.assertEqual(outcome["commands"][0]["exit_code"], 3)
            self.assertTrue(any("Verification command failed" in e for e in outcome["errors"]))
            self.assertEqual((root / "app.py").read_text(encoding="utf-8"), "value = 1\n")
            staged = json.loads((session_dir / "patches" / "task-001.json").read_text(encoding="utf-8"))
            self.assertFalse(staged["applied"])

    def test_auto_mode_applies_verifies_and_marks_session(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            cfg = make_config(root, apply_mode="auto")
            orch = self._review_prompt(root, cfg)
            result = orch.run("change value")
            self.assertEqual(result["status"], "completed")
            self.assertEqual(result["pending_commands"], [])
            self.assertEqual(result["auto_apply"]["applied"], 1)
            self.assertEqual(result["commands"][0]["exit_code"], 0)
            self.assertEqual((root / "app.py").read_text(encoding="utf-8"), "value = 2\n")
            self.assertTrue(orch.rollback_session(Path(result["session_dir"])))
            self.assertEqual((root / "app.py").read_text(encoding="utf-8"), "value = 1\n")
            self.assertFalse(orch.rollback_session(Path(result["session_dir"])))
            second = orch.apply_staged_changes(Path(result["session_dir"]))
            self.assertEqual(second["applied"], 1)
            self.assertEqual((root / "app.py").read_text(encoding="utf-8"), "value = 2\n")

    def test_auto_mode_failed_verification_rolls_back_and_reports_failed(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            cfg = make_config(root, apply_mode="auto")
            orch = self._review_prompt(root, cfg, command="exit 4")
            result = orch.run("change value")
            self.assertEqual(result["status"], "failed")
            self.assertEqual(result["commands"][0]["exit_code"], 4)
            self.assertTrue(result["auto_apply"]["rolled_back"])
            self.assertTrue(any(r.get("status") == "apply_failed" for r in result["reports"]))
            self.assertEqual((root / "app.py").read_text(encoding="utf-8"), "value = 1\n")
            report = (Path(result["session_dir"]) / "final_report.md").read_text(encoding="utf-8")
            self.assertIn("rolled back", report)

    def test_auto_mode_skips_apply_when_reviewer_flags_human_approval(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "app.py").write_text("value = 1\n", encoding="utf-8")
            cfg = make_config(root, apply_mode="auto")
            client = MagicMock()
            client.check_all_health.return_value = health_list(
                cfg, ready=("architect", "developer", "reviewer")
            )
            client.send_chat.side_effect = [
                architect_response([plan_task()]),
                worker_response(
                    files_to_edit=[{"path": "app.py", "content": "value = 2\n"}],
                    commands_to_run=["echo verified"],
                ),
                worker_response(
                    worker_id="reviewer",
                    task_id="reviewer-001",
                    summary="risky",
                    needs_human_approval=True,
                ),
            ]
            orch = Orchestrator(cfg, worker_client=client)

            result = orch.run("change value")
            self.assertEqual(result["status"], "needs_approval")
            self.assertTrue(result["needs_human_approval"])
            self.assertEqual(result["auto_apply"], {})
            self.assertEqual(result["pending_commands"], ["echo verified"])
            self.assertEqual((root / "app.py").read_text(encoding="utf-8"), "value = 1\n")

            outcome = orch.apply_staged_changes(Path(result["session_dir"]))
            self.assertEqual(outcome["applied"], 1)
            self.assertEqual((root / "app.py").read_text(encoding="utf-8"), "value = 2\n")

    def test_auto_mode_skips_apply_when_a_task_failed(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            cfg = make_config(root, apply_mode="auto")
            client = MagicMock()
            client.check_all_health.return_value = health_list(cfg, ready=("architect", "developer"))
            client.send_chat.side_effect = [
                architect_response([plan_task()]),
                WorkerClientError("offline"),
            ]
            orch = Orchestrator(cfg, worker_client=client)
            result = orch.run("change value")
            self.assertEqual(result["status"], "failed")
            self.assertEqual(result["auto_apply"], {})
            self.assertTrue(any("Auto-apply skipped" in str(r) for r in result["reports"]))


class TestOrchestratorStagingPolicies(unittest.TestCase):
    def test_stage_normalizes_dotfiles_and_blocks_forbidden_and_owned_paths(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            cfg = make_config(root)
            orch = Orchestrator(cfg, worker_client=MagicMock())
            session = orch.init_session("prompt")
            task = PlannedTask(
                task_id="t1",
                title="Policy",
                description="d",
                owned_files=[".github/workflows/ci.yml", "README.md", "secrets/key.txt", "cert.pem", "ok.py"],
                forbidden_files=["README*", "secrets/", "*.pem"],
            )
            resp = worker_response(
                task_id="t1",
                files_to_create=[
                    {"path": "./.github/workflows/ci.yml", "content": "name: CI\n"},
                    {"path": "README.md", "content": "bad\n"},
                    {"path": "secrets/key.txt", "content": "bad\n"},
                    {"path": "cert.pem", "content": "bad\n"},
                    {"path": "unowned.py", "content": "bad\n"},
                ],
                files_to_delete=["README.md", "ok.py"],
            )
            staged = orch.stage_response_changes(session, task, resp, None)
            self.assertEqual([f["path"] for f in staged["files_to_create"]], ["./.github/workflows/ci.yml"])
            self.assertEqual(staged["files_to_delete"], ["ok.py"])
            self.assertEqual(len(staged["errors"]), 5)
            self.assertTrue(any("forbidden" in e for e in staged["errors"]))
            self.assertTrue(any("outside task owned_files" in e for e in staged["errors"]))

    def test_stage_rejects_patch_to_forbidden_file_and_protected_path(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "README.md").write_text("old\n", encoding="utf-8")
            cfg = make_config(root)
            orch = Orchestrator(cfg, worker_client=MagicMock())
            session = orch.init_session("prompt")
            task = PlannedTask(
                task_id="t1",
                title="Policy",
                description="d",
                owned_files=["README.md", ".env"],
                forbidden_files=["README*.md"],
            )
            resp = worker_response(
                task_id="t1",
                patches=[
                    PatchProposal(path="README.md", unified_diff="@@ -1,1 +1,1 @@\n-old\n+new\n"),
                    PatchProposal(path=".env", unified_diff="@@ -0,0 +1,1 @@\n+TOKEN=x\n"),
                ],
                files_to_create=[FileOperation(path="../escape.py", content="x").model_dump()],
            )
            staged = orch.stage_response_changes(session, task, resp, None)
            self.assertEqual(staged["patches"], [])
            self.assertEqual(len(staged["errors"]), 3)
            self.assertTrue(any("forbidden" in e for e in staged["errors"]))
            self.assertTrue(any("protected" in e for e in staged["errors"]))
            self.assertTrue(any("escapes" in e for e in staged["errors"]))

    def test_plan_parser_deduplicates_ids_and_normalizes_scalar_fields(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            cfg = make_config(root)
            orch = Orchestrator(cfg, worker_client=MagicMock())
            resp = WorkerResponse(
                worker_id="architect",
                task_id="plan-001",
                status="completed",
                tasks=[
                    {
                        "task_id": "t",
                        "title": "First",
                        "description": "d",
                        "assigned_worker": "invalid-role",
                        "owned_files": "./src/a.py",
                        "forbidden_files": "README.md",
                        "depends_on": "t0",
                        "acceptance_criteria": ["works", "works", " "],
                    },
                    {"task_id": "t", "title": "Second", "description": "d"},
                    {"task_id": "t-2", "title": "Third", "description": "d"},
                ],
            )
            plan = orch._parse_plan_from_response(resp, "fallback", "abc123")
            self.assertEqual([t.task_id for t in plan.tasks], ["t", "t-2", "t-2-2"])
            first = plan.tasks[0]
            self.assertEqual(first.assigned_worker, "developer")
            self.assertEqual(first.owned_files, ["src/a.py"])
            self.assertEqual(first.forbidden_files, ["README.md"])
            self.assertEqual(first.depends_on, ["t0"])
            self.assertEqual(first.acceptance_criteria, ["works"])
            self.assertEqual(first.base_commit, "abc123")

    def test_plan_parser_flattens_nested_worker_groups(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            cfg = make_config(root)
            orch = Orchestrator(cfg, worker_client=MagicMock())
            resp = WorkerResponse(
                worker_id="architect",
                task_id="plan-001",
                status="completed",
                tasks=[
                    {
                        "worker_id": "worker1",
                        "task_id": "task1",
                        "status": "pending",
                        "summary": "Fix calculator module",
                        "tasks": [
                            {
                                "description": "Fix add function.",
                                "files_to_edit": ["bug_hunt/calculator.py"],
                            },
                            {
                                "description": "Fix average function.",
                                "files_to_edit": ["./bug_hunt/calculator.py"],
                                "commands_to_run": ["python3 -m pytest -q"],
                            },
                        ],
                    },
                    {
                        "worker_id": "developer1",
                        "task_id": "task2",
                        "summary": "Fix text module",
                        "tasks": [
                            {
                                "description": "Fix CSV parsing.",
                                "files_to_edit": ["bug_hunt/text_utils.py"],
                            }
                        ],
                    },
                ],
            )
            plan = orch._parse_plan_from_response(resp, "fallback prompt", None)
            self.assertEqual(len(plan.tasks), 2)
            first, second = plan.tasks
            self.assertEqual(first.task_id, "task1")
            self.assertEqual(first.title, "Fix calculator module")
            self.assertEqual(first.assigned_worker, "worker")
            self.assertEqual(first.owned_files, ["bug_hunt/calculator.py"])
            self.assertIn("Fix add function.", first.description)
            self.assertIn("Fix average function.", first.description)
            self.assertIn("python3 -m pytest -q", first.description)
            self.assertEqual(second.assigned_worker, "developer")
            self.assertEqual(second.owned_files, ["bug_hunt/text_utils.py"])
            self.assertNotEqual(first.description, "fallback prompt")

    def test_dispatch_includes_test_files_as_read_only_context(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "pkg").mkdir()
            (root / "tests").mkdir()
            (root / "pkg" / "mod.py").write_text("VALUE = 1\n", encoding="utf-8")
            (root / "tests" / "test_mod.py").write_text(
                "def test_value():\n    assert True\n", encoding="utf-8"
            )
            cfg = make_config(root)
            client = MagicMock()
            client.send_chat.return_value = worker_response()
            orch = Orchestrator(cfg, worker_client=client)
            snapshot = orch.inspector.inspect()
            task = PlannedTask(
                task_id="task-001",
                title="Fix mod",
                description="Fix the bug.",
                assigned_worker="developer",
                owned_files=["pkg/mod.py"],
            )
            orch._dispatch_task(task, snapshot)
            kwargs = client.send_chat.call_args.kwargs
            context = kwargs["project_context"]
            paths = [f["path"] for f in context["relevant_files"]]
            self.assertIn("pkg/mod.py", paths)
            self.assertIn("tests/test_mod.py", paths)
            self.assertEqual(kwargs["owned_files"], ["pkg/mod.py"])

    def test_plan_parser_accepts_role_field_for_assignment(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            cfg = make_config(root)
            orch = Orchestrator(cfg, worker_client=MagicMock())
            resp = WorkerResponse(
                worker_id="architect",
                task_id="plan-001",
                status="completed",
                tasks=[
                    {"task_id": "t1", "title": "One", "description": "d", "role": "worker"},
                    {"task_id": "t2", "title": "Two", "description": "d", "role": "debugger"},
                    {"task_id": "t3", "title": "Three", "description": "d", "role": "unknown"},
                ],
            )
            plan = orch._parse_plan_from_response(resp, "fallback", None)
            self.assertEqual([t.assigned_worker for t in plan.tasks], ["worker", "debugger", "developer"])

    def test_plan_parser_sanitizes_unsafe_task_ids(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            cfg = make_config(root)
            orch = Orchestrator(cfg, worker_client=MagicMock())
            resp = WorkerResponse(
                worker_id="architect",
                task_id="plan-001",
                status="completed",
                tasks=[
                    {"task_id": "../../escape task", "title": "Unsafe", "description": "d"},
                    {"task_id": "..", "title": "Dots", "description": "d"},
                    {"task_id": "a/b", "title": "Slash", "description": "d"},
                ],
            )
            plan = orch._parse_plan_from_response(resp, "fallback", None)
            ids = [t.task_id for t in plan.tasks]
            self.assertEqual(ids, ["escape-task", "task-002", "a-b"])
            self.assertTrue(all("/" not in tid and ".." not in tid for tid in ids))

    def test_plan_parser_ignores_tasks_when_architect_status_not_completed(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            cfg = make_config(root)
            orch = Orchestrator(cfg, worker_client=MagicMock())
            resp = WorkerResponse(
                worker_id="architect",
                task_id="plan-001",
                status="failed",
                tasks=[{"task_id": "t", "title": "Should not run", "description": "d"}],
            )
            plan = orch._parse_plan_from_response(resp, "fallback", None)
            self.assertEqual(plan.tasks, [])

    def test_plan_falls_back_to_single_task_when_completed_without_tasks(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            cfg = make_config(root)
            orch = Orchestrator(cfg, worker_client=MagicMock())
            resp = WorkerResponse(
                worker_id="architect", task_id="plan-001", status="completed", summary="plain text plan"
            )
            plan = orch._parse_plan_from_response(resp, "Implement feature X", "sha")
            self.assertEqual(len(plan.tasks), 1)
            self.assertEqual(plan.tasks[0].description, "Implement feature X")
            self.assertEqual(plan.tasks[0].owned_files, [])


class TestApplyStagedEdgeCases(unittest.TestCase):
    def _stage(self, root: Path, cfg, resp: WorkerResponse, task: PlannedTask | None = None):
        orch = Orchestrator(cfg, worker_client=MagicMock())
        session = orch.init_session("prompt")
        staged = orch.stage_response_changes(
            session, task or PlannedTask(task_id="t1", title="T", description="d", owned_files=[]), resp, None
        )
        return orch, session, staged

    def test_delete_requires_approval_and_restores_on_rejection(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "old.txt").write_text("bye\n", encoding="utf-8")
            cfg = make_config(root, require_approval_for_delete=True)
            orch, session, staged = self._stage(
                root, cfg, worker_response(files_to_delete=["old.txt"])
            )
            self.assertEqual(staged["errors"], [])

            denied = orch.apply_staged_changes(session)
            self.assertTrue(denied["rolled_back"])
            self.assertTrue(any("requires explicit approval" in e for e in denied["errors"]))
            self.assertTrue((root / "old.txt").exists())

            approved = orch.apply_staged_changes(session, approve_deletes=True)
            self.assertEqual(approved["applied"], 1)
            self.assertFalse(approved["rolled_back"])
            self.assertFalse((root / "old.txt").exists())

    def test_delete_without_required_approval_config_succeeds(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "old.txt").write_text("bye\n", encoding="utf-8")
            cfg = make_config(root, require_approval_for_delete=False)
            orch, session, _ = self._stage(root, cfg, worker_response(files_to_delete=["old.txt"]))
            outcome = orch.apply_staged_changes(session)
            self.assertEqual(outcome["applied"], 1)
            self.assertFalse((root / "old.txt").exists())

    def test_existing_file_overwrite_uses_approval_prompt(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "existing.txt").write_text("original\n", encoding="utf-8")
            cfg = make_config(root, require_approval_for_overwrite=True)
            prompts = []
            orch = Orchestrator(
                cfg,
                worker_client=MagicMock(),
                approval_manager=ApprovalManager(prompter=lambda msg: prompts.append(msg) or False),
            )
            session = orch.init_session("prompt")
            orch.stage_response_changes(
                session,
                PlannedTask(task_id="t1", title="T", description="d", owned_files=["existing.txt"]),
                worker_response(files_to_create=[{"path": "existing.txt", "content": "new\n"}]),
                None,
            )
            denied = orch.apply_staged_changes(session)
            self.assertTrue(denied["rolled_back"])
            self.assertTrue(any("overwrite" in p for p in prompts))
            self.assertEqual((root / "existing.txt").read_text(encoding="utf-8"), "original\n")

            approved = orch.apply_staged_changes(session, approve_overwrites=True)
            self.assertEqual(approved["applied"], 1)
            self.assertEqual((root / "existing.txt").read_text(encoding="utf-8"), "new\n")

    def test_apply_edit_mismatch_rolls_back_other_changes(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "a.txt").write_text("old\n", encoding="utf-8")
            cfg = make_config(root)
            orch, session, _ = self._stage(
                root,
                cfg,
                worker_response(
                    files_to_edit=[
                        {"path": "a.txt", "content": "new\n", "expected_original": "stale\n"},
                        {"path": "b.txt", "content": "created\n"},
                    ],
                    files_to_create=[{"path": "c.txt", "content": "created\n"}],
                ),
            )
            outcome = orch.apply_staged_changes(session)
            self.assertTrue(outcome["rolled_back"])
            self.assertEqual(outcome["applied"], 0)
            self.assertIn("Original content mismatch", outcome["errors"][0])
            self.assertEqual((root / "a.txt").read_text(encoding="utf-8"), "old\n")
            self.assertFalse((root / "c.txt").exists())

    def test_invalid_staged_json_returns_error_without_touching_files(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            cfg = make_config(root)
            orch = Orchestrator(cfg, worker_client=MagicMock())
            session = orch.init_session("prompt")
            (session / "patches" / "broken.json").write_text("{not json", encoding="utf-8")
            outcome = orch.apply_staged_changes(session)
            self.assertEqual(outcome["applied"], 0)
            self.assertFalse(outcome["rolled_back"])
            self.assertIn("Invalid staged patch file", outcome["errors"][0])

    def test_missing_patches_directory_and_get_latest_session(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            cfg = make_config(root)
            orch = Orchestrator(cfg, worker_client=MagicMock())
            self.assertIsNone(orch.get_latest_session_dir())
            outcome = orch.apply_staged_changes(root / "not-a-session")
            self.assertIn("No staged patches directory", outcome["errors"][0])
            session = orch.init_session("prompt")
            self.assertEqual(orch.get_latest_session_dir(), session)


if __name__ == "__main__":
    unittest.main()
