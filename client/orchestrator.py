"""Central client-side orchestrator coordinating the six model workers."""

from __future__ import annotations

import datetime as dt
import fnmatch
import json
import re
import uuid
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any, Dict, List, Optional

from client.approvals import ApprovalManager
from client.command_runner import CommandRunner
from client.config import REPO_ROOT, AgentConfig
from client.context_builder import ContextBuilder
from client.file_operations import FileOperations, PathSafetyError, normalize_rel_path
from client.logging_config import configure_logging
from client.patch_manager import PatchError, PatchManager
from client.project_inspector import ProjectInspector
from client.schemas import (
    CommandResult,
    ExecutionPlan,
    PlannedTask,
    ProjectSnapshot,
    TaskState,
    WorkerHealth,
    WorkerResponse,
)
from client.task_queue import TaskQueue
from client.worker_client import WorkerClient, WorkerClientError

_IDENTIFIER_RE = re.compile(r"[^A-Za-z0-9_.-]+")


def _sanitize_identifier(value: str, fallback: str) -> str:
    """Make model-supplied identifiers safe for use in session filenames."""
    cleaned = _IDENTIFIER_RE.sub("-", str(value).strip()).strip(".-")
    return cleaned[:80] or fallback


def _normalize_str_list(value: Any) -> List[str]:
    """Normalize planner list fields that may arrive as a scalar or repeated values."""
    if value is None:
        return []
    if isinstance(value, str):
        items = [value]
    elif isinstance(value, (list, tuple, set)):
        items = list(value)
    else:
        return []
    result: List[str] = []
    for item in items:
        text = str(item).strip()
        if text and text not in result:
            result.append(text)
    return result


def _load_prompt(role: str) -> str:
    path = REPO_ROOT / "prompts" / f"{role}.md"
    if path.exists():
        return path.read_text(encoding="utf-8")
    return f"You are the {role} agent. Return valid JSON matching the worker response schema."


def _is_test_file(path: str) -> bool:
    """Identify test modules so implementation tasks receive the spec as context."""
    rel = normalize_rel_path(path)
    if not rel.endswith(".py"):
        return False
    parts = rel.split("/")
    name = parts[-1]
    return (
        "tests" in parts
        or "test" in parts
        or name.startswith("test_")
        or name.endswith("_test.py")
    )


def _extract_json_dict(raw_text: str) -> Optional[Dict[str, Any]]:
    text = raw_text.strip()
    if text.startswith("```"):
        lines = text.splitlines()
        if lines and lines[0].startswith("```"):
            lines = lines[1:]
        if lines and lines[-1].strip() == "```":
            lines = lines[:-1]
        text = "\n".join(lines).strip()
    try:
        parsed = json.loads(text)
        if isinstance(parsed, dict):
            return parsed
    except json.JSONDecodeError:
        pass
    decoder = json.JSONDecoder()
    idx = 0
    while True:
        start = text.find("{", idx)
        if start == -1:
            break
        try:
            obj, _end = decoder.raw_decode(text, start)
            if isinstance(obj, dict):
                return obj
        except json.JSONDecodeError:
            pass
        idx = start + 1
    return None


class Orchestrator:
    def __init__(
        self,
        config: AgentConfig,
        worker_client: Optional[WorkerClient] = None,
        approval_manager: Optional[ApprovalManager] = None,
    ) -> None:
        self.config = config
        self.root = config.project_root
        self.agent_dir = self.root / ".agent"
        self.sessions_dir = self.agent_dir / "sessions"
        self.file_ops = FileOperations(
            self.root,
            protected_paths=config.protected_paths,
            max_file_bytes=config.max_file_bytes,
        )
        self.patch_manager = PatchManager(self.file_ops)
        self.inspector = ProjectInspector(
            self.root,
            ignore_file=config.ignore_file,
            default_exclusions=config.default_exclusions,
            max_file_bytes=config.max_file_bytes,
        )
        self.context_builder = ContextBuilder(
            self.file_ops,
            max_context_tokens=config.max_context_tokens,
        )
        self.approval_manager = approval_manager or ApprovalManager(
            auto_approve=(config.apply_mode == "auto")
        )
        self.command_runner = CommandRunner(
            self.root,
            allowlist=config.command_allowlist,
            timeout_seconds=config.command_timeout_seconds,
            require_approval=config.require_approval_for_shell,
            enforce_allowlist=config.enforce_allowlist,
            approval_manager=self.approval_manager,
        )
        self.worker_client = worker_client or WorkerClient()
        self.logger = configure_logging()

    def init_session(self, prompt: str) -> Path:
        session_id = (
            dt.datetime.now(dt.timezone.utc).strftime("%Y%m%dT%H%M%SZ")
            + "-"
            + uuid.uuid4().hex[:6]
        )
        session_dir = self.sessions_dir / session_id
        for sub in ("worker_reports", "patches", "command_logs"):
            (session_dir / sub).mkdir(parents=True, exist_ok=True)
        (session_dir / "prompt.md").write_text(prompt, encoding="utf-8")
        (self.agent_dir / "latest_session.txt").write_text(session_id, encoding="utf-8")
        return session_dir

    def get_latest_session_dir(self) -> Optional[Path]:
        marker = self.agent_dir / "latest_session.txt"
        if not marker.exists():
            return None
        sid = marker.read_text(encoding="utf-8").strip()
        path = self.sessions_dir / sid
        return path if path.exists() else None

    def save_json(self, path: Path, payload: Any) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(payload, indent=2, default=str), encoding="utf-8")

    def plan_tasks(
        self,
        prompt: str,
        snapshot: ProjectSnapshot,
        session_dir: Path,
    ) -> ExecutionPlan:
        architect_cfg = self.config.workers["architect"]
        context = self.context_builder.build_context(snapshot)
        resp = self.worker_client.send_chat(
            endpoint=architect_cfg,
            task_id="plan-001",
            role="architect",
            system_prompt=_load_prompt("architect"),
            project_context=context,
            task_description=(
                "You are the Chief Architect. Plan only; do NOT implement code and do NOT edit files. "
                "Return one JSON object with status exactly \"completed\" and put every requested "
                "work item directly in the top-level 'tasks' array. Create one task for every "
                "module/item explicitly listed in the request below; do not collapse them into one task.\n\n"
                f"Request:\n{prompt}\n\n"
                "Return tasks inside the top-level JSON key 'tasks'."
            ),
            acceptance_criteria=[
                "Tasks have unique task_id values.",
                "Parallel tasks have non-overlapping owned_files.",
            ],
        )
        self.save_json(session_dir / "worker_reports" / "architect_plan.json", resp.model_dump())

        plan = self._parse_plan_from_response(resp, prompt, snapshot.git_commit)
        self.save_json(session_dir / "plan.json", plan.model_dump())
        return plan

    def _parse_plan_from_response(
        self,
        resp: WorkerResponse,
        fallback_prompt: str,
        base_commit: Optional[str],
    ) -> ExecutionPlan:
        if resp.status != "completed":
            return ExecutionPlan(
                summary=resp.summary or f"Architect returned status '{resp.status}'.",
                tasks=[],
                assumptions=resp.assumptions,
                risks=resp.risks,
            )

        raw_items: List[Any] = list(resp.tasks or [])
        if not raw_items:
            for candidate in (resp.raw_output, resp.summary):
                if not candidate:
                    continue
                data = _extract_json_dict(candidate)
                if isinstance(data, dict) and isinstance(data.get("tasks"), list):
                    raw_items = data["tasks"]
                    break

        parsed_tasks: List[PlannedTask] = []
        valid_workers = {"developer", "worker", "debugger", "tester", "reviewer"}
        used_ids: set[str] = set()
        for idx, item in enumerate(raw_items, start=1):
            if not isinstance(item, dict):
                continue

            title = str(item.get("title") or f"Task {idx}")
            description = str(item.get("description") or "").strip()
            assigned = item.get("assigned_worker") or item.get("role") or "developer"
            owned_files_raw = _normalize_str_list(item.get("owned_files"))
            acceptance_criteria = _normalize_str_list(item.get("acceptance_criteria"))

            nested = item.get("tasks")
            # Models frequently group sub-bullets under a per-worker object that
            # has no top-level description. Flatten that variant so the real
            # work items and owned files are not lost.
            if (
                isinstance(nested, list)
                and nested
                and all(isinstance(sub, dict) for sub in nested)
                and not description
            ):
                subitems = [sub for sub in nested if isinstance(sub, dict)]
                summary = str(item.get("summary") or item.get("title") or "").strip()
                if summary:
                    title = summary
                description_lines: List[str] = []
                for sub in subitems:
                    text = str(
                        sub.get("description")
                        or sub.get("summary")
                        or sub.get("title")
                        or ""
                    ).strip()
                    if text and text not in description_lines:
                        description_lines.append(text)
                description = "\n".join(f"- {line}" for line in description_lines)

                collected_files: List[str] = []
                for source in [item, *subitems]:
                    for key in (
                        "owned_files",
                        "files_to_edit",
                        "files_to_create",
                        "files_to_delete",
                    ):
                        value = source.get(key)
                        if isinstance(value, str):
                            collected_files.append(value)
                        elif isinstance(value, list):
                            for entry in value:
                                if isinstance(entry, str):
                                    collected_files.append(entry)
                                elif isinstance(entry, dict):
                                    path = entry.get("path") or entry.get("file_path")
                                    if path:
                                        collected_files.append(str(path))
                owned_files_raw = []
                for path in collected_files:
                    normalized = normalize_rel_path(path)
                    if normalized and normalized not in owned_files_raw:
                        owned_files_raw.append(normalized)

                collected_criteria: List[str] = []
                for source in [item, *subitems]:
                    for criterion in _normalize_str_list(source.get("acceptance_criteria")):
                        if criterion not in collected_criteria:
                            collected_criteria.append(criterion)
                acceptance_criteria = collected_criteria

                commands: List[str] = []
                for source in [item, *subitems]:
                    for command in _normalize_str_list(source.get("commands_to_run")):
                        if command not in commands:
                            commands.append(command)
                if commands:
                    description = (description + "\n" if description else "") + (
                        "Run verification: " + "; ".join(commands)
                    )

                worker_hint = str(
                    item.get("assigned_worker")
                    or item.get("worker_id")
                    or item.get("role")
                    or ""
                ).lower()
                for role in ("debugger", "reviewer", "tester", "developer", "worker"):
                    if role in worker_hint:
                        assigned = role
                        break

            if assigned not in valid_workers:
                assigned = "developer"

            raw_id = str(item.get("task_id") or f"task-{idx:03d}")
            base_id = _sanitize_identifier(raw_id, f"task-{idx:03d}")
            task_id = base_id
            suffix = 2
            while task_id in used_ids:
                task_id = f"{base_id}-{suffix}"
                suffix += 1
            used_ids.add(task_id)
            parsed_tasks.append(
                PlannedTask(
                    task_id=task_id,
                    title=title,
                    description=description or fallback_prompt,
                    assigned_worker=assigned,
                    depends_on=_normalize_str_list(item.get("depends_on")),
                    owned_files=[normalize_rel_path(p) for p in owned_files_raw],
                    forbidden_files=[
                        normalize_rel_path(p) for p in _normalize_str_list(item.get("forbidden_files"))
                    ],
                    acceptance_criteria=acceptance_criteria,
                    base_commit=base_commit,
                )
            )

        if not parsed_tasks and resp.status == "completed":
            parsed_tasks.append(
                PlannedTask(
                    task_id="task-001",
                    title="Primary implementation",
                    description=fallback_prompt,
                    assigned_worker="developer",
                    owned_files=[],
                    acceptance_criteria=["Requested change is implemented cleanly."],
                    base_commit=base_commit,
                )
            )
        return ExecutionPlan(
            summary=resp.summary or "Generated execution plan.",
            tasks=parsed_tasks,
            assumptions=resp.assumptions,
            risks=resp.risks,
        )

    def _check_ownership(
        self,
        rel_posix: str,
        owned_files: Optional[List[str]],
        forbidden_files: Optional[List[str]] = None,
    ) -> Optional[str]:
        normalized_rel = normalize_rel_path(rel_posix)
        for raw_pattern in forbidden_files or []:
            pattern = normalize_rel_path(str(raw_pattern))
            if not pattern:
                continue
            base = normalized_rel.rsplit("/", 1)[-1]
            if pattern.endswith("/"):
                prefix = pattern.rstrip("/")
                if normalized_rel == prefix or normalized_rel.startswith(f"{prefix}/"):
                    return f"File '{normalized_rel}' is forbidden by task policy: {pattern}"
            elif (
                fnmatch.fnmatch(normalized_rel, pattern)
                or ("/" not in pattern and fnmatch.fnmatch(base, pattern))
            ):
                return f"File '{normalized_rel}' is forbidden by task policy: {pattern}"
        if owned_files:
            normalized_owned = {normalize_rel_path(p) for p in owned_files}
            if normalized_rel not in normalized_owned:
                return f"File '{normalized_rel}' is outside task owned_files: {sorted(normalized_owned)}"
        return None

    def stage_response_changes(
        self,
        session_dir: Path,
        task: PlannedTask,
        resp: WorkerResponse,
        current_commit: Optional[str],
    ) -> Dict[str, Any]:
        """Validate patches and file operations (including ownership) without mutating project files."""
        staged: Dict[str, Any] = {
            "task_id": task.task_id,
            "worker_id": resp.worker_id,
            "applied": False,
            "patches": [],
            "files_to_create": [],
            "files_to_edit": [],
            "files_to_delete": [],
            "commands_to_run": list(resp.commands_to_run or []),
            "errors": [],
        }

        for patch in resp.patches:
            try:
                rel_posix = (
                    self.file_ops.resolve_safe_path(patch.path).relative_to(self.root).as_posix()
                )
            except PathSafetyError as exc:
                staged["errors"].append(f"Rejected patch for {patch.path}: {exc}")
                continue
            policy_error = self._check_ownership(rel_posix, None, task.forbidden_files)
            if policy_error:
                staged["errors"].append(f"Rejected patch for {patch.path}: {policy_error}")
                continue
            ok, reason = self.patch_manager.validate_patch(
                path=patch.path,
                unified_diff=patch.unified_diff,
                owned_files=task.owned_files or None,
                base_commit=patch.base_commit or task.base_commit,
                current_commit=current_commit,
            )
            if ok:
                staged["patches"].append(patch.model_dump())
            else:
                staged["errors"].append(f"Rejected patch for {patch.path}: {reason}")

        for op in resp.files_to_create:
            try:
                resolved = self.file_ops.resolve_safe_path(op.path)
                rel_posix = resolved.relative_to(self.root).as_posix()
                err = self._check_ownership(rel_posix, task.owned_files or None, task.forbidden_files)
                if err:
                    staged["errors"].append(f"Rejected create for {op.path}: {err}")
                else:
                    staged["files_to_create"].append(op.model_dump())
            except PathSafetyError as exc:
                staged["errors"].append(f"Rejected create for {op.path}: {exc}")

        for op in resp.files_to_edit:
            try:
                resolved = self.file_ops.resolve_safe_path(op.path)
                rel_posix = resolved.relative_to(self.root).as_posix()
                err = self._check_ownership(rel_posix, task.owned_files or None, task.forbidden_files)
                if err:
                    staged["errors"].append(f"Rejected edit for {op.path}: {err}")
                else:
                    staged["files_to_edit"].append(op.model_dump())
            except PathSafetyError as exc:
                staged["errors"].append(f"Rejected edit for {op.path}: {exc}")

        for rel_path in resp.files_to_delete:
            try:
                resolved = self.file_ops.resolve_safe_path(rel_path)
                rel_posix = resolved.relative_to(self.root).as_posix()
                err = self._check_ownership(rel_posix, task.owned_files or None, task.forbidden_files)
                if err:
                    staged["errors"].append(f"Rejected delete for {rel_path}: {err}")
                else:
                    staged["files_to_delete"].append(rel_path)
            except PathSafetyError as exc:
                staged["errors"].append(f"Rejected delete for {rel_path}: {exc}")

        patch_stem = _sanitize_identifier(task.task_id, "task")
        self.save_json(session_dir / "patches" / f"{patch_stem}.json", staged)
        return staged

    def apply_staged_changes(
        self,
        session_dir: Path,
        approve_deletes: bool = False,
        approve_overwrites: Optional[bool] = None,
    ) -> Dict[str, Any]:
        """Apply pending staged changes atomically, run their checks, and roll back on failure."""
        patches_dir = session_dir / "patches"
        if not patches_dir.exists():
            return {
                "applied": 0,
                "rolled_back": False,
                "errors": ["No staged patches directory found."],
                "commands": [],
            }

        pending_files: List[tuple[Path, Dict[str, Any]]] = []
        for pfile in sorted(patches_dir.glob("*.json")):
            try:
                data = json.loads(pfile.read_text(encoding="utf-8"))
            except (OSError, json.JSONDecodeError) as exc:
                return {
                    "applied": 0,
                    "rolled_back": False,
                    "errors": [f"Invalid staged patch file {pfile.name}: {exc}"],
                    "commands": [],
                }
            if data.get("applied") is True:
                continue
            pending_files.append((pfile, data))

        if not pending_files:
            return {
                "applied": 0,
                "rolled_back": False,
                "errors": [],
                "commands": [],
                "message": "No pending staged changes.",
            }

        touched_paths: List[str] = []
        pending_commands: List[str] = []
        for _pfile, data in pending_files:
            for item in data.get("patches", []):
                touched_paths.append(item["path"])
            for item in data.get("files_to_create", []):
                touched_paths.append(item["path"])
            for item in data.get("files_to_edit", []):
                touched_paths.append(item["path"])
            for rel in data.get("files_to_delete", []):
                touched_paths.append(rel)
            for command in data.get("commands_to_run", []):
                if command not in pending_commands:
                    pending_commands.append(command)

        backup = self.file_ops.snapshot_files(sorted(set(touched_paths)))
        snap_path = session_dir / "rollback_snapshot.json"
        if not snap_path.exists():
            self.save_json(snap_path, backup)

        allow_overwrite = (
            approve_overwrites
            if approve_overwrites is not None
            else (not self.config.require_approval_for_overwrite)
        )
        allow_delete = approve_deletes or (not self.config.require_approval_for_delete)

        applied = 0
        errors: List[str] = []
        for _pfile, data in pending_files:
            for item in data.get("patches", []):
                try:
                    self.patch_manager.apply_patch(item["path"], item["unified_diff"])
                    applied += 1
                except PatchError as exc:
                    errors.append(str(exc))
            for item in data.get("files_to_create", []):
                try:
                    target = self.file_ops.resolve_safe_path(item["path"])
                    overwrite_ok = allow_overwrite
                    if target.exists() and not overwrite_ok:
                        overwrite_ok = self.approval_manager.request_approval(
                            f"overwrite existing file {item['path']}"
                        )
                    self.file_ops.create_file(item["path"], item["content"], overwrite=overwrite_ok)
                    applied += 1
                except (OSError, PathSafetyError, FileExistsError) as exc:
                    errors.append(str(exc))
            for item in data.get("files_to_edit", []):
                try:
                    self.file_ops.edit_file(
                        item["path"],
                        item["content"],
                        expected_original=item.get("expected_original"),
                    )
                    applied += 1
                except (OSError, ValueError, PathSafetyError) as exc:
                    errors.append(str(exc))
            for rel in data.get("files_to_delete", []):
                try:
                    self.file_ops.delete_file(rel, approved=allow_delete)
                    applied += 1
                except (OSError, PermissionError, PathSafetyError) as exc:
                    errors.append(str(exc))

        if errors:
            self.file_ops.restore_snapshot(backup)
            return {
                "applied": 0,
                "rolled_back": True,
                "errors": errors,
                "commands": [],
            }

        command_results = self._run_commands(session_dir, pending_commands) if pending_commands else []
        failed_commands = [c for c in command_results if c.exit_code != 0]
        if failed_commands:
            self.file_ops.restore_snapshot(backup)
            failed_errors = [
                f"Verification command failed (exit {c.exit_code}): {c.command}"
                for c in failed_commands
            ]
            return {
                "applied": 0,
                "rolled_back": True,
                "errors": failed_errors,
                "commands": [c.model_dump() for c in command_results],
            }

        for pfile, data in pending_files:
            data["applied"] = True
            self.save_json(pfile, data)

        return {
            "applied": applied,
            "rolled_back": False,
            "errors": [],
            "commands": [c.model_dump() for c in command_results],
        }

    def rollback_session(self, session_dir: Path) -> bool:
        snap_path = session_dir / "rollback_snapshot.json"
        if not snap_path.exists():
            return False
        snapshot = json.loads(snap_path.read_text(encoding="utf-8"))
        self.file_ops.restore_snapshot(snapshot)
        snap_path.unlink()
        # Allow the rolled-back changes to be reviewed and applied again.
        patches_dir = session_dir / "patches"
        if patches_dir.exists():
            for pfile in sorted(patches_dir.glob("*.json")):
                try:
                    data = json.loads(pfile.read_text(encoding="utf-8"))
                except (OSError, json.JSONDecodeError):
                    continue
                if data.get("applied") is True:
                    data["applied"] = False
                    self.save_json(pfile, data)
        return True

    def _dispatch_task(
        self,
        task: PlannedTask,
        snapshot: ProjectSnapshot,
    ) -> WorkerResponse:
        worker_cfg = self.config.workers.get(task.assigned_worker) or self.config.workers["developer"]
        extra_summary = f"Previous attempt failed validation: {task.last_error}" if task.last_error else ""
        requested_files = list(task.owned_files)
        if requested_files:
            for rel_path in snapshot.files:
                if _is_test_file(rel_path) and rel_path not in requested_files:
                    requested_files.append(rel_path)
        ctx = self.context_builder.build_context(
            snapshot,
            requested_files=requested_files or None,
            extra_summary=extra_summary,
        )
        return self.worker_client.send_chat(
            endpoint=worker_cfg,
            task_id=task.task_id,
            role=task.assigned_worker,
            system_prompt=_load_prompt(task.assigned_worker),
            project_context=ctx,
            task_description=task.description,
            acceptance_criteria=task.acceptance_criteria,
            owned_files=task.owned_files,
            forbidden_files=task.forbidden_files,
        )

    def _run_commands(self, session_dir: Path, commands: List[str]) -> List[CommandResult]:
        results: List[CommandResult] = []
        for idx, cmd in enumerate(commands, start=1):
            res = self.command_runner.run(cmd)
            results.append(res)
            self.save_json(session_dir / "command_logs" / f"cmd_{idx:03d}.json", res.model_dump())
        return results

    def _run_optional_role(
        self,
        role: str,
        health_by_id: Dict[str, WorkerHealth],
        snapshot: ProjectSnapshot,
        session_dir: Path,
        description: str,
        extra: Dict[str, Any],
    ) -> Optional[WorkerResponse]:
        h = health_by_id.get(role)
        if not h or h.status != "ready":
            return None
        try:
            resp = self.worker_client.send_chat(
                endpoint=self.config.workers[role],
                task_id=f"{role}-001",
                role=role,
                system_prompt=_load_prompt(role),
                project_context=self.context_builder.build_context(snapshot),
                task_description=description,
                extra=extra,
            )
            self.save_json(session_dir / "worker_reports" / f"{role}_report.json", resp.model_dump())
            return resp
        except WorkerClientError:
            return None

    def run(self, prompt: str) -> Dict[str, Any]:
        session_dir = self.init_session(prompt)
        snapshot = self.inspector.inspect()
        self.save_json(session_dir / "project_snapshot.json", snapshot.model_dump())

        health: List[WorkerHealth] = self.worker_client.check_all_health(self.config.workers)
        health_by_id = {h.worker_id: h for h in health}
        self.save_json(session_dir / "worker_health.json", [h.model_dump() for h in health])

        architect_health = health_by_id.get("architect")
        if architect_health is None or architect_health.status != "ready":
            report = (
                "# Run Report\n\n"
                "Status: **blocked** (Architect worker is not ready).\n\n"
                f"Architect status: `{architect_health.status if architect_health else 'missing'}`\n"
            )
            (session_dir / "final_report.md").write_text(report, encoding="utf-8")
            return {"session_dir": str(session_dir), "status": "blocked", "reason": "Architect unavailable"}

        try:
            plan = self.plan_tasks(prompt, snapshot, session_dir)
        except WorkerClientError as exc:
            report = (
                "# Run Report\n\n"
                "Status: **blocked** (Architect planning request failed).\n\n"
                f"Error: {exc}\n"
            )
            (session_dir / "final_report.md").write_text(report, encoding="utf-8")
            return {
                "session_dir": str(session_dir),
                "status": "blocked",
                "reason": f"Architect planning failed: {exc}",
            }
        if not plan.tasks:
            report = (
                "# Run Report\n\n"
                "Status: **blocked** (Architect did not return a usable task plan).\n\n"
                f"Architect summary: {plan.summary or 'none'}\n"
            )
            (session_dir / "final_report.md").write_text(report, encoding="utf-8")
            return {
                "session_dir": str(session_dir),
                "status": "blocked",
                "reason": "Architect did not return a usable plan",
            }

        queue = TaskQueue(plan.tasks)
        command_results: List[CommandResult] = []
        proposed_commands: List[str] = []
        reports: List[Dict[str, Any]] = []
        needs_human_approval = False

        while queue.has_incomplete():
            ready = queue.get_ready_tasks(max_parallel=self.config.max_parallel_tasks)
            if not ready:
                blocked = queue.mark_blocked_tasks("Dependency failed, missing, or cyclic.")
                if blocked:
                    reports.append({"status": "blocked", "task_ids": blocked})
                break

            for task in ready:
                queue.transition(task.task_id, TaskState.RUNNING)
                task.attempts += 1

            futures = {}
            with ThreadPoolExecutor(max_workers=max(1, len(ready))) as pool:
                for task in ready:
                    futures[pool.submit(self._dispatch_task, task, snapshot)] = task

                for fut in as_completed(futures):
                    task = futures[fut]
                    try:
                        resp = fut.result()
                    except WorkerClientError as exc:
                        queue.transition(task.task_id, TaskState.FAILED, error=str(exc))
                        reports.append({"task_id": task.task_id, "status": "failed", "error": str(exc)})
                        continue

                    queue.transition(task.task_id, TaskState.PROPOSED)
                    self.save_json(
                        session_dir
                        / "worker_reports"
                        / f"{_sanitize_identifier(task.task_id, 'task')}_{_sanitize_identifier(resp.worker_id, 'worker')}.json",
                        resp.model_dump(),
                    )
                    queue.transition(task.task_id, TaskState.VALIDATING)

                    if resp.status != "completed":
                        staged = {
                            "errors": [
                                f"Worker returned status '{resp.status}': {resp.summary or 'no summary'}"
                            ],
                            "commands_to_run": [],
                        }
                    else:
                        staged = self.stage_response_changes(
                            session_dir, task, resp, snapshot.git_commit
                        )

                    if staged["errors"]:
                        err_text = "; ".join(staged["errors"])
                        if task.attempts < self.config.max_repair_attempts:
                            queue.transition(task.task_id, TaskState.REJECTED, error=err_text)
                            queue.transition(task.task_id, TaskState.READY)
                        else:
                            queue.transition(task.task_id, TaskState.FAILED, error=err_text)
                        reports.append(
                            {"task_id": task.task_id, "status": "rejected", "errors": staged["errors"]}
                        )
                    else:
                        queue.transition(task.task_id, TaskState.ACCEPTED)
                        queue.transition(task.task_id, TaskState.MERGED)
                        if resp.needs_human_approval:
                            needs_human_approval = True
                        for command in staged["commands_to_run"]:
                            if command not in proposed_commands:
                                proposed_commands.append(command)
                        reports.append(
                            {"task_id": task.task_id, "status": "accepted", "summary": resp.summary}
                        )

        task_failures = [
            t for t in queue.all_tasks() if t.state in {TaskState.FAILED, TaskState.BLOCKED}
        ]
        reviewer_resp = self._run_optional_role(
            role="reviewer",
            health_by_id=health_by_id,
            snapshot=snapshot,
            session_dir=session_dir,
            description="Review the staged patches and reports for correctness, security, and regressions.",
            extra={"task_reports": reports, "proposed_commands": proposed_commands},
        )
        if reviewer_resp and reviewer_resp.needs_human_approval:
            needs_human_approval = True

        auto_apply_skipped = False
        auto_apply_message: Optional[str] = None
        auto_apply_outcome: Dict[str, Any] = {}
        if self.config.apply_mode == "auto":
            if task_failures:
                auto_apply_skipped = True
                auto_apply_message = "Auto-apply skipped because one or more tasks failed."
            elif needs_human_approval:
                auto_apply_skipped = True
                auto_apply_message = "Auto-apply skipped because changes were flagged for human approval."
            else:
                auto_apply_outcome = self.apply_staged_changes(session_dir, approve_deletes=True)
                command_results = [
                    CommandResult.model_validate(c)
                    for c in auto_apply_outcome.get("commands", [])
                ]
                if auto_apply_outcome.get("errors") or auto_apply_outcome.get("rolled_back"):
                    auto_apply_skipped = True
                    auto_apply_message = "Automatic apply or verification failed; changes were rolled back."
                    reports.append(
                        {
                            "status": "apply_failed",
                            "errors": auto_apply_outcome.get("errors", []),
                            "rolled_back": bool(auto_apply_outcome.get("rolled_back")),
                        }
                    )
                elif auto_apply_outcome.get("message"):
                    auto_apply_message = auto_apply_outcome["message"]
            if auto_apply_message:
                reports.append({"status": "auto_apply", "message": auto_apply_message})

        failed_cmds = [c for c in command_results if c.exit_code != 0]
        if failed_cmds:
            self._run_optional_role(
                role="debugger",
                health_by_id=health_by_id,
                snapshot=snapshot,
                session_dir=session_dir,
                description="Diagnose failed verification commands and propose minimal fixes.",
                extra={"failed_commands": [c.model_dump() for c in failed_cmds]},
            )

        self._run_optional_role(
            role="tester",
            health_by_id=health_by_id,
            snapshot=snapshot,
            session_dir=session_dir,
            description="Propose regression tests and evaluate verification command results.",
            extra={
                "command_results": [c.model_dump() for c in command_results],
                "pending_commands": proposed_commands if auto_apply_skipped else [],
                "apply_message": auto_apply_message,
            },
        )

        self.save_json(session_dir / "tasks.json", [t.model_dump() for t in queue.all_tasks()])

        if task_failures:
            final_status = "failed"
        elif self.config.apply_mode == "auto" and auto_apply_skipped:
            final_status = "needs_approval" if needs_human_approval else "failed"
        else:
            final_status = "completed"

        if self.config.apply_mode == "auto":
            pending_commands = proposed_commands if auto_apply_skipped else []
        else:
            pending_commands = proposed_commands
        summary_lines = [
            "# Final Run Report",
            "",
            f"- Session: `{session_dir.name}`",
            f"- Status: **{final_status}**",
            f"- Project type: `{snapshot.project_type}`",
            f"- Tasks planned: {len(plan.tasks)}",
            f"- Commands executed: {len(command_results)}",
            f"- Apply mode: `{self.config.apply_mode}`",
        ]
        if auto_apply_message:
            summary_lines.append(f"- Auto-apply note: {auto_apply_message}")
        if pending_commands:
            summary_lines.append(f"- Pending verification commands: {', '.join(f'`{c}`' for c in pending_commands)}")
        summary_lines.extend(["", "## Task Outcomes"])
        for t in queue.all_tasks():
            summary_lines.append(f"- `{t.task_id}` ({t.assigned_worker}): **{t.state.value}** — {t.title}")
        (session_dir / "final_report.md").write_text("\n".join(summary_lines) + "\n", encoding="utf-8")

        return {
            "session_dir": str(session_dir),
            "status": final_status,
            "apply_mode": self.config.apply_mode,
            "needs_human_approval": needs_human_approval,
            "pending_commands": pending_commands,
            "tasks": [t.model_dump() for t in queue.all_tasks()],
            "commands": [c.model_dump() for c in command_results],
            "reports": reports,
            "auto_apply": auto_apply_outcome,
        }
