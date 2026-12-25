"""Task queue state machine with dependency checks and file-ownership conflict detection."""

from __future__ import annotations

from typing import Dict, List, Set

from client.file_operations import normalize_rel_path
from client.schemas import PlannedTask, TaskState

ALLOWED_TRANSITIONS: Dict[TaskState, Set[TaskState]] = {
    TaskState.PENDING: {TaskState.READY, TaskState.BLOCKED, TaskState.FAILED},
    TaskState.READY: {TaskState.RUNNING, TaskState.BLOCKED, TaskState.FAILED},
    TaskState.RUNNING: {TaskState.PROPOSED, TaskState.FAILED},
    TaskState.PROPOSED: {TaskState.VALIDATING, TaskState.REJECTED, TaskState.FAILED},
    TaskState.VALIDATING: {TaskState.ACCEPTED, TaskState.REJECTED, TaskState.FAILED},
    TaskState.ACCEPTED: {TaskState.MERGED, TaskState.FAILED},
    TaskState.REJECTED: {TaskState.READY, TaskState.FAILED},
    TaskState.BLOCKED: set(),
    TaskState.MERGED: set(),
    TaskState.FAILED: set(),
}


class TaskQueueError(ValueError):
    """Raised on invalid task transitions, missing dependencies, or file-ownership conflicts."""


class TaskQueue:
    def __init__(self, tasks: List[PlannedTask] | None = None) -> None:
        self._tasks: Dict[str, PlannedTask] = {}
        if tasks:
            for task in tasks:
                self.add_task(task)

    def add_task(self, task: PlannedTask) -> None:
        if task.task_id in self._tasks:
            raise TaskQueueError(f"Duplicate task ID: {task.task_id}")
        self._tasks[task.task_id] = task

    def get(self, task_id: str) -> PlannedTask:
        if task_id not in self._tasks:
            raise TaskQueueError(f"Unknown task ID: {task_id}")
        return self._tasks[task_id]

    def all_tasks(self) -> List[PlannedTask]:
        return list(self._tasks.values())

    def transition(self, task_id: str, new_state: TaskState, error: str | None = None) -> PlannedTask:
        task = self.get(task_id)
        if new_state not in ALLOWED_TRANSITIONS[task.state]:
            raise TaskQueueError(
                f"Invalid state transition for {task_id}: {task.state.value} -> {new_state.value}"
            )
        task.state = new_state
        if error is not None:
            task.last_error = error
        return task

    def detect_ownership_conflicts(self, candidate_tasks: List[PlannedTask]) -> List[str]:
        """Return conflict descriptions if two tasks in the same batch own the same file."""
        owners: Dict[str, str] = {}
        conflicts: List[str] = []
        for task in candidate_tasks:
            for path in task.owned_files:
                norm = normalize_rel_path(path)
                if norm in owners and owners[norm] != task.task_id:
                    conflicts.append(
                        f"File '{norm}' is owned by both '{owners[norm]}' and '{task.task_id}'."
                    )
                else:
                    owners[norm] = task.task_id
        return conflicts

    def get_ready_tasks(self, max_parallel: int = 2) -> List[PlannedTask]:
        """Return up to max_parallel tasks whose dependencies are merged and have non-overlapping files.

        Tasks with empty `owned_files` are treated as exclusive so two unspecified tasks
        never run in parallel and overwrite each other's changes.
        """
        max_parallel = max(1, max_parallel)
        done_ids = {t.task_id for t in self._tasks.values() if t.state == TaskState.MERGED}
        active_tasks = [
            t
            for t in self._tasks.values()
            if t.state in {TaskState.RUNNING, TaskState.PROPOSED, TaskState.VALIDATING, TaskState.ACCEPTED}
        ]
        if any(not t.owned_files for t in active_tasks):
            return []

        running_owned: Set[str] = set()
        for t in active_tasks:
            running_owned.update(normalize_rel_path(p) for p in t.owned_files)

        selected: List[PlannedTask] = []
        batch_owned = set(running_owned)
        for task in self._tasks.values():
            if task.state not in {TaskState.PENDING, TaskState.READY}:
                continue
            if not all(dep in done_ids for dep in task.depends_on):
                continue
            if not task.owned_files:
                if selected or active_tasks:
                    continue
                if task.state == TaskState.PENDING:
                    self.transition(task.task_id, TaskState.READY)
                selected.append(task)
                break
            normalized = {normalize_rel_path(p) for p in task.owned_files}
            if batch_owned.intersection(normalized):
                continue
            if task.state == TaskState.PENDING:
                self.transition(task.task_id, TaskState.READY)
            selected.append(task)
            batch_owned.update(normalized)
            if len(selected) >= max_parallel:
                break
        return selected


    def mark_blocked_tasks(self, reason: str = "Dependency failed, missing, or cyclic.") -> List[str]:
        """Transition any remaining PENDING/READY tasks to BLOCKED."""
        blocked_ids: List[str] = []
        for task in self._tasks.values():
            if task.state in {TaskState.PENDING, TaskState.READY}:
                self.transition(task.task_id, TaskState.BLOCKED, error=reason)
                blocked_ids.append(task.task_id)
        return blocked_ids

    def has_incomplete(self) -> bool:
        return any(
            t.state not in {TaskState.MERGED, TaskState.FAILED, TaskState.BLOCKED}
            for t in self._tasks.values()
        )
