"""Pydantic schemas shared by the client orchestrator."""

from __future__ import annotations

from enum import Enum
from typing import Any, Dict, List, Literal, Optional

from pydantic import BaseModel, Field


class TaskState(str, Enum):
    PENDING = "PENDING"
    READY = "READY"
    RUNNING = "RUNNING"
    PROPOSED = "PROPOSED"
    VALIDATING = "VALIDATING"
    ACCEPTED = "ACCEPTED"
    REJECTED = "REJECTED"
    MERGED = "MERGED"
    BLOCKED = "BLOCKED"
    FAILED = "FAILED"


class FileOperation(BaseModel):
    path: str
    content: str = ""
    expected_original: Optional[str] = None
    destination: Optional[str] = None


class PatchProposal(BaseModel):
    path: str
    unified_diff: str
    base_commit: Optional[str] = None


class WorkerResponse(BaseModel):
    request_id: str = ""
    worker_id: str
    task_id: str
    status: Literal["completed", "failed", "needs_revision", "rejected"] = "completed"
    summary: str = ""
    assumptions: List[str] = Field(default_factory=list)
    tasks: List[Dict[str, Any]] = Field(default_factory=list)
    files_to_create: List[FileOperation] = Field(default_factory=list)
    files_to_edit: List[FileOperation] = Field(default_factory=list)
    files_to_delete: List[str] = Field(default_factory=list)
    patches: List[PatchProposal] = Field(default_factory=list)
    commands_to_run: List[str] = Field(default_factory=list)
    tests_to_add: List[str] = Field(default_factory=list)
    risks: List[str] = Field(default_factory=list)
    needs_human_approval: bool = False
    raw_output: Optional[str] = None


class PlannedTask(BaseModel):
    task_id: str
    title: str
    description: str
    assigned_worker: Literal["developer", "worker", "debugger", "tester", "reviewer"] = "worker"
    depends_on: List[str] = Field(default_factory=list)
    owned_files: List[str] = Field(default_factory=list)
    forbidden_files: List[str] = Field(default_factory=list)
    acceptance_criteria: List[str] = Field(default_factory=list)
    state: TaskState = TaskState.PENDING
    base_commit: Optional[str] = None
    attempts: int = 0
    last_error: Optional[str] = None


class ExecutionPlan(BaseModel):
    summary: str = ""
    tasks: List[PlannedTask] = Field(default_factory=list)
    assumptions: List[str] = Field(default_factory=list)
    risks: List[str] = Field(default_factory=list)


class WorkerHealth(BaseModel):
    worker_id: str
    url: str
    expected_model: str
    reported_model: Optional[str] = None
    status: Literal["ready", "offline", "stale", "degraded", "unconfigured", "auth_failed"]
    detail: str = ""


class CommandResult(BaseModel):
    command: str
    cwd: str
    exit_code: int
    stdout: str
    stderr: str
    timed_out: bool = False
    allowed: bool = True


class ProjectSnapshot(BaseModel):
    root: str
    project_type: str
    git_commit: Optional[str] = None
    git_status: str = ""
    manifests: List[str] = Field(default_factory=list)
    files: List[str] = Field(default_factory=list)
    readme_summary: str = ""
    tree: str = ""
    metadata: Dict[str, Any] = Field(default_factory=dict)
