"""Pydantic schemas for the remote worker HTTP API."""

from __future__ import annotations

from typing import Any, Dict, List, Literal, Optional

from pydantic import BaseModel, Field


class RelevantFile(BaseModel):
    path: str
    content: str


class ProjectContext(BaseModel):
    project_summary: str = ""
    project_type: Optional[str] = None
    git_commit: Optional[str] = None
    directory_tree: Optional[str] = None
    relevant_files: List[RelevantFile] = Field(default_factory=list)


class TaskSpec(BaseModel):
    description: str
    acceptance_criteria: List[str] = Field(default_factory=list)
    owned_files: List[str] = Field(default_factory=list)
    forbidden_files: List[str] = Field(default_factory=list)
    extra: Dict[str, Any] = Field(default_factory=dict)


class ChatJobStatus(BaseModel):
    job_id: str
    status: Literal["queued", "running", "completed", "failed", "cancelled"]
    worker_id: str
    task_id: str
    response: Optional[WorkerResponse] = None
    error: Optional[str] = None


class ChatRequest(BaseModel):
    request_id: str
    task_id: str
    role: str
    system_prompt: str = ""
    project_context: ProjectContext = Field(default_factory=ProjectContext)
    task: TaskSpec
    response_format: Literal["json", "text"] = "json"
    max_tokens: Optional[int] = Field(default=None, ge=64, le=8192)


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


class WorkerMetadata(BaseModel):
    worker_id: str
    role: str
    model: str
    ollama_host: str
    max_concurrency: int = 1
    status: str = "ready"


class ValidateRequest(BaseModel):
    payload: Dict[str, Any]


class ValidateResponse(BaseModel):
    valid: bool
    errors: List[str] = Field(default_factory=list)
    normalized: Optional[WorkerResponse] = None


class CancelRequest(BaseModel):
    request_id: str


class CancelResponse(BaseModel):
    request_id: str
    cancelled: bool
    detail: str = ""


class ChatMessage(BaseModel):
    role: Literal["system", "user", "assistant"]
    content: str


class GenerateRequest(BaseModel):
    """Raw multi-turn chat used by the interactive multi-agent CLI."""

    request_id: str
    messages: List[ChatMessage] = Field(min_length=1, max_length=400)
    json_mode: bool = False
    max_tokens: Optional[int] = Field(default=None, ge=16, le=8192)
    temperature: Optional[float] = Field(default=None, ge=0.0, le=2.0)


class GenerateJobStatus(BaseModel):
    job_id: str
    status: Literal["queued", "running", "completed", "failed", "cancelled"]
    worker_id: str
    chars: int = 0
    content: Optional[str] = None
    done_reason: Optional[str] = None
    prompt_tokens: Optional[int] = None
    output_tokens: Optional[int] = None
    error: Optional[str] = None
