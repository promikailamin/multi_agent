"""FastAPI worker service deployed on each GitHub Actions runner."""

from __future__ import annotations

import asyncio
import json
import os
import uuid
from collections import OrderedDict
from typing import Any, Dict

from fastapi import FastAPI, HTTPException, Request, status
from fastapi.responses import JSONResponse
from pydantic import ValidationError

from server.ollama_client import OllamaClient, OllamaError
from server.schemas import (
    CancelRequest,
    CancelResponse,
    ChatJobStatus,
    ChatRequest,
    GenerateJobStatus,
    GenerateRequest,
    ValidateRequest,
    ValidateResponse,
    WorkerMetadata,
    WorkerResponse,
)

MAX_REQUEST_BYTES = int(os.environ.get("MAX_REQUEST_BYTES", str(2 * 1024 * 1024)))
MAX_CONCURRENCY = int(os.environ.get("MAX_CONCURRENCY", "1"))
MAX_CANCELLED_IDS = 1000
MAX_JOBS = int(os.environ.get("MAX_JOBS", "200"))
WORKER_ID = os.environ.get("WORKER_ID", "worker")
WORKER_ROLE = os.environ.get("WORKER_ROLE", WORKER_ID)
OLLAMA_MODEL = os.environ.get("OLLAMA_MODEL", "qwen2.5-coder:3b-instruct-q4_K_M")
OLLAMA_HOST = os.environ.get("OLLAMA_HOST", "http://127.0.0.1:11434")
CONTEXT_LENGTH = int(os.environ.get("OLLAMA_CONTEXT_LENGTH") or "8192")
# How long a streamed reply may stay silent (slow CPU prompt reading counts).
STREAM_TIMEOUT = float(os.environ.get("OLLAMA_STREAM_TIMEOUT") or "1800")


def _keep_alive_value(raw: str) -> Any:
    """Ollama accepts durations ("24h") or plain numbers (-1 keeps the model loaded)."""
    try:
        return int(raw)
    except ValueError:
        return raw


KEEP_ALIVE = _keep_alive_value(os.environ.get("OLLAMA_KEEP_ALIVE") or "24h")

app = FastAPI(title="Distributed Coding Agent Worker API", version="0.1.0")
_semaphore = asyncio.Semaphore(max(1, MAX_CONCURRENCY))
_cancelled_requests: "OrderedDict[str, None]" = OrderedDict()
_jobs: "OrderedDict[str, Dict[str, Any]]" = OrderedDict()
_generate_jobs: "OrderedDict[str, Dict[str, Any]]" = OrderedDict()
_ollama = OllamaClient(
    base_url=OLLAMA_HOST,
    model=OLLAMA_MODEL,
    num_ctx=CONTEXT_LENGTH,
    keep_alive=KEEP_ALIVE,
    stream_timeout_seconds=STREAM_TIMEOUT,
)


def _mark_cancelled(request_id: str) -> None:
    _cancelled_requests[request_id] = None
    _cancelled_requests.move_to_end(request_id)
    while len(_cancelled_requests) > MAX_CANCELLED_IDS:
        _cancelled_requests.popitem(last=False)


def _consume_cancelled(request_id: str) -> bool:
    if request_id not in _cancelled_requests:
        return False
    del _cancelled_requests[request_id]
    return True


def _extract_json_object(raw_text: str) -> Dict[str, Any]:
    """Parse JSON directly or decode the first valid JSON object using raw_decode."""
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
    raise ValueError("Response did not contain a valid JSON object.")


def _build_user_prompt(req: ChatRequest) -> str:
    payload = {
        "task_id": req.task_id,
        "role": req.role,
        "project_context": req.project_context.model_dump(),
        "task": req.task.model_dump(),
        "required_response_keys": [
            "worker_id",
            "task_id",
            "status",
            "summary",
            "assumptions",
            "tasks",
            "files_to_create",
            "files_to_edit",
            "files_to_delete",
            "patches",
            "commands_to_run",
            "tests_to_add",
            "risks",
            "needs_human_approval",
        ],
    }
    return json.dumps(payload, indent=2)


@app.middleware("http")
async def enforce_request_size(request: Request, call_next):
    content_length = request.headers.get("content-length")
    if content_length:
        try:
            if int(content_length) > MAX_REQUEST_BYTES:
                return JSONResponse(
                    status_code=413,
                    content={"detail": "Request payload exceeds configured size limit."},
                )
        except ValueError:
            return JSONResponse(
                status_code=status.HTTP_400_BAD_REQUEST,
                content={"detail": "Invalid Content-Length header."},
            )
    elif request.method in {"POST", "PUT", "PATCH"}:
        body = await request.body()
        if len(body) > MAX_REQUEST_BYTES:
            return JSONResponse(
                status_code=413,
                content={"detail": "Request payload exceeds configured size limit."},
            )
    return await call_next(request)


@app.get("/health")
async def health():
    ollama_status = await _ollama.health()
    ready = bool(ollama_status.get("reachable") and ollama_status.get("model_loaded"))
    payload = {
        "status": "ok" if ready else "degraded",
        "worker_id": WORKER_ID,
        "role": WORKER_ROLE,
        "model": OLLAMA_MODEL,
        "ollama": ollama_status,
        "context_length": CONTEXT_LENGTH,
        "features": ["generate"],
    }
    return JSONResponse(
        status_code=status.HTTP_200_OK if ready else status.HTTP_503_SERVICE_UNAVAILABLE,
        content=payload,
    )


@app.get("/v1/worker", response_model=WorkerMetadata)
async def worker_info() -> WorkerMetadata:
    ollama_status = await _ollama.health()
    ready = bool(ollama_status.get("reachable") and ollama_status.get("model_loaded"))
    return WorkerMetadata(
        worker_id=WORKER_ID,
        role=WORKER_ROLE,
        model=OLLAMA_MODEL,
        ollama_host=OLLAMA_HOST,
        max_concurrency=MAX_CONCURRENCY,
        status="ready" if ready else "degraded",
    )


@app.post("/v1/validate", response_model=ValidateResponse)
async def validate_response(
    body: ValidateRequest,
) -> ValidateResponse:
    try:
        normalized = WorkerResponse.model_validate(body.payload)
        return ValidateResponse(valid=True, normalized=normalized)
    except ValidationError as exc:
        errors = [f"{'.'.join(str(p) for p in e['loc'])}: {e['msg']}" for e in exc.errors()]
        return ValidateResponse(valid=False, errors=errors)


@app.post("/v1/cancel", response_model=CancelResponse)
async def cancel_request(
    body: CancelRequest,
) -> CancelResponse:
    _mark_cancelled(body.request_id)
    # Streaming jobs can be interrupted mid-generation, which frees the model.
    for job in _generate_jobs.values():
        if job["request_id"] == body.request_id and job["status"] in {"queued", "running"}:
            job["status"] = "cancelled"
            job["task"].cancel()
    return CancelResponse(
        request_id=body.request_id,
        cancelled=True,
        detail="Request marked for cancellation.",
    )


def _cancelled_response(req: ChatRequest, reason: str) -> WorkerResponse:
    return WorkerResponse(
        request_id=req.request_id,
        worker_id=WORKER_ID,
        task_id=req.task_id,
        status="rejected",
        summary=f"Request was cancelled {reason}.",
    )


def _parse_chat_result(req: ChatRequest, raw_content: str) -> WorkerResponse:
    if req.response_format == "text":
        return WorkerResponse(
            request_id=req.request_id,
            worker_id=WORKER_ID,
            task_id=req.task_id,
            status="completed",
            summary=raw_content[:2000],
            raw_output=raw_content,
        )

    try:
        parsed = _extract_json_object(raw_content)
        # Server-controlled identity fields always win over model-generated values.
        parsed["request_id"] = req.request_id
        parsed["worker_id"] = WORKER_ID
        parsed["task_id"] = req.task_id
        parsed.setdefault("raw_output", raw_content[:8000])
        return WorkerResponse.model_validate(parsed)
    except (ValueError, json.JSONDecodeError, ValidationError) as exc:
        return WorkerResponse(
            request_id=req.request_id,
            worker_id=WORKER_ID,
            task_id=req.task_id,
            status="needs_revision",
            summary=f"Worker produced invalid structured JSON: {exc}",
            risks=[str(exc)],
            raw_output=raw_content[:4000],
        )


async def _perform_chat(req: ChatRequest) -> WorkerResponse:
    if _consume_cancelled(req.request_id):
        return _cancelled_response(req, "before inference started")

    messages = []
    if req.system_prompt:
        messages.append({"role": "system", "content": req.system_prompt})
    messages.append({"role": "user", "content": _build_user_prompt(req)})

    async with _semaphore:
        # Re-check cancellation in case /v1/cancel arrived while queued for the semaphore.
        if _consume_cancelled(req.request_id):
            return _cancelled_response(req, "while waiting in queue")
        raw_content = await _ollama.chat(
            messages=messages,
            json_mode=(req.response_format == "json"),
            max_tokens=req.max_tokens,
        )
    return _parse_chat_result(req, raw_content)


def _job_snapshot(job: Dict[str, Any]) -> Dict[str, Any]:
    return {
        "job_id": job["job_id"],
        "status": job["status"],
        "worker_id": job["worker_id"],
        "task_id": job["task_id"],
        "response": job["response"],
        "error": job["error"],
    }


def _prune_jobs() -> None:
    while len(_jobs) > MAX_JOBS:
        finished_id = next(
            (
                job_id
                for job_id, job in _jobs.items()
                if job["status"] in {"completed", "failed", "cancelled"}
            ),
            None,
        )
        if finished_id is None:
            break
        del _jobs[finished_id]


async def _run_chat_job(job_id: str, req: ChatRequest) -> None:
    job = _jobs.get(job_id)
    if job is None:
        return
    job["status"] = "running"
    try:
        response = await _perform_chat(req)
    except OllamaError as exc:
        job["status"] = "failed"
        job["error"] = str(exc)
    except Exception as exc:  # Keep jobs from getting stuck in a running state.
        job["status"] = "failed"
        job["error"] = f"Unexpected worker error: {exc}"
    else:
        job["response"] = response.model_dump()
        job["status"] = "completed"


@app.post("/v1/jobs", response_model=ChatJobStatus, status_code=status.HTTP_202_ACCEPTED)
async def create_chat_job(
    req: ChatRequest,
) -> ChatJobStatus:
    """Queue an inference request so Cloudflare never waits on a multi-minute CPU generation."""
    job_id = f"job-{uuid.uuid4().hex[:12]}"
    job: Dict[str, Any] = {
        "job_id": job_id,
        "status": "queued",
        "worker_id": WORKER_ID,
        "task_id": req.task_id,
        "response": None,
        "error": None,
    }
    _jobs[job_id] = job
    _prune_jobs()
    job["task"] = asyncio.create_task(_run_chat_job(job_id, req))
    return ChatJobStatus(**_job_snapshot(job))


@app.get("/v1/jobs/{job_id}", response_model=ChatJobStatus)
async def get_chat_job(
    job_id: str,
) -> ChatJobStatus:
    job = _jobs.get(job_id)
    if job is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="Job not found or expired.",
        )
    return ChatJobStatus(**_job_snapshot(job))


@app.post("/v1/chat", response_model=WorkerResponse)
async def chat(
    req: ChatRequest,
) -> WorkerResponse:
    try:
        return await _perform_chat(req)
    except OllamaError as exc:
        raise HTTPException(
            status_code=status.HTTP_502_BAD_GATEWAY,
            detail=str(exc),
        ) from exc


def _generate_snapshot(job: Dict[str, Any]) -> GenerateJobStatus:
    return GenerateJobStatus(**{key: job[key] for key in GenerateJobStatus.model_fields})


async def _run_generate_job(job_id: str, req: GenerateRequest) -> None:
    job = _generate_jobs.get(job_id)
    if job is None:
        return

    def _on_chunk(piece: str) -> None:
        job["chars"] += len(piece)

    try:
        async with _semaphore:
            if job["status"] == "cancelled":
                return
            job["status"] = "running"
            result = await _ollama.chat_stream(
                messages=[m.model_dump() for m in req.messages],
                json_mode=req.json_mode,
                max_tokens=req.max_tokens,
                temperature=req.temperature,
                on_chunk=_on_chunk,
            )
    except asyncio.CancelledError:
        job["status"] = "cancelled"
    except OllamaError as exc:
        job["status"] = "failed"
        job["error"] = str(exc)
    except Exception as exc:  # Keep jobs from getting stuck in a running state.
        job["status"] = "failed"
        job["error"] = f"Unexpected worker error: {exc}"
    else:
        job.update(result)
        job["status"] = "completed"


@app.post("/v1/generate", response_model=GenerateJobStatus, status_code=status.HTTP_202_ACCEPTED)
async def create_generate_job(req: GenerateRequest) -> GenerateJobStatus:
    """Queue a raw chat completion; poll it to stay under Cloudflare's request timeout."""
    job_id = f"gen-{uuid.uuid4().hex[:12]}"
    job: Dict[str, Any] = {
        "job_id": job_id,
        "request_id": req.request_id,
        "status": "queued",
        "worker_id": WORKER_ID,
        "chars": 0,
        "content": None,
        "done_reason": None,
        "prompt_tokens": None,
        "output_tokens": None,
        "error": None,
    }
    _generate_jobs[job_id] = job
    while len(_generate_jobs) > MAX_JOBS:
        finished = next(
            (k for k, v in _generate_jobs.items() if v["status"] not in {"queued", "running"}), None
        )
        if finished is None:
            break
        del _generate_jobs[finished]
    job["task"] = asyncio.create_task(_run_generate_job(job_id, req))
    return _generate_snapshot(job)


@app.get("/v1/generate/{job_id}", response_model=GenerateJobStatus)
async def get_generate_job(job_id: str) -> GenerateJobStatus:
    job = _generate_jobs.get(job_id)
    if job is None:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Job not found or expired.")
    return _generate_snapshot(job)
