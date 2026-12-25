"""FastAPI worker service deployed on each GitHub Actions runner."""

from __future__ import annotations

import asyncio
import json
import os
from collections import OrderedDict
from typing import Any, Dict

from fastapi import Depends, FastAPI, HTTPException, Request, status
from fastapi.responses import JSONResponse
from pydantic import ValidationError

from server.auth import verify_bearer_token
from server.ollama_client import OllamaClient, OllamaError
from server.schemas import (
    CancelRequest,
    CancelResponse,
    ChatRequest,
    ValidateRequest,
    ValidateResponse,
    WorkerMetadata,
    WorkerResponse,
)

MAX_REQUEST_BYTES = int(os.environ.get("MAX_REQUEST_BYTES", str(2 * 1024 * 1024)))
MAX_CONCURRENCY = int(os.environ.get("MAX_CONCURRENCY", "1"))
MAX_CANCELLED_IDS = 1000
WORKER_ID = os.environ.get("WORKER_ID", "worker")
WORKER_ROLE = os.environ.get("WORKER_ROLE", WORKER_ID)
OLLAMA_MODEL = os.environ.get("OLLAMA_MODEL", "qwen2.5-coder:3b-instruct-q4_K_M")
OLLAMA_HOST = os.environ.get("OLLAMA_HOST", "http://127.0.0.1:11434")

app = FastAPI(title="Distributed Coding Agent Worker API", version="0.1.0")
_semaphore = asyncio.Semaphore(max(1, MAX_CONCURRENCY))
_cancelled_requests: "OrderedDict[str, None]" = OrderedDict()
_ollama = OllamaClient(base_url=OLLAMA_HOST, model=OLLAMA_MODEL)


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
    }
    return JSONResponse(
        status_code=status.HTTP_200_OK if ready else status.HTTP_503_SERVICE_UNAVAILABLE,
        content=payload,
    )


@app.get("/v1/worker", response_model=WorkerMetadata)
async def worker_info(_token: str = Depends(verify_bearer_token)) -> WorkerMetadata:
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
    _token: str = Depends(verify_bearer_token),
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
    _token: str = Depends(verify_bearer_token),
) -> CancelResponse:
    _mark_cancelled(body.request_id)
    return CancelResponse(
        request_id=body.request_id,
        cancelled=True,
        detail="Request marked for cancellation.",
    )


@app.post("/v1/chat", response_model=WorkerResponse)
async def chat(
    req: ChatRequest,
    _token: str = Depends(verify_bearer_token),
) -> WorkerResponse:
    if _consume_cancelled(req.request_id):
        return WorkerResponse(
            request_id=req.request_id,
            worker_id=WORKER_ID,
            task_id=req.task_id,
            status="rejected",
            summary="Request was cancelled before inference started.",
        )

    messages = []
    if req.system_prompt:
        messages.append({"role": "system", "content": req.system_prompt})
    messages.append({"role": "user", "content": _build_user_prompt(req)})

    async with _semaphore:
        # Re-check cancellation in case /v1/cancel arrived while queued for the semaphore.
        if _consume_cancelled(req.request_id):
            return WorkerResponse(
                request_id=req.request_id,
                worker_id=WORKER_ID,
                task_id=req.task_id,
                status="rejected",
                summary="Request was cancelled while waiting in queue.",
            )
        try:
            raw_content = await _ollama.chat(
                messages=messages,
                json_mode=(req.response_format == "json"),
                max_tokens=req.max_tokens,
            )
        except OllamaError as exc:
            raise HTTPException(
                status_code=status.HTTP_502_BAD_GATEWAY,
                detail=str(exc),
            ) from exc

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
