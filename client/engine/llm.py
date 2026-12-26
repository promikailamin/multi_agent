"""Model backends: the project's tunnel workers, or a plain Ollama server."""

from __future__ import annotations

import json
import queue
import threading
import time
import uuid
from dataclasses import dataclass
from typing import Any, Callable, Dict, List, Optional

import httpx

Message = Dict[str, str]
ProgressFn = Callable[[int], None]


class Cancelled(Exception):
    """The user interrupted the run."""


class LLMError(RuntimeError):
    """A model endpoint could not produce a reply."""


class LLMStalled(LLMError):
    """The model was reachable but produced nothing for too long."""


@dataclass
class Generation:
    text: str
    truncated: bool = False
    prompt_tokens: Optional[int] = None
    output_tokens: Optional[int] = None
    seconds: float = 0.0


def check_cancel(cancel: Optional[threading.Event]) -> None:
    if cancel is not None and cancel.is_set():
        raise Cancelled()


def _pause(seconds: float, cancel: Optional[threading.Event]) -> None:
    if seconds <= 0:
        check_cancel(cancel)
    elif cancel is None:
        time.sleep(seconds)
    elif cancel.wait(seconds):
        raise Cancelled()


class WorkerBackend:
    """Talks to ``server.worker_api`` through a Cloudflare tunnel using background jobs.

    A slow model is waited for as long as it is alive. It is only given up on
    after ``stall_timeout`` seconds without any new output (0 = never), or when
    the worker stays unreachable for ``lost_contact_timeout`` seconds.
    """

    def __init__(
        self,
        url: str,
        stall_timeout: float = 1800.0,
        poll_interval: float = 1.0,
        legacy: bool = False,
        client_factory: Callable[..., httpx.Client] = httpx.Client,
        lost_contact_timeout: float = 120.0,
    ) -> None:
        self.url = url.rstrip("/")
        self.stall_timeout = stall_timeout
        self.lost_contact_timeout = lost_contact_timeout
        self.poll_interval = poll_interval
        # Older workers only expose the structured /v1/jobs API.
        self.legacy = legacy
        self._client_factory = client_factory

    def generate(
        self,
        messages: List[Message],
        *,
        json_mode: bool = False,
        max_tokens: int = 2048,
        temperature: float = 0.2,
        cancel: Optional[threading.Event] = None,
        on_progress: Optional[ProgressFn] = None,
    ) -> Generation:
        check_cancel(cancel)
        request_id = f"req-{uuid.uuid4().hex[:12]}"
        with self._client_factory(timeout=60.0) as client:
            if not self.legacy:
                payload = {
                    "request_id": request_id,
                    "messages": messages,
                    "json_mode": json_mode,
                    "max_tokens": max(16, min(max_tokens, 8192)),
                    "temperature": temperature,
                }
                resp = self._submit(client, "/v1/generate", payload, cancel)
                if resp.status_code not in {404, 405}:
                    state = self._poll(client, "/v1/generate", resp, request_id, cancel, on_progress)
                    return Generation(
                        text=str(state.get("content") or ""),
                        truncated=state.get("done_reason") == "length",
                        prompt_tokens=state.get("prompt_tokens"),
                        output_tokens=state.get("output_tokens"),
                    )
                self.legacy = True
            return self._generate_legacy(client, messages, json_mode, max_tokens, request_id, cancel)

    def _generate_legacy(
        self,
        client: httpx.Client,
        messages: List[Message],
        json_mode: bool,
        max_tokens: int,
        request_id: str,
        cancel: Optional[threading.Event],
    ) -> Generation:
        system = "\n\n".join(m["content"] for m in messages if m["role"] == "system")
        dialogue = "\n\n".join(
            f"### {m['role'].upper()}\n{m['content']}" for m in messages if m["role"] != "system"
        )
        payload = {
            "request_id": request_id,
            "task_id": request_id,
            "role": "agent",
            "system_prompt": system,
            "project_context": {},
            "task": {"description": f"{dialogue}\n\n### ASSISTANT (write your next reply only)"},
            "response_format": "json" if json_mode else "text",
            "max_tokens": max(64, min(max_tokens, 8192)),
        }
        resp = self._submit(client, "/v1/jobs", payload, cancel)
        state = self._poll(client, "/v1/jobs", resp, request_id, cancel, None)
        body = state.get("response") or {}
        return Generation(text=str(body.get("raw_output") or body.get("summary") or ""))

    def _submit(
        self,
        client: httpx.Client,
        path: str,
        payload: Dict[str, Any],
        cancel: Optional[threading.Event],
    ) -> httpx.Response:
        last = ""
        for attempt in range(3):
            check_cancel(cancel)
            try:
                resp = client.post(f"{self.url}{path}", json=payload)
            except httpx.HTTPError as exc:
                last = str(exc) or type(exc).__name__
            else:
                if resp.status_code < 500:
                    return resp
                last = f"HTTP {resp.status_code}"
            if attempt < 2:
                _pause(min(2.0 * (attempt + 1), self.poll_interval * 4), cancel)
        raise LLMError(f"Could not reach {self.url}: {last}")

    def _poll(
        self,
        client: httpx.Client,
        path: str,
        submitted: httpx.Response,
        request_id: str,
        cancel: Optional[threading.Event],
        on_progress: Optional[ProgressFn],
    ) -> Dict[str, Any]:
        if submitted.status_code >= 400:
            raise LLMError(f"Worker rejected the request (HTTP {submitted.status_code}): {submitted.text[:300]}")
        try:
            job_id = str(submitted.json()["job_id"])
        except (ValueError, KeyError, TypeError) as exc:
            raise LLMError("Worker returned an invalid job submission.") from exc

        last_contact = last_change = time.monotonic()
        seen: tuple = ()
        errors = 0
        while True:
            if cancel is not None and cancel.is_set():
                self._cancel_remote(client, request_id)
                raise Cancelled()
            try:
                resp = client.get(f"{self.url}{path}/{job_id}")
                if resp.status_code == 404:
                    raise LLMError("The worker no longer has this job (it may have restarted).")
                resp.raise_for_status()
                state = resp.json()
                status = state.get("status")
                chars = int(state.get("chars") or 0)
                errors, last_contact = 0, time.monotonic()
            except (httpx.HTTPError, ValueError, TypeError, AttributeError) as exc:
                # Quick Tunnels drop requests now and then; the job keeps running.
                errors += 1
                silent = time.monotonic() - last_contact
                if errors > 1 and silent >= self.lost_contact_timeout:
                    self._cancel_remote(client, request_id)
                    raise LLMError(f"Lost contact with {self.url} for {silent:.0f}s: {exc}") from exc
                _pause_quietly(self.poll_interval * min(errors, 5), cancel)
                continue

            if on_progress is not None:
                on_progress(chars)
            if status == "completed":
                return state
            if status in {"failed", "cancelled"}:
                raise LLMError(f"Worker job {status}: {state.get('error') or 'no detail'}")
            if status not in {"queued", "running"}:
                raise LLMError(f"Worker returned unexpected job status {status!r}.")
            if (status, chars) != seen:
                seen, last_change = (status, chars), time.monotonic()
            elif self.stall_timeout > 0 and time.monotonic() - last_change >= self.stall_timeout:
                self._cancel_remote(client, request_id)
                raise LLMStalled(f"No new output from {self.url} for {self.stall_timeout:.0f}s.")
            _pause_quietly(self.poll_interval, cancel)

    def _cancel_remote(self, client: httpx.Client, request_id: str) -> None:
        try:
            client.post(f"{self.url}/v1/cancel", json={"request_id": request_id}, timeout=5.0)
        except httpx.HTTPError:
            pass


def _pause_quietly(seconds: float, cancel: Optional[threading.Event]) -> None:
    """Sleep but let the caller handle cancellation (so it can tell the worker)."""
    if cancel is None:
        time.sleep(seconds)
    else:
        cancel.wait(seconds)


class OllamaBackend:
    """Talks to an Ollama server directly, for models hosted outside the workflow."""

    def __init__(
        self,
        url: str,
        model: str,
        context_length: int = 8192,
        stall_timeout: float = 1800.0,
        client_factory: Callable[..., httpx.Client] = httpx.Client,
    ) -> None:
        self.url = url.rstrip("/")
        self.model = model
        self.context_length = context_length
        self.stall_timeout = stall_timeout
        self.legacy = False
        self._client_factory = client_factory

    def generate(
        self,
        messages: List[Message],
        *,
        json_mode: bool = False,
        max_tokens: int = 2048,
        temperature: float = 0.2,
        cancel: Optional[threading.Event] = None,
        on_progress: Optional[ProgressFn] = None,
    ) -> Generation:
        check_cancel(cancel)
        payload: Dict[str, Any] = {
            "model": self.model,
            "messages": messages,
            "stream": True,
            "options": {
                "num_ctx": self.context_length,
                "num_predict": max_tokens,
                "temperature": temperature,
            },
        }
        if json_mode:
            payload["format"] = "json"

        events: "queue.Queue[tuple[str, Any]]" = queue.Queue()
        stop = threading.Event()

        def _read() -> None:
            try:
                # The limit is on silence between chunks, not on the whole reply.
                limit = httpx.Timeout(self.stall_timeout or None, connect=30.0)
                with self._client_factory(timeout=limit) as client:
                    with client.stream("POST", f"{self.url}/api/chat", json=payload) as resp:
                        resp.raise_for_status()
                        for line in resp.iter_lines():
                            if stop.is_set():
                                return
                            if line.strip():
                                events.put(("data", json.loads(line)))
                events.put(("end", None))
            except Exception as exc:  # surfaced on the calling thread
                events.put(("error", exc))

        threading.Thread(target=_read, daemon=True).start()
        parts: List[str] = []
        size = 0
        while True:
            if cancel is not None and cancel.is_set():
                stop.set()
                raise Cancelled()
            try:
                kind, data = events.get(timeout=0.2)
            except queue.Empty:
                continue
            if kind == "error":
                if isinstance(data, httpx.ReadTimeout):
                    raise LLMStalled(f"Ollama at {self.url} sent no new output for {self.stall_timeout:.0f}s")
                raise LLMError(f"Ollama at {self.url} failed: {data}")
            if kind == "end":
                raise LLMError("Ollama stream ended before completion.")
            if data.get("error"):
                raise LLMError(f"Ollama error: {data['error']}")
            piece = (data.get("message") or {}).get("content") or ""
            if piece:
                parts.append(piece)
                size += len(piece)
                if on_progress is not None:
                    on_progress(size)
            if data.get("done"):
                return Generation(
                    text="".join(parts),
                    truncated=data.get("done_reason") == "length",
                    prompt_tokens=data.get("prompt_eval_count"),
                    output_tokens=data.get("eval_count"),
                )
