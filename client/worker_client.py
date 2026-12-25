"""HTTP client for communicating with remote FastAPI worker endpoints."""

from __future__ import annotations

import time
import uuid
from typing import Any, Dict, List, Optional

import httpx
from pydantic import ValidationError

from client.config import WorkerEndpointConfig
from client.schemas import WorkerHealth, WorkerResponse


class WorkerClientError(RuntimeError):
    """Raised on worker transport, authentication, or schema failures."""


class WorkerClient:
    def __init__(self, timeout_seconds: float = 900.0, poll_interval_seconds: float = 2.0) -> None:
        self.timeout_seconds = timeout_seconds
        self.poll_interval_seconds = poll_interval_seconds

    @staticmethod
    def _check_auth(resp: httpx.Response, worker_id: str) -> None:
        if resp.status_code in {401, 403}:
            raise WorkerClientError(
                f"Authentication failed for worker '{worker_id}' (HTTP {resp.status_code})."
            )

    @staticmethod
    def _validate_worker_response(
        raw: Any,
        endpoint: WorkerEndpointConfig,
        task_id: str,
    ) -> WorkerResponse:
        try:
            parsed = WorkerResponse.model_validate(raw)
        except ValidationError as exc:
            raise WorkerClientError(
                f"Worker '{endpoint.worker_id}' returned invalid schema: {exc}"
            ) from exc

        if parsed.worker_id != endpoint.worker_id:
            raise WorkerClientError(
                f"Worker identity mismatch: expected '{endpoint.worker_id}', got '{parsed.worker_id}'."
            )
        if parsed.task_id != task_id:
            raise WorkerClientError(
                f"Worker task mismatch: expected '{task_id}', got '{parsed.task_id}'."
            )
        return parsed

    def check_health(self, endpoint: WorkerEndpointConfig) -> WorkerHealth:
        if not endpoint.url:
            return WorkerHealth(
                worker_id=endpoint.worker_id,
                url="",
                expected_model=endpoint.model,
                status="unconfigured",
                detail="No URL configured.",
            )
        try:
            with httpx.Client(timeout=10.0) as client:
                resp = client.get(f"{endpoint.url}/health")
                if resp.status_code == 503:
                    data = resp.json() if resp.content else {}
                    return WorkerHealth(
                        worker_id=endpoint.worker_id,
                        url=endpoint.url,
                        expected_model=endpoint.model,
                        reported_model=data.get("model"),
                        status="degraded",
                        detail="Ollama unreachable or model not loaded.",
                    )
                resp.raise_for_status()
                data = resp.json()
        except httpx.TimeoutException:
            return WorkerHealth(
                worker_id=endpoint.worker_id,
                url=endpoint.url,
                expected_model=endpoint.model,
                status="offline",
                detail="Health check timed out.",
            )
        except httpx.HTTPStatusError as exc:
            status = "auth_failed" if exc.response.status_code in {401, 403} else "stale"
            return WorkerHealth(
                worker_id=endpoint.worker_id,
                url=endpoint.url,
                expected_model=endpoint.model,
                status=status,
                detail=f"HTTP {exc.response.status_code}",
            )
        except Exception as exc:
            return WorkerHealth(
                worker_id=endpoint.worker_id,
                url=endpoint.url,
                expected_model=endpoint.model,
                status="offline",
                detail=str(exc),
            )

        reported_model = data.get("model")
        ollama = data.get("ollama") or {}
        ollama_ok = bool(ollama.get("reachable", False))
        model_loaded = bool(ollama.get("model_loaded", False))
        status_ok = data.get("status") == "ok"
        if status_ok and ollama_ok and model_loaded:
            overall_status = "ready"
            detail = "ok"
        elif ollama_ok and not model_loaded:
            overall_status = "degraded"
            detail = "Model not loaded in Ollama"
        elif not ollama_ok:
            overall_status = "degraded"
            detail = "Ollama not reachable"
        else:
            overall_status = "degraded"
            detail = f"Worker reported status {data.get('status')!r}."

        if overall_status == "ready" and endpoint.model and reported_model != endpoint.model:
            overall_status = "stale"
            detail = f"Model mismatch: expected {endpoint.model}, got {reported_model}"

        return WorkerHealth(
            worker_id=endpoint.worker_id,
            url=endpoint.url,
            expected_model=endpoint.model,
            reported_model=reported_model,
            status=overall_status,
            detail=detail,
        )

    def check_all_health(self, endpoints: Dict[str, WorkerEndpointConfig]) -> List[WorkerHealth]:
        return [self.check_health(cfg) for cfg in endpoints.values()]

    def send_chat(
        self,
        endpoint: WorkerEndpointConfig,
        task_id: str,
        role: str,
        system_prompt: str,
        project_context: Dict[str, Any],
        task_description: str,
        acceptance_criteria: Optional[List[str]] = None,
        owned_files: Optional[List[str]] = None,
        forbidden_files: Optional[List[str]] = None,
        extra: Optional[Dict[str, Any]] = None,
    ) -> WorkerResponse:
        if not endpoint.url:
            raise WorkerClientError(f"Worker '{endpoint.worker_id}' has no configured URL.")
        if not endpoint.token:
            raise WorkerClientError(
                f"Worker '{endpoint.worker_id}' has no bearer token configured in environment."
            )

        request_id = f"req-{uuid.uuid4().hex[:12]}"
        payload = {
            "request_id": request_id,
            "task_id": task_id,
            "role": role,
            "system_prompt": system_prompt,
            "project_context": project_context,
            "task": {
                "description": task_description,
                "acceptance_criteria": acceptance_criteria or [],
                "owned_files": owned_files or [],
                "forbidden_files": forbidden_files or [],
                "extra": extra or {},
            },
            "response_format": "json",
        }
        auth_headers = {"Authorization": f"Bearer {endpoint.token}"}
        post_headers = {
            "Authorization": f"Bearer {endpoint.token}",
            "Content-Type": "application/json",
        }
        raw: Any = None

        try:
            with httpx.Client(timeout=self.timeout_seconds) as client:
                # Submit an asynchronous job first. CPU-only 7B generations can
                # take several minutes, longer than Cloudflare's 100s proxy timeout.
                submit = client.post(
                    f"{endpoint.url}/v1/jobs", json=payload, headers=post_headers
                )
                if submit.status_code in {404, 405}:
                    # Backwards compatibility with workers that only expose sync /v1/chat.
                    legacy = client.post(
                        f"{endpoint.url}/v1/chat", json=payload, headers=post_headers
                    )
                    self._check_auth(legacy, endpoint.worker_id)
                    legacy.raise_for_status()
                    raw = legacy.json()
                else:
                    self._check_auth(submit, endpoint.worker_id)
                    submit.raise_for_status()
                    submission = submit.json()
                    if not isinstance(submission, dict) or not isinstance(
                        submission.get("job_id"), str
                    ):
                        raise WorkerClientError(
                            f"Worker '{endpoint.worker_id}' returned an invalid job submission."
                        )
                    job_id = submission["job_id"]
                    deadline = time.monotonic() + self.timeout_seconds

                    while True:
                        poll = client.get(
                            f"{endpoint.url}/v1/jobs/{job_id}", headers=auth_headers
                        )
                        self._check_auth(poll, endpoint.worker_id)
                        poll.raise_for_status()
                        state = poll.json()
                        if not isinstance(state, dict):
                            raise WorkerClientError(
                                f"Worker '{endpoint.worker_id}' returned an invalid job status."
                            )
                        job_status = state.get("status")
                        if job_status == "completed":
                            raw = state.get("response")
                            if raw is None:
                                raise WorkerClientError(
                                    f"Worker '{endpoint.worker_id}' job {job_id} completed without a response."
                                )
                            break
                        if job_status in {"failed", "cancelled"}:
                            detail = state.get("error") or "no detail"
                            raise WorkerClientError(
                                f"Worker '{endpoint.worker_id}' job {job_id} {job_status}: {detail}"
                            )
                        if job_status not in {"queued", "running"}:
                            raise WorkerClientError(
                                f"Worker '{endpoint.worker_id}' job {job_id} returned unexpected status {job_status!r}."
                            )
                        if time.monotonic() >= deadline:
                            raise WorkerClientError(
                                f"Worker '{endpoint.worker_id}' timed out after {self.timeout_seconds}s waiting for job {job_id}."
                            )
                        if self.poll_interval_seconds > 0:
                            time.sleep(self.poll_interval_seconds)
        except WorkerClientError:
            raise
        except httpx.TimeoutException as exc:
            raise WorkerClientError(
                f"Worker '{endpoint.worker_id}' timed out after {self.timeout_seconds}s."
            ) from exc
        except httpx.HTTPStatusError as exc:
            raise WorkerClientError(
                f"Worker '{endpoint.worker_id}' returned HTTP {exc.response.status_code}: {exc.response.text[:300]}"
            ) from exc
        except Exception as exc:
            raise WorkerClientError(f"Failed to contact worker '{endpoint.worker_id}': {exc}") from exc

        return self._validate_worker_response(raw, endpoint, task_id)
