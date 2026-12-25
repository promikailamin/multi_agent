"""Tests for the synchronous WorkerClient transport and schema validation."""

from __future__ import annotations

import json
import unittest
from contextlib import contextmanager
from unittest.mock import patch

import httpx

from client.config import WorkerEndpointConfig
from client.worker_client import WorkerClient, WorkerClientError


@contextmanager
def mock_httpx_client(handler):
    """Route WorkerClient's real httpx.Client instances through a MockTransport."""
    transport = httpx.MockTransport(handler)
    real_client = httpx.Client

    def _factory(*args, **kwargs):
        kwargs["transport"] = transport
        return real_client(*args, **kwargs)

    with patch("client.worker_client.httpx.Client", side_effect=_factory):
        yield


def _endpoint(worker_id: str = "architect", token: str | None = "secret-token") -> WorkerEndpointConfig:
    return WorkerEndpointConfig(
        worker_id=worker_id,
        url="https://worker.example.test",
        model="qwen2.5-coder:7b",
        token=token,
    )


def _health_payload(model: str = "qwen2.5-coder:7b", status: str = "ok", **ollama_overrides):
    ollama = {"reachable": True, "model_loaded": True, "available_models": [model]}
    ollama.update(ollama_overrides)
    return {
        "status": status,
        "worker_id": "architect",
        "role": "architect",
        "model": model,
        "ollama": ollama,
    }


def _worker_payload(**overrides):
    payload = {
        "request_id": "ignored",
        "worker_id": "architect",
        "task_id": "task-001",
        "status": "completed",
        "summary": "ok",
    }
    payload.update(overrides)
    return payload


def _chat_request_payload(**overrides):
    payload = {
        "task_id": "task-001",
        "role": "architect",
        "system_prompt": "system",
        "project_context": {"project_summary": "demo"},
        "task": {"description": "do work", "acceptance_criteria": ["tests pass"]},
        "response_format": "json",
    }
    payload.update(overrides)
    return payload


class TestWorkerClientHealth(unittest.TestCase):
    def test_unconfigured_endpoint_does_not_make_request(self) -> None:
        endpoint = WorkerEndpointConfig(worker_id="worker", url="", model="m")
        health = WorkerClient().check_health(endpoint)
        self.assertEqual(health.status, "unconfigured")
        self.assertIn("No URL", health.detail)

    def test_ready_health_includes_reported_model(self) -> None:
        seen = {}

        def handler(request: httpx.Request) -> httpx.Response:
            seen["url"] = str(request.url)
            return httpx.Response(200, json=_health_payload())

        with mock_httpx_client(handler):
            health = WorkerClient().check_health(_endpoint())
        self.assertEqual(seen["url"], "https://worker.example.test/health")
        self.assertEqual(health.status, "ready")
        self.assertEqual(health.reported_model, "qwen2.5-coder:7b")
        self.assertEqual(health.detail, "ok")

    def test_model_mismatch_is_marked_stale(self) -> None:
        payload = _health_payload(model="some-other-model:1b")
        with mock_httpx_client(lambda request: httpx.Response(200, json=payload)):
            health = WorkerClient().check_health(_endpoint())
        self.assertEqual(health.status, "stale")
        self.assertEqual(health.reported_model, "some-other-model:1b")
        self.assertIn("Model mismatch", health.detail)

    def test_missing_reported_model_is_marked_stale(self) -> None:
        payload = _health_payload()
        payload.pop("model")
        with mock_httpx_client(lambda request: httpx.Response(200, json=payload)):
            health = WorkerClient().check_health(_endpoint())
        self.assertEqual(health.status, "stale")
        self.assertIsNone(health.reported_model)
        self.assertIn("Model mismatch", health.detail)

    def test_blank_expected_model_skips_identity_check(self) -> None:
        endpoint = WorkerEndpointConfig(worker_id="worker", url="https://w.test", model="")
        payload = _health_payload(model="anything")
        with mock_httpx_client(lambda request: httpx.Response(200, json=payload)):
            health = WorkerClient().check_health(endpoint)
        self.assertEqual(health.status, "ready")

    def test_503_is_degraded_with_reported_model(self) -> None:
        payload = _health_payload(
            model="qwen2.5-coder:7b", status="degraded", reachable=True, model_loaded=False
        )
        with mock_httpx_client(lambda request: httpx.Response(503, json=payload)):
            health = WorkerClient().check_health(_endpoint())
        self.assertEqual(health.status, "degraded")
        self.assertEqual(health.reported_model, "qwen2.5-coder:7b")
        self.assertIn("Ollama", health.detail)

    def test_200_degraded_payload_uses_specific_details(self) -> None:
        cases = [
            (_health_payload(status="degraded", reachable=False), "Ollama not reachable"),
            (_health_payload(model_loaded=False), "Model not loaded in Ollama"),
            (_health_payload(status="warming"), "warming"),
        ]
        for payload, expected in cases:
            with self.subTest(expected=expected), mock_httpx_client(
                lambda request, p=payload: httpx.Response(200, json=p)
            ):
                health = WorkerClient().check_health(_endpoint())
            self.assertEqual(health.status, "degraded")
            self.assertIn(expected, health.detail)

    def test_auth_errors_and_other_http_errors(self) -> None:
        for code, expected in ((401, "auth_failed"), (403, "auth_failed"), (502, "stale")):
            with self.subTest(code=code), mock_httpx_client(
                lambda request, c=code: httpx.Response(c, json={"detail": "nope"})
            ):
                health = WorkerClient().check_health(_endpoint())
            self.assertEqual(health.status, expected)
            self.assertIn(str(code), health.detail)

    def test_timeouts_and_network_errors_are_offline(self) -> None:
        def timeout_handler(request: httpx.Request) -> httpx.Response:
            raise httpx.ReadTimeout("slow", request=request)

        with mock_httpx_client(timeout_handler):
            timed_out = WorkerClient().check_health(_endpoint())
        self.assertEqual(timed_out.status, "offline")
        self.assertIn("timed out", timed_out.detail)

        def network_handler(request: httpx.Request) -> httpx.Response:
            raise httpx.ConnectError("refused", request=request)

        with mock_httpx_client(network_handler):
            offline = WorkerClient().check_health(_endpoint())
        self.assertEqual(offline.status, "offline")
        self.assertIn("refused", offline.detail)

    def test_check_all_health_preserves_order(self) -> None:
        endpoints = {
            "architect": _endpoint("architect"),
            "worker": WorkerEndpointConfig(worker_id="worker", url="", model="m"),
        }
        with mock_httpx_client(lambda request: httpx.Response(200, json=_health_payload())):
            results = WorkerClient().check_all_health(endpoints)
        self.assertEqual([h.worker_id for h in results], ["architect", "worker"])
        self.assertEqual([h.status for h in results], ["ready", "unconfigured"])


def _job_payload(
    job_id: str = "job-1",
    status: str = "queued",
    response=None,
    error=None,
) -> dict:
    return {
        "job_id": job_id,
        "status": status,
        "worker_id": "architect",
        "task_id": "task-001",
        "response": response,
        "error": error,
    }


def _job_handler(
    response_payload=None,
    *,
    final_status: str = "completed",
    error=None,
    job_id: str = "job-1",
    polls_before_done: int = 1,
):
    state = {"post": 0, "polls": 0, "payload": None, "auth": None, "urls": []}

    def handler(request: httpx.Request) -> httpx.Response:
        state["urls"].append(f"{request.method} {request.url}")
        if request.method == "POST" and request.url.path == "/v1/jobs":
            state["post"] += 1
            state["payload"] = json.loads(request.content)
            state["auth"] = request.headers.get("Authorization")
            return httpx.Response(202, json=_job_payload(job_id, "queued"))
        if request.method == "GET" and request.url.path == f"/v1/jobs/{job_id}":
            state["polls"] += 1
            if state["polls"] <= polls_before_done:
                return httpx.Response(200, json=_job_payload(job_id, "running"))
            if final_status == "completed":
                return httpx.Response(
                    200, json=_job_payload(job_id, "completed", response=response_payload)
                )
            return httpx.Response(
                200, json=_job_payload(job_id, final_status, error=error)
            )
        return httpx.Response(404, text="not found")

    return handler, state


class TestWorkerClientChat(unittest.TestCase):
    def _send(self, endpoint: WorkerEndpointConfig | None = None, **overrides):
        return WorkerClient(timeout_seconds=12.0, poll_interval_seconds=0.0).send_chat(
            endpoint=endpoint or _endpoint(),
            task_id=overrides.get("task_id", "task-001"),
            role=overrides.get("role", "architect"),
            system_prompt=overrides.get("system_prompt", "system"),
            project_context=overrides.get("project_context", {"project_summary": "demo"}),
            task_description=overrides.get("task_description", "do work"),
            acceptance_criteria=overrides.get("acceptance_criteria", ["tests pass"]),
            owned_files=overrides.get("owned_files"),
            forbidden_files=overrides.get("forbidden_files"),
            extra=overrides.get("extra"),
        )

    def test_send_chat_submits_job_polls_and_parses_response(self) -> None:
        handler, state = _job_handler(_worker_payload(summary="implemented"))

        with mock_httpx_client(handler):
            result = self._send(owned_files=["app.py"], forbidden_files=["README.md"], extra={"k": "v"})

        self.assertEqual(state["urls"][0], "POST https://worker.example.test/v1/jobs")
        self.assertEqual(state["urls"][1], "GET https://worker.example.test/v1/jobs/job-1")
        self.assertEqual(state["auth"], "Bearer secret-token")
        self.assertEqual(state["payload"]["role"], "architect")
        self.assertEqual(state["payload"]["task"]["description"], "do work")
        self.assertEqual(state["payload"]["task"]["owned_files"], ["app.py"])
        self.assertEqual(state["payload"]["task"]["forbidden_files"], ["README.md"])
        self.assertEqual(state["payload"]["task"]["extra"], {"k": "v"})
        self.assertTrue(state["payload"]["request_id"].startswith("req-"))
        self.assertEqual(state["polls"], 2)
        self.assertEqual(result.summary, "implemented")
        self.assertEqual(result.task_id, "task-001")

    def test_missing_url_and_token_raise_before_network(self) -> None:
        with self.assertRaisesRegex(WorkerClientError, "no configured URL"):
            self._send(WorkerEndpointConfig(worker_id="architect", url="", model="m", token="t"))
        with self.assertRaisesRegex(WorkerClientError, "no bearer token"):
            self._send(_endpoint(token=None))
        with self.assertRaisesRegex(WorkerClientError, "no bearer token"):
            self._send(_endpoint(token=""))

    def test_authentication_failure_is_explicit(self) -> None:
        for code in (401, 403):
            with self.subTest(code=code), mock_httpx_client(
                lambda request, c=code: httpx.Response(c, json={"detail": "bad token"})
            ), self.assertRaisesRegex(WorkerClientError, "Authentication failed"):
                self._send()

    def test_http_errors_include_status_and_body_snippet(self) -> None:
        with mock_httpx_client(
            lambda request: httpx.Response(500, text="internal exploded")
        ), self.assertRaisesRegex(WorkerClientError, "HTTP 500") as ctx:
            self._send()
        self.assertIn("internal exploded", str(ctx.exception))

    def test_timeout_and_transport_failure_raise_worker_client_error(self) -> None:
        def timeout_handler(request: httpx.Request) -> httpx.Response:
            raise httpx.ReadTimeout("slow", request=request)

        with mock_httpx_client(timeout_handler), self.assertRaisesRegex(
            WorkerClientError, "timed out after 12.0s"
        ):
            self._send()

        def network_handler(request: httpx.Request) -> httpx.Response:
            raise httpx.ConnectError("connection reset", request=request)

        with mock_httpx_client(network_handler), self.assertRaisesRegex(
            WorkerClientError, "Failed to contact worker"
        ):
            self._send()

    def test_invalid_json_response_wraps_transport_error(self) -> None:
        with mock_httpx_client(
            lambda request: httpx.Response(200, text="not-json")
        ), self.assertRaisesRegex(WorkerClientError, "Failed to contact worker"):
            self._send()

    def test_invalid_job_submission_and_invalid_schema(self) -> None:
        with mock_httpx_client(
            lambda request: httpx.Response(202, json={"status": "queued"})
        ), self.assertRaisesRegex(WorkerClientError, "invalid job submission"):
            self._send()

        handler, _state = _job_handler({"worker_id": "architect"})
        with mock_httpx_client(handler), self.assertRaisesRegex(
            WorkerClientError, "invalid schema"
        ):
            self._send()

    def test_identity_mismatch_is_rejected(self) -> None:
        handler, _state = _job_handler(_worker_payload(worker_id="developer"))
        with mock_httpx_client(handler), self.assertRaisesRegex(
            WorkerClientError, "identity mismatch"
        ):
            self._send()

        handler, _state = _job_handler(_worker_payload(task_id="other-task"))
        with mock_httpx_client(handler), self.assertRaisesRegex(
            WorkerClientError, "task mismatch"
        ):
            self._send()

    def test_non_completed_worker_status_is_returned_for_orchestrator(self) -> None:
        payload = _worker_payload(status="needs_revision", summary="bad output")
        handler, _state = _job_handler(payload)
        with mock_httpx_client(handler):
            result = self._send()
        self.assertEqual(result.status, "needs_revision")
        self.assertEqual(result.summary, "bad output")

    def test_job_failures_missing_response_and_unexpected_status(self) -> None:
        handler, _state = _job_handler(final_status="failed", error="model crash", polls_before_done=0)
        with mock_httpx_client(handler), self.assertRaisesRegex(
            WorkerClientError, "job job-1 failed: model crash"
        ):
            self._send()

        handler, _state = _job_handler(final_status="cancelled", polls_before_done=0)
        with mock_httpx_client(handler), self.assertRaisesRegex(
            WorkerClientError, "job job-1 cancelled"
        ):
            self._send()

        handler, _state = _job_handler(
            response_payload=None, final_status="completed", polls_before_done=0
        )
        with mock_httpx_client(handler), self.assertRaisesRegex(
            WorkerClientError, "completed without a response"
        ):
            self._send()

        handler, _state = _job_handler(
            response_payload=None, final_status="weird", polls_before_done=0
        )
        with mock_httpx_client(handler), self.assertRaisesRegex(
            WorkerClientError, "unexpected status 'weird'"
        ):
            self._send()

        def malformed_state_handler(request: httpx.Request) -> httpx.Response:
            if request.method == "POST" and request.url.path == "/v1/jobs":
                return httpx.Response(202, json=_job_payload("job-1", "queued"))
            return httpx.Response(200, json=[])

        with mock_httpx_client(malformed_state_handler), self.assertRaisesRegex(
            WorkerClientError, "invalid job status"
        ):
            self._send()

    def test_polling_timeout_reports_job_id(self) -> None:
        handler, _state = _job_handler(polls_before_done=999)
        with mock_httpx_client(handler), patch(
            "client.worker_client.time.monotonic", side_effect=[0.0, 13.0]
        ), self.assertRaisesRegex(WorkerClientError, "timed out after 12.0s waiting for job job-1"):
            self._send()

    def test_legacy_worker_falls_back_to_sync_chat(self) -> None:
        for missing_code in (404, 405):
            seen = []

            def handler(request: httpx.Request, code: int = missing_code) -> httpx.Response:
                seen.append(f"{request.method} {request.url.path}")
                if request.url.path == "/v1/jobs":
                    return httpx.Response(code, text="no jobs endpoint")
                if request.url.path == "/v1/chat":
                    return httpx.Response(200, json=_worker_payload(summary="legacy"))
                return httpx.Response(404)

            with self.subTest(code=missing_code), mock_httpx_client(handler):
                result = self._send()
            self.assertEqual(result.summary, "legacy")
            self.assertEqual(seen, ["POST /v1/jobs", "POST /v1/chat"])


if __name__ == "__main__":
    unittest.main()
