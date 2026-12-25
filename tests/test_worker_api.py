"""Tests for the unauthenticated FastAPI worker service."""

from __future__ import annotations

import asyncio
import time
import unittest
from unittest.mock import AsyncMock, patch

from fastapi.testclient import TestClient

from server import worker_api
from server.ollama_client import OllamaError


def _chat_body(**overrides):
    body = {
        "request_id": "req-123",
        "task_id": "task-001",
        "role": "developer",
        "system_prompt": "You are a developer.",
        "project_context": {"project_summary": "demo", "relevant_files": [{"path": "a.py", "content": "x=1"}]},
        "task": {
            "description": "Change x to 2",
            "acceptance_criteria": ["x == 2"],
            "owned_files": ["a.py"],
            "forbidden_files": [],
            "extra": {},
        },
        "response_format": "json",
    }
    body.update(overrides)
    return body


def _health(status="ok", model="qwen2.5-coder:7b", model_loaded=True):
    return {
        "status": status,
        "worker_id": worker_api.WORKER_ID,
        "role": worker_api.WORKER_ROLE,
        "model": model,
        "ollama": {
            "reachable": True,
            "model_loaded": model_loaded,
            "available_models": [model],
        },
    }


class WorkerAPITestCase(unittest.TestCase):
    def setUp(self) -> None:
        self._client_ctx = TestClient(worker_api.app)
        self.client = self._client_ctx.__enter__()
        worker_api._cancelled_requests.clear()
        worker_api._jobs.clear()

    def tearDown(self) -> None:
        self._client_ctx.__exit__(None, None, None)
        worker_api._cancelled_requests.clear()
        worker_api._jobs.clear()


class TestWorkerMetadata(WorkerAPITestCase):
    def test_worker_metadata_is_public_without_auth(self) -> None:
        with patch.object(worker_api._ollama, "health", new=AsyncMock(return_value={
            "reachable": True, "model_loaded": True, "available_models": [worker_api.OLLAMA_MODEL]
        })):
            resp = self.client.get("/v1/worker")
        self.assertEqual(resp.status_code, 200)
        data = resp.json()
        self.assertEqual(data["worker_id"], worker_api.WORKER_ID)
        self.assertEqual(data["model"], worker_api.OLLAMA_MODEL)
        self.assertEqual(data["status"], "ready")
        self.assertEqual(data["max_concurrency"], worker_api.MAX_CONCURRENCY)

    def test_authorization_header_is_ignored(self) -> None:
        with patch.object(worker_api._ollama, "health", new=AsyncMock(return_value={
            "reachable": True, "model_loaded": True, "available_models": [worker_api.OLLAMA_MODEL]
        })):
            resp = self.client.get("/v1/worker", headers={"Authorization": "Basic abc"})
        self.assertEqual(resp.status_code, 200)

    def test_health_ready_and_degraded(self) -> None:
        with patch.object(worker_api._ollama, "health", new=AsyncMock(return_value={
            "reachable": True, "model_loaded": True, "available_models": [worker_api.OLLAMA_MODEL]
        })):
            resp = self.client.get("/health")
        self.assertEqual(resp.status_code, 200)
        self.assertEqual(resp.json()["status"], "ok")
        self.assertEqual(resp.json()["model"], worker_api.OLLAMA_MODEL)

        with patch.object(worker_api._ollama, "health", new=AsyncMock(return_value={
            "reachable": False, "model_loaded": False, "available_models": []
        })):
            resp = self.client.get("/health")
        self.assertEqual(resp.status_code, 503)
        self.assertEqual(resp.json()["status"], "degraded")

    def test_validate_endpoint_accepts_valid_payload(self) -> None:
        payload = {
            "request_id": "req-1",
            "worker_id": "developer",
            "task_id": "task-1",
            "status": "completed",
            "summary": "done",
            "files_to_edit": [{"path": "a.py", "content": "x=2\n"}],
        }
        resp = self.client.post("/v1/validate", json={"payload": payload})
        self.assertEqual(resp.status_code, 200)
        body = resp.json()
        self.assertTrue(body["valid"])
        self.assertEqual(body["errors"], [])
        self.assertEqual(body["normalized"]["files_to_edit"][0]["path"], "a.py")

    def test_validate_endpoint_reports_schema_errors(self) -> None:
        resp = self.client.post(
            "/v1/validate", json={"payload": {"status": "not-a-valid-status"}}
        )
        self.assertEqual(resp.status_code, 200)
        body = resp.json()
        self.assertFalse(body["valid"])
        self.assertGreaterEqual(len(body["errors"]), 2)
        self.assertIsNone(body["normalized"])

    def test_validate_endpoint_is_public_without_auth(self) -> None:
        resp = self.client.post("/v1/validate", json={"payload": {}})
        self.assertEqual(resp.status_code, 200)
        self.assertFalse(resp.json()["valid"])


class TestWorkerChatAndCancel(WorkerAPITestCase):
    def test_cancel_marks_request_consumed_once(self) -> None:
        worker_api._mark_cancelled("req-abc")
        self.assertTrue(worker_api._consume_cancelled("req-abc"))
        self.assertFalse(worker_api._consume_cancelled("req-abc"))

    def test_cancelled_request_is_rejected_without_calling_ollama(self) -> None:
        resp = self.client.post("/v1/cancel", json={"request_id": "req-cancel"})
        self.assertEqual(resp.status_code, 200)
        self.assertTrue(resp.json()["cancelled"])

        chat_mock = AsyncMock(return_value='{"summary": "should not run"}')
        with patch.object(worker_api._ollama, "chat", new=chat_mock):
            resp = self.client.post("/v1/chat", json=_chat_body(request_id="req-cancel"))
        self.assertEqual(resp.status_code, 200)
        self.assertEqual(resp.json()["status"], "rejected")
        self.assertIn("cancelled", resp.json()["summary"])
        chat_mock.assert_not_awaited()

    def test_chat_rejects_second_use_only_until_consumed_then_allows_retry(self) -> None:
        worker_api._mark_cancelled("req-retry")
        with patch.object(worker_api._ollama, "chat", new=AsyncMock(return_value='{"summary": "ok"}')):
            first = self.client.post("/v1/chat", json=_chat_body(request_id="req-retry"))
            second = self.client.post("/v1/chat", json=_chat_body(request_id="req-retry"))
        self.assertEqual(first.json()["status"], "rejected")
        self.assertEqual(second.json()["status"], "completed")

    def test_chat_json_success_and_identity_are_server_controlled(self) -> None:
        model_output = """```json
        {
          "request_id": "spoofed-request",
          "worker_id": "spoofed-worker",
          "task_id": "spoofed-task",
          "status": "completed",
          "summary": "Implemented",
          "files_to_edit": [{"path": "a.py", "content": "x=2\\n"}],
          "raw_output": "preexisting"
        }
        ```"""
        captured = {}

        async def fake_chat(messages, json_mode=True, max_tokens=None):
            captured["messages"] = messages
            captured["json_mode"] = json_mode
            captured["max_tokens"] = max_tokens
            return model_output

        with patch.object(worker_api._ollama, "chat", new=AsyncMock(side_effect=fake_chat)):
            resp = self.client.post("/v1/chat", json=_chat_body(max_tokens=512))
        self.assertEqual(resp.status_code, 200)
        body = resp.json()
        self.assertEqual(body["request_id"], "req-123")
        self.assertEqual(body["worker_id"], worker_api.WORKER_ID)
        self.assertEqual(body["task_id"], "task-001")
        self.assertEqual(body["status"], "completed")
        self.assertEqual(body["summary"], "Implemented")
        self.assertEqual(body["files_to_edit"][0]["content"], "x=2\n")
        self.assertEqual(body["raw_output"], "preexisting")
        self.assertEqual(captured["json_mode"], True)
        self.assertEqual(captured["max_tokens"], 512)
        self.assertEqual([m["role"] for m in captured["messages"]], ["system", "user"])
        self.assertIn("Change x to 2", captured["messages"][1]["content"])

    def test_json_inside_surrounding_text_is_extracted(self) -> None:
        raw = 'Sure, here is the JSON: {"status": "completed", "summary": "ok"} trailing }'
        with patch.object(worker_api._ollama, "chat", new=AsyncMock(return_value=raw)):
            resp = self.client.post("/v1/chat", json=_chat_body())
        self.assertEqual(resp.json()["status"], "completed")
        self.assertEqual(resp.json()["summary"], "ok")

    def test_invalid_json_output_returns_needs_revision(self) -> None:
        with patch.object(worker_api._ollama, "chat", new=AsyncMock(return_value="not json at all")):
            resp = self.client.post("/v1/chat", json=_chat_body())
        self.assertEqual(resp.status_code, 200)
        body = resp.json()
        self.assertEqual(body["status"], "needs_revision")
        self.assertIn("invalid structured JSON", body["summary"])
        self.assertEqual(body["raw_output"], "not json at all")
        self.assertTrue(body["risks"])

    def test_json_with_invalid_schema_returns_needs_revision(self) -> None:
        raw = '{"status": "impossible-value", "summary": "bad"}'
        with patch.object(worker_api._ollama, "chat", new=AsyncMock(return_value=raw)):
            resp = self.client.post("/v1/chat", json=_chat_body())
        body = resp.json()
        self.assertEqual(body["status"], "needs_revision")
        self.assertIn("invalid structured JSON", body["summary"])

    def test_status_aliases_are_normalized_before_validation(self) -> None:
        for raw_status, expected in (
            ("in_progress", "completed"),
            ("In Progress", "completed"),
            ("done", "completed"),
            ("failure", "failed"),
            ("needs revision", "needs_revision"),
            ("reject", "rejected"),
        ):
            with self.subTest(raw_status=raw_status):
                raw = (
                    '{"status": "' + raw_status + '", "summary": "ok", '
                    '"tasks": [], "files_to_edit": []}'
                )
                with patch.object(
                    worker_api._ollama, "chat", new=AsyncMock(return_value=raw)
                ):
                    resp = self.client.post("/v1/chat", json=_chat_body())
                self.assertEqual(resp.json()["status"], expected)

    def test_text_response_mode_returns_truncated_summary_and_raw_output(self) -> None:
        raw = "x" * 2500
        captured = {}

        async def fake_chat(messages, json_mode=True, max_tokens=None):
            captured["json_mode"] = json_mode
            return raw

        with patch.object(worker_api._ollama, "chat", new=AsyncMock(side_effect=fake_chat)):
            resp = self.client.post(
                "/v1/chat", json=_chat_body(response_format="text")
            )
        self.assertEqual(resp.status_code, 200)
        body = resp.json()
        self.assertEqual(body["status"], "completed")
        self.assertEqual(len(body["summary"]), 2000)
        self.assertEqual(body["raw_output"], raw)
        self.assertFalse(captured["json_mode"])

    def test_ollama_errors_return_502(self) -> None:
        with patch.object(worker_api._ollama, "chat", new=AsyncMock(side_effect=OllamaError("model crash"))):
            resp = self.client.post("/v1/chat", json=_chat_body())
        self.assertEqual(resp.status_code, 502)
        self.assertIn("model crash", resp.json()["detail"])

    def test_chat_is_public_and_validates_request_schema(self) -> None:
        with patch.object(worker_api._ollama, "chat", new=AsyncMock(return_value='{"summary": "ok"}')):
            resp = self.client.post("/v1/chat", json=_chat_body())
        self.assertEqual(resp.status_code, 200)
        resp = self.client.post("/v1/chat", json={"request_id": "x"})
        self.assertEqual(resp.status_code, 422)

    def test_cancelled_requests_registry_is_bounded(self) -> None:
        with patch.object(worker_api, "MAX_CANCELLED_IDS", 2):
            worker_api._mark_cancelled("a")
            worker_api._mark_cancelled("b")
            worker_api._mark_cancelled("c")
        self.assertEqual(list(worker_api._cancelled_requests), ["b", "c"])

    def test_build_user_prompt_contains_schema_keys_and_task(self) -> None:
        request = worker_api.ChatRequest.model_validate(_chat_body())
        prompt = worker_api._build_user_prompt(request)
        self.assertIn("Change x to 2", prompt)
        for key in ("worker_id", "files_to_edit", "commands_to_run", "needs_human_approval"):
            self.assertIn(key, prompt)


class TestWorkerJobs(WorkerAPITestCase):
    def _wait_job(self, job_id: str) -> dict:
        deadline = time.monotonic() + 3.0
        last: dict = {}
        while time.monotonic() < deadline:
            resp = self.client.get(f"/v1/jobs/{job_id}")
            self.assertEqual(resp.status_code, 200, resp.text)
            last = resp.json()
            if last["status"] in {"completed", "failed", "cancelled"}:
                return last
            time.sleep(0.01)
        self.fail(f"job did not finish in time: {last}")

    def test_create_job_returns_queued_and_poll_completes_with_identity(self) -> None:
        model_output = """```json
        {
          "request_id": "spoofed-request",
          "worker_id": "spoofed-worker",
          "task_id": "spoofed-task",
          "status": "completed",
          "summary": "Implemented through job API"
        }
        ```"""
        captured = {}

        async def fake_chat(messages, json_mode=True, max_tokens=None):
            captured["messages"] = messages
            captured["json_mode"] = json_mode
            captured["max_tokens"] = max_tokens
            return model_output

        with patch.object(worker_api._ollama, "chat", new=AsyncMock(side_effect=fake_chat)):
            resp = self.client.post(
                "/v1/jobs", json=_chat_body(max_tokens=256)
            )
            self.assertEqual(resp.status_code, 202)
            submit = resp.json()
            self.assertEqual(submit["status"], "queued")
            self.assertTrue(submit["job_id"].startswith("job-"))
            body = self._wait_job(submit["job_id"])

        self.assertEqual(body["status"], "completed")
        self.assertEqual(body["worker_id"], worker_api.WORKER_ID)
        response = body["response"]
        self.assertEqual(response["request_id"], "req-123")
        self.assertEqual(response["worker_id"], worker_api.WORKER_ID)
        self.assertEqual(response["task_id"], "task-001")
        self.assertEqual(response["summary"], "Implemented through job API")
        self.assertEqual(captured["json_mode"], True)
        self.assertEqual(captured["max_tokens"], 256)
        self.assertEqual([m["role"] for m in captured["messages"]], ["system", "user"])

    def test_failed_job_reports_errors_and_invalid_or_text_responses(self) -> None:
        with patch.object(
            worker_api._ollama, "chat", new=AsyncMock(side_effect=OllamaError("model crash"))
        ):
            submit = self.client.post("/v1/jobs", json=_chat_body()).json()
            failed = self._wait_job(submit["job_id"])
        self.assertEqual(failed["status"], "failed")
        self.assertIn("model crash", failed["error"])
        self.assertIsNone(failed["response"])

        with patch.object(worker_api._ollama, "chat", new=AsyncMock(return_value="not json")):
            submit = self.client.post("/v1/jobs", json=_chat_body()).json()
            completed = self._wait_job(submit["job_id"])
        self.assertEqual(completed["status"], "completed")
        self.assertEqual(completed["response"]["status"], "needs_revision")
        self.assertIn("invalid structured JSON", completed["response"]["summary"])

        raw = "x" * 2500
        with patch.object(worker_api._ollama, "chat", new=AsyncMock(return_value=raw)):
            submit = self.client.post(
                "/v1/jobs", json=_chat_body(response_format="text")
            ).json()
            text_job = self._wait_job(submit["job_id"])
        self.assertEqual(text_job["response"]["status"], "completed")
        self.assertEqual(len(text_job["response"]["summary"]), 2000)
        self.assertEqual(text_job["response"]["raw_output"], raw)

    def test_cancelled_job_returns_rejected_without_calling_ollama(self) -> None:
        worker_api._mark_cancelled("req-cancel")
        chat_mock = AsyncMock(return_value='{"summary": "should not run"}')
        with patch.object(worker_api._ollama, "chat", new=chat_mock):
            submit = self.client.post(
                "/v1/jobs", json=_chat_body(request_id="req-cancel")
            ).json()
            job = self._wait_job(submit["job_id"])
        self.assertEqual(job["status"], "completed")
        self.assertEqual(job["response"]["status"], "rejected")
        self.assertIn("cancelled", job["response"]["summary"])
        chat_mock.assert_not_awaited()

    def test_jobs_are_public_and_unknown_job_returns_404(self) -> None:
        with patch.object(worker_api._ollama, "chat", new=AsyncMock(return_value='{"summary": "ok"}')):
            submit = self.client.post("/v1/jobs", json=_chat_body())
        self.assertEqual(submit.status_code, 202)
        self._wait_job(submit.json()["job_id"])
        resp = self.client.get("/v1/jobs/job-missing")
        self.assertEqual(resp.status_code, 404)
        self.assertIn("not found", resp.json()["detail"].lower())

    def test_job_registry_pruning_and_unexpected_job_errors(self) -> None:
        worker_api._jobs.clear()
        for job_id, job_status in (("a", "completed"), ("b", "failed"), ("c", "running")):
            worker_api._jobs[job_id] = {
                "job_id": job_id,
                "status": job_status,
                "worker_id": "worker",
                "task_id": "task-001",
                "response": None,
                "error": None,
            }
        with patch.object(worker_api, "MAX_JOBS", 2):
            worker_api._prune_jobs()
        self.assertEqual(list(worker_api._jobs), ["b", "c"])

        worker_api._jobs.clear()
        for job_id in ("r1", "r2"):
            worker_api._jobs[job_id] = {
                "job_id": job_id,
                "status": "running",
                "worker_id": "worker",
                "task_id": "task-001",
                "response": None,
                "error": None,
            }
        with patch.object(worker_api, "MAX_JOBS", 1):
            worker_api._prune_jobs()
        self.assertEqual(list(worker_api._jobs), ["r1", "r2"])

        worker_api._jobs.clear()
        worker_api._jobs["job-x"] = {
            "job_id": "job-x",
            "status": "queued",
            "worker_id": "worker",
            "task_id": "task-001",
            "response": None,
            "error": None,
        }
        request = worker_api.ChatRequest.model_validate(_chat_body())
        with patch.object(
            worker_api, "_perform_chat", new=AsyncMock(side_effect=RuntimeError("boom"))
        ):
            asyncio.run(worker_api._run_chat_job("job-x", request))
        self.assertEqual(worker_api._jobs["job-x"]["status"], "failed")
        self.assertIn("Unexpected worker error: boom", worker_api._jobs["job-x"]["error"])
        asyncio.run(worker_api._run_chat_job("job-missing", request))


if __name__ == "__main__":
    unittest.main()
