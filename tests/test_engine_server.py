"""Worker-side streaming generation used by the interactive CLI."""

from __future__ import annotations

import asyncio
import json
import time
import unittest
from unittest.mock import patch

import httpx
from fastapi.testclient import TestClient

from server import worker_api
from server.ollama_client import OllamaClient, OllamaError

MESSAGES = [{"role": "user", "content": "hi"}]


class GenerateEndpointTests(unittest.TestCase):
    def setUp(self):
        context = TestClient(worker_api.app)
        self.client = context.__enter__()
        self.addCleanup(context.__exit__, None, None, None)
        worker_api._generate_jobs.clear()
        worker_api._cancelled_requests.clear()
        self.addCleanup(worker_api._generate_jobs.clear)
        self.addCleanup(worker_api._cancelled_requests.clear)

    def submit(self, request_id="r1", **extra):
        response = self.client.post("/v1/generate", json={"request_id": request_id, "messages": MESSAGES, **extra})
        self.assertEqual(202, response.status_code, response.text)
        return response.json()["job_id"]

    def wait(self, job_id, *states):
        for _ in range(200):
            job = self.client.get(f"/v1/generate/{job_id}").json()
            if job["status"] in states:
                return job
            time.sleep(0.01)
        self.fail(f"job stayed {job['status']}")

    def run_with(self, fake, *states, **extra):
        with patch.object(worker_api._ollama, "chat_stream", fake):
            return self.wait(self.submit(**extra), *states)

    def test_completed_job_reports_text_and_progress(self):
        async def fake(messages, json_mode, max_tokens, temperature, on_chunk):
            on_chunk("he")
            on_chunk("llo")
            return {"content": "hello", "done_reason": "stop", "prompt_tokens": 2, "output_tokens": 2}

        job = self.run_with(fake, "completed", max_tokens=32, temperature=0.1, json_mode=True)
        self.assertEqual(("hello", 5, "stop"), (job["content"], job["chars"], job["done_reason"]))

    def test_model_and_unexpected_errors_fail_the_job(self):
        for error, text in ((OllamaError("no model"), "no model"), (RuntimeError("odd"), "Unexpected")):

            async def fake(error=error, **kwargs):
                raise error

            self.assertIn(text, self.run_with(fake, "failed")["error"])

    def test_cancel_stops_a_running_job(self):
        async def fake(**kwargs):
            await asyncio.sleep(30)

        with patch.object(worker_api._ollama, "chat_stream", fake):
            job_id = self.submit("stop-me")
            self.wait(job_id, "running")
            self.client.post("/v1/cancel", json={"request_id": "stop-me"})
            self.assertEqual("cancelled", self.wait(job_id, "cancelled")["status"])

    def test_old_finished_jobs_are_dropped(self):
        async def fake(**kwargs):
            return {"content": "x"}

        with patch.object(worker_api._ollama, "chat_stream", fake), patch.object(worker_api, "MAX_JOBS", 2):
            first = self.submit("a")
            self.wait(first, "completed")
            for name in ("b", "c"):
                self.wait(self.submit(name), "completed")
        self.assertEqual(404, self.client.get(f"/v1/generate/{first}").status_code)

    def test_validation_and_features(self):
        self.assertEqual(422, self.client.post("/v1/generate", json={"request_id": "x", "messages": []}).status_code)

        async def health():
            return {"reachable": True, "model_loaded": True, "available_models": []}

        with patch.object(worker_api._ollama, "health", health):
            body = self.client.get("/health").json()
        self.assertEqual(["generate"], body["features"])
        self.assertGreater(body["context_length"], 0)


class ChatStreamTests(unittest.TestCase):
    def stream(self, handler, **kwargs):
        real = httpx.AsyncClient

        def client(**options):
            return real(transport=httpx.MockTransport(handler), **options)

        ollama = OllamaClient(base_url="o:1", model="m", num_ctx=8192, keep_alive="1h")
        with patch("server.ollama_client.httpx.AsyncClient", client):
            return asyncio.run(ollama.chat_stream(MESSAGES, **kwargs))

    @staticmethod
    def lines(*items, status=200):
        return lambda request: httpx.Response(status, text="\n".join(json.dumps(i) for i in items) + "\n\n")

    def test_chunks_are_joined_and_context_is_set(self):
        seen, chunks = [], []

        def handler(request):
            seen.append(json.loads(request.content))
            return self.lines(
                {"message": {"content": "a"}}, {"message": {}}, {"done": True, "eval_count": 3}
            )(request)

        result = self.stream(handler, json_mode=True, max_tokens=20, temperature=0.3, on_chunk=chunks.append)
        self.assertEqual(("a", 3, ["a"]), (result["content"], result["output_tokens"], chunks))
        self.assertEqual(8192, seen[0]["options"]["num_ctx"])
        self.assertEqual(("1h", "json", True), (seen[0]["keep_alive"], seen[0]["format"], seen[0]["stream"]))

    def test_failures(self):
        def timeout(request):
            raise httpx.ReadTimeout("slow")

        def refused(request):
            raise httpx.ConnectError("refused")

        for handler, text in (
            (self.lines({}, status=500), "HTTP 500"),
            (self.lines({"error": "bad"}), "bad"),
            (self.lines({"message": {"content": "x"}}), "before completion"),
            (timeout, "sent nothing for"),
            (refused, "Failed to contact"),
        ):
            with self.assertRaisesRegex(OllamaError, text):
                self.stream(handler)
