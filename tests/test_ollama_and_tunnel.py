"""Tests for the async Ollama client, tunnel helpers, and logging handlers."""

from __future__ import annotations

import asyncio
import json
import os
import tempfile
import unittest
from contextlib import contextmanager
from pathlib import Path
from unittest.mock import MagicMock, patch

import httpx

from client.logging_config import RedactingFilter, configure_logging, redact_sensitive_text
from server.ollama_client import OllamaClient, OllamaError
from server.tunnel import parse_tunnel_url, redact_secrets, wait_for_tunnel_url


@contextmanager
def mock_async_httpx_client(handler):
    transport = httpx.MockTransport(handler)
    real_client = httpx.AsyncClient

    def _factory(*args, **kwargs):
        kwargs["transport"] = transport
        return real_client(*args, **kwargs)

    with patch("server.ollama_client.httpx.AsyncClient", side_effect=_factory):
        yield


class TestOllamaClient(unittest.TestCase):
    def test_client_normalizes_host_and_reads_environment(self) -> None:
        with patch.dict(os.environ, {"OLLAMA_HOST": "127.0.0.1:11434", "OLLAMA_MODEL": "env-model:1b"}, clear=True):
            client = OllamaClient()
        self.assertEqual(client.base_url, "http://127.0.0.1:11434")
        self.assertEqual(client.model, "env-model:1b")

    def test_health_reports_loaded_model_exact_and_tag_prefix(self) -> None:
        models = [{"name": "qwen2.5-coder:7b"}, {"name": "llama3:latest"}]

        def handler(request: httpx.Request) -> httpx.Response:
            self.assertEqual(str(request.url), "http://localhost:11434/api/tags")
            return httpx.Response(200, json={"models": models})

        with mock_async_httpx_client(handler):
            exact = asyncio.run(OllamaClient(base_url="http://localhost:11434", model="qwen2.5-coder:7b").health())
            untagged = asyncio.run(OllamaClient(base_url="http://localhost:11434", model="llama3").health())
            missing = asyncio.run(OllamaClient(base_url="http://localhost:11434", model="missing:1b").health())

        self.assertTrue(exact["reachable"])
        self.assertTrue(exact["model_loaded"])
        self.assertTrue(untagged["model_loaded"])
        self.assertTrue(missing["reachable"])
        self.assertFalse(missing["model_loaded"])
        self.assertEqual(missing["available_models"], ["qwen2.5-coder:7b", "llama3:latest"])

    def test_health_returns_unreachable_on_transport_failure(self) -> None:
        def handler(request: httpx.Request) -> httpx.Response:
            raise httpx.ConnectError("refused", request=request)

        with mock_async_httpx_client(handler):
            result = asyncio.run(OllamaClient(base_url="http://localhost:11434").health())
        self.assertFalse(result["reachable"])
        self.assertFalse(result["model_loaded"])
        self.assertIn("refused", result["error"])

    def test_health_returns_unreachable_on_http_error(self) -> None:
        with mock_async_httpx_client(lambda request: httpx.Response(500, text="boom")):
            result = asyncio.run(OllamaClient(base_url="http://localhost:11434").health())
        self.assertFalse(result["reachable"])
        self.assertIn("500", result["error"])

    def test_chat_posts_json_mode_and_returns_content(self) -> None:
        captured = {}

        def handler(request: httpx.Request) -> httpx.Response:
            captured["url"] = str(request.url)
            captured["payload"] = json.loads(request.content)
            return httpx.Response(200, json={"message": {"role": "assistant", "content": '{"ok": true}'}})

        messages = [{"role": "user", "content": "hi"}]
        with mock_async_httpx_client(handler):
            content = asyncio.run(
                OllamaClient(base_url="http://localhost:11434", model="m:1b", timeout_seconds=5).chat(
                    messages, json_mode=True, max_tokens=128
                )
            )
        self.assertEqual(content, '{"ok": true}')
        self.assertEqual(captured["url"], "http://localhost:11434/api/chat")
        self.assertEqual(captured["payload"]["model"], "m:1b")
        self.assertEqual(captured["payload"]["messages"], messages)
        self.assertFalse(captured["payload"]["stream"])
        self.assertEqual(captured["payload"]["format"], "json")
        self.assertEqual(captured["payload"]["options"], {"num_predict": 128})

    def test_chat_text_mode_and_default_options(self) -> None:
        captured = {}

        def handler(request: httpx.Request) -> httpx.Response:
            captured["payload"] = json.loads(request.content)
            return httpx.Response(200, json={"message": {"content": "plain"}})

        with mock_async_httpx_client(handler):
            content = asyncio.run(
                OllamaClient(base_url="https://ollama.example.test").chat(
                    [{"role": "user", "content": "hi"}], json_mode=False
                )
            )
        self.assertEqual(content, "plain")
        self.assertNotIn("format", captured["payload"])
        self.assertNotIn("options", captured["payload"])

    def test_chat_errors_are_wrapped(self) -> None:
        def timeout_handler(request: httpx.Request) -> httpx.Response:
            raise httpx.ReadTimeout("slow", request=request)

        with mock_async_httpx_client(timeout_handler), self.assertRaisesRegex(OllamaError, "timed out"):
            asyncio.run(OllamaClient(timeout_seconds=1).chat([{"role": "user", "content": "x"}]))

        with mock_async_httpx_client(
            lambda request: httpx.Response(500, text="model exploded")
        ), self.assertRaisesRegex(OllamaError, "HTTP 500") as ctx:
            asyncio.run(OllamaClient().chat([{"role": "user", "content": "x"}]))
        self.assertIn("model exploded", str(ctx.exception))

        def network_handler(request: httpx.Request) -> httpx.Response:
            raise httpx.ConnectError("refused", request=request)

        with mock_async_httpx_client(network_handler), self.assertRaisesRegex(OllamaError, "Failed to contact"):
            asyncio.run(OllamaClient().chat([{"role": "user", "content": "x"}]))

    def test_chat_rejects_missing_or_non_string_content(self) -> None:
        for payload in ({}, {"message": {}}, {"message": {"content": 123}}, {"message": {"content": None}}):
            with self.subTest(payload=payload), mock_async_httpx_client(
                lambda request, p=payload: httpx.Response(200, json=p)
            ), self.assertRaisesRegex(OllamaError, "missing string message.content"):
                asyncio.run(OllamaClient().chat([{"role": "user", "content": "x"}]))


class TestTunnelAndLogging(unittest.TestCase):
    def test_parse_tunnel_url_extracts_https_quick_tunnel(self) -> None:
        self.assertEqual(
            parse_tunnel_url("INF | https://silver-fox-run.trycloudflare.com |"),
            "https://silver-fox-run.trycloudflare.com",
        )
        self.assertIsNone(parse_tunnel_url("https://example.com is not a tunnel"))
        self.assertIsNone(parse_tunnel_url("https://foo.trycloudflare.com.evil.test/"))
        self.assertEqual(
            parse_tunnel_url("https://api.trycloudflare.com/path"),
            "https://api.trycloudflare.com",
        )

    def test_wait_for_tunnel_url_reads_file_and_handles_timeout(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            log = Path(tmp) / "cloudflared.log"
            log.write_text("INF | https://alpha-beta.trycloudflare.com |\n", encoding="utf-8")
            self.assertEqual(wait_for_tunnel_url(log, timeout_seconds=1), "https://alpha-beta.trycloudflare.com")
            self.assertIsNone(wait_for_tunnel_url(Path(tmp) / "missing.log", timeout_seconds=0))

    def test_wait_for_tunnel_url_keeps_polling_until_url_appears(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            log = Path(tmp) / "cloudflared.log"
            log.write_text("booting\n", encoding="utf-8")
            checks = {"n": 0}
            real_read = Path.read_text

            def fake_read(self, *args, **kwargs):
                checks["n"] += 1
                return "url: https://late-tunnel.trycloudflare.com\n" if checks["n"] >= 3 else real_read(self, *args, **kwargs)

            with patch.object(Path, "read_text", fake_read), patch("server.tunnel.time.sleep", return_value=None):
                url = wait_for_tunnel_url(log, timeout_seconds=5, poll_interval=0)
        self.assertEqual(url, "https://late-tunnel.trycloudflare.com")
        self.assertEqual(checks["n"], 3)

    def test_redact_secrets_covers_bearer_key_values_and_github_tokens(self) -> None:
        pat = "github_pat_" + "z" * 30
        raw = (
            "Authorization: Bearer abc123SECRET TOKEN=plainsecret "
            f"PASSWORD: 'pw' {pat} ghp_" + "q" * 30
        )
        redacted = redact_secrets(raw)
        for secret in ("abc123SECRET", "plainsecret", "'pw'", "pw", pat, "q" * 30):
            self.assertNotIn(secret, redacted)
        self.assertIn("Authorization: Bearer [REDACTED]", redacted)
        self.assertIn("TOKEN=[REDACTED]", redacted)

    def test_redacting_filter_mutates_message_and_string_args(self) -> None:
        record = MagicMock()
        record.msg = "token=%s"
        record.args = ("ghp_" + "a" * 30,)
        record.getMessage.return_value = f"token={'ghp_' + 'a' * 30}"
        self.assertTrue(RedactingFilter().filter(record))
        self.assertEqual(record.msg, "token=[REDACTED]")
        self.assertEqual(record.args, ())
        self.assertEqual(redact_sensitive_text("nothing secret"), "nothing secret")

    def test_configure_logging_adds_file_handler_once_and_redacts(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            log_file = Path(tmp) / "logs" / "agent.log"
            logger = configure_logging(log_file=log_file, reset=True)
            logger.info("token=%s", "ghp_" + "b" * 30)
            for handler in logger.handlers:
                handler.flush()
            unique = configure_logging(log_file=log_file, reset=False)
            matching = [
                h
                for h in unique.handlers
                if h.__class__.__name__ == "FileHandler" and Path(h.baseFilename).resolve() == log_file.resolve()
            ]
            self.assertEqual(len(matching), 1)
            content = log_file.read_text(encoding="utf-8")
            self.assertNotIn("b" * 30, content)
            self.assertIn("[REDACTED]", content)


if __name__ == "__main__":
    unittest.main()
