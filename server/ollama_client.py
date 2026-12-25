"""Async HTTP client wrapping Ollama's local loopback API."""

from __future__ import annotations

import os
from typing import Any, Dict, List, Optional

import httpx


class OllamaError(RuntimeError):
    """Raised when Ollama returns an error or cannot be reached."""


class OllamaClient:
    def __init__(
        self,
        base_url: Optional[str] = None,
        model: Optional[str] = None,
        timeout_seconds: float = 900.0,
    ) -> None:
        raw_host = base_url or os.environ.get("OLLAMA_HOST", "http://127.0.0.1:11434")
        if not raw_host.startswith(("http://", "https://")):
            raw_host = f"http://{raw_host}"
        self.base_url = raw_host.rstrip("/")
        self.model = model or os.environ.get("OLLAMA_MODEL", "qwen2.5-coder:3b-instruct-q4_K_M")
        self.timeout_seconds = timeout_seconds

    async def health(self) -> Dict[str, Any]:
        """Check whether Ollama is reachable and whether the configured model is pulled."""
        try:
            async with httpx.AsyncClient(timeout=5.0) as client:
                resp = await client.get(f"{self.base_url}/api/tags")
                resp.raise_for_status()
                data = resp.json()
        except Exception as exc:
            return {"reachable": False, "model_loaded": False, "error": str(exc)}

        models = [m.get("name", "") for m in data.get("models", [])]
        model_loaded = any(
            m == self.model or m.startswith(f"{self.model}:") for m in models
        )
        return {
            "reachable": True,
            "model_loaded": model_loaded,
            "available_models": models,
        }

    async def chat(
        self,
        messages: List[Dict[str, str]],
        json_mode: bool = True,
        max_tokens: Optional[int] = None,
    ) -> str:
        """Send a non-streaming chat request to Ollama and return the message content."""
        payload: Dict[str, Any] = {
            "model": self.model,
            "messages": messages,
            "stream": False,
        }
        if json_mode:
            payload["format"] = "json"
        options: Dict[str, Any] = {}
        if json_mode:
            options["temperature"] = 0
        if max_tokens is not None:
            options["num_predict"] = max_tokens
        if options:
            payload["options"] = options

        try:
            async with httpx.AsyncClient(timeout=self.timeout_seconds) as client:
                resp = await client.post(f"{self.base_url}/api/chat", json=payload)
                resp.raise_for_status()
                data = resp.json()
        except httpx.TimeoutException as exc:
            raise OllamaError(
                f"Ollama inference timed out after {self.timeout_seconds}s"
            ) from exc
        except httpx.HTTPStatusError as exc:
            raise OllamaError(
                f"Ollama returned HTTP {exc.response.status_code}: {exc.response.text[:300]}"
            ) from exc
        except Exception as exc:
            raise OllamaError(f"Failed to contact Ollama: {exc}") from exc

        message = data.get("message") or {}
        content = message.get("content")
        if not isinstance(content, str):
            raise OllamaError("Ollama response missing string message.content")
        return content
