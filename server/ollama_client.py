"""Async HTTP client wrapping Ollama's local loopback API."""

from __future__ import annotations

import json
import os
from typing import Any, Callable, Dict, List, Optional

import httpx


class OllamaError(RuntimeError):
    """Raised when Ollama returns an error or cannot be reached."""


class OllamaClient:
    def __init__(
        self,
        base_url: Optional[str] = None,
        model: Optional[str] = None,
        timeout_seconds: float = 900.0,
        num_ctx: Optional[int] = None,
        keep_alive: Any = None,
        stream_timeout_seconds: Optional[float] = None,
    ) -> None:
        raw_host = base_url or os.environ.get("OLLAMA_HOST", "http://127.0.0.1:11434")
        if not raw_host.startswith(("http://", "https://")):
            raw_host = f"http://{raw_host}"
        self.base_url = raw_host.rstrip("/")
        self.model = model or os.environ.get("OLLAMA_MODEL", "qwen2.5-coder:3b-instruct-q4_K_M")
        self.timeout_seconds = timeout_seconds
        # For streamed replies this limits silence between chunks, not the total.
        self.stream_timeout_seconds = stream_timeout_seconds or timeout_seconds
        # Without an explicit num_ctx Ollama uses a small default window and
        # silently truncates long prompts, which drops instructions and code.
        self.num_ctx = num_ctx
        self.keep_alive = keep_alive

    def _build_payload(
        self,
        messages: List[Dict[str, str]],
        json_mode: bool,
        max_tokens: Optional[int],
        temperature: Optional[float],
        stream: bool,
    ) -> Dict[str, Any]:
        payload: Dict[str, Any] = {"model": self.model, "messages": messages, "stream": stream}
        if json_mode:
            payload["format"] = "json"
        options: Dict[str, Any] = {}
        if max_tokens is not None:
            options["num_predict"] = max_tokens
        if temperature is not None:
            options["temperature"] = temperature
        if self.num_ctx:
            options["num_ctx"] = self.num_ctx
        if options:
            payload["options"] = options
        if self.keep_alive is not None:
            payload["keep_alive"] = self.keep_alive
        return payload

    async def chat_stream(
        self,
        messages: List[Dict[str, str]],
        json_mode: bool = False,
        max_tokens: Optional[int] = None,
        temperature: Optional[float] = None,
        on_chunk: Optional[Callable[[str], None]] = None,
    ) -> Dict[str, Any]:
        """Stream a chat completion, reporting each text chunk as it arrives."""
        payload = self._build_payload(messages, json_mode, max_tokens, temperature, stream=True)
        parts: List[str] = []
        final: Optional[Dict[str, Any]] = None
        limit = httpx.Timeout(self.stream_timeout_seconds, connect=30.0)
        try:
            async with httpx.AsyncClient(timeout=limit) as client:
                async with client.stream("POST", f"{self.base_url}/api/chat", json=payload) as resp:
                    if resp.status_code >= 400:
                        body = (await resp.aread()).decode("utf-8", errors="replace")
                        raise OllamaError(f"Ollama returned HTTP {resp.status_code}: {body[:300]}")
                    async for line in resp.aiter_lines():
                        if not line.strip():
                            continue
                        data = json.loads(line)
                        if data.get("error"):
                            raise OllamaError(f"Ollama error: {data['error']}")
                        piece = (data.get("message") or {}).get("content") or ""
                        if piece:
                            parts.append(piece)
                            if on_chunk is not None:
                                on_chunk(piece)
                        if data.get("done"):
                            final = data
                            break
        except OllamaError:
            raise
        except httpx.TimeoutException as exc:
            raise OllamaError(f"Ollama sent nothing for {self.stream_timeout_seconds}s") from exc
        except Exception as exc:
            raise OllamaError(f"Failed to contact Ollama: {exc}") from exc
        if final is None:
            raise OllamaError("Ollama stream ended before completion.")
        return {
            "content": "".join(parts),
            "done_reason": final.get("done_reason"),
            "prompt_tokens": final.get("prompt_eval_count"),
            "output_tokens": final.get("eval_count"),
        }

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
        payload = self._build_payload(messages, json_mode, max_tokens, None, stream=False)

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
