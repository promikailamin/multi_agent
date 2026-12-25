"""Helpers for extracting and validating Cloudflare Quick Tunnel URLs from logs."""

from __future__ import annotations

import re
import time
from pathlib import Path
from typing import Optional

_TRYCLOUDFLARE_RE = re.compile(
    r"https://[a-z0-9](?:[a-z0-9-]{0,61}[a-z0-9])?\.trycloudflare\.com(?![A-Za-z0-9.-])\b",
    re.IGNORECASE,
)

_SECRET_PATTERNS = [
    re.compile(r"(Bearer\s+)[A-Za-z0-9._~+/=-]+", re.IGNORECASE),
    re.compile(r"((?:TOKEN|SECRET|PASSWORD|API_KEY)\s*[=:]\s*['\"]?)([^\s'\"]+)", re.IGNORECASE),
    re.compile(r"\b(ghp_[A-Za-z0-9]{20,}|github_pat_[A-Za-z0-9_]{20,})\b"),
]


def parse_tunnel_url(log_text: str) -> Optional[str]:
    """Return the first valid https://*.trycloudflare.com URL found in log text."""
    match = _TRYCLOUDFLARE_RE.search(log_text)
    return match.group(0).rstrip("/") if match else None


def wait_for_tunnel_url(
    log_path: Path,
    timeout_seconds: float = 60.0,
    poll_interval: float = 0.5,
) -> Optional[str]:
    """Poll a cloudflared log file until a Quick Tunnel URL appears or timeout expires."""
    deadline = time.monotonic() + timeout_seconds
    while time.monotonic() < deadline:
        if log_path.exists():
            text = log_path.read_text(encoding="utf-8", errors="ignore")
            url = parse_tunnel_url(text)
            if url:
                return url
        time.sleep(poll_interval)
    return None


def redact_secrets(text: str) -> str:
    """Redact bearer tokens, key-value secrets, and GitHub tokens from log strings."""
    result = text
    for pattern in _SECRET_PATTERNS:
        if pattern.groups == 2:
            result = pattern.sub(r"\1[REDACTED]", result)
        elif pattern.groups == 1 and "Bearer" in pattern.pattern:
            result = pattern.sub(r"\1[REDACTED]", result)
        else:
            result = pattern.sub("[REDACTED]", result)
    return result
