"""Helpers for extracting, waiting on, and health-checking Cloudflare Quick Tunnels."""

from __future__ import annotations

import argparse
import json
import os
import re
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path
from typing import Callable, List, Optional, Tuple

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
    alive_check: Optional[Callable[[], bool]] = None,
) -> Optional[str]:
    """Poll a cloudflared log file until a Quick Tunnel URL appears or timeout expires."""
    deadline = time.monotonic() + timeout_seconds
    while time.monotonic() < deadline:
        if alive_check is not None and not alive_check():
            return None
        if log_path.exists():
            text = log_path.read_text(encoding="utf-8", errors="ignore")
            url = parse_tunnel_url(text)
            if url:
                return url
        time.sleep(poll_interval)
    return None


def check_public_health(
    base_url: str,
    timeout_seconds: float = 8.0,
) -> Tuple[bool, str]:
    """Probe a worker's public /health endpoint through its tunnel."""
    health_url = base_url.strip().rstrip("/") + "/health"
    try:
        with urllib.request.urlopen(health_url, timeout=timeout_seconds) as resp:
            status_code = getattr(resp, "status", 200)
            raw = resp.read().decode("utf-8", errors="replace")
    except urllib.error.HTTPError as exc:
        body = exc.read().decode("utf-8", errors="replace")[:300]
        return False, f"HTTP {exc.code}: {body}"
    except (urllib.error.URLError, TimeoutError, OSError) as exc:
        return False, f"health request failed: {exc}"

    try:
        data = json.loads(raw)
    except json.JSONDecodeError:
        return False, f"invalid health JSON (HTTP {status_code})"
    if not isinstance(data, dict):
        return False, f"invalid health payload (HTTP {status_code})"

    ollama = data.get("ollama") or {}
    reachable = bool(ollama.get("reachable"))
    model_loaded = bool(ollama.get("model_loaded"))
    ready = (
        status_code == 200
        and data.get("status") == "ok"
        and reachable
        and model_loaded
    )
    detail = (
        f"HTTP {status_code} status={data.get('status')} worker={data.get('worker_id')} "
        f"model={data.get('model')} reachable={reachable} model_loaded={model_loaded}"
    )
    return ready, detail


def wait_for_public_health(
    base_url: str,
    timeout_seconds: float = 90.0,
    poll_interval: float = 2.0,
    request_timeout: float = 8.0,
    alive_check: Optional[Callable[[], bool]] = None,
) -> Tuple[bool, str]:
    """Retry the public health check until the worker is ready or the deadline expires."""
    deadline = time.monotonic() + max(0.0, timeout_seconds)
    attempts = 0
    last_detail = "no health checks executed"
    while True:
        attempts += 1
        if alive_check is not None and not alive_check():
            return False, "cloudflared process exited before public health check passed"
        ok, detail = check_public_health(base_url, timeout_seconds=request_timeout)
        last_detail = f"attempt {attempts}: {detail}"
        if ok:
            return True, last_detail
        remaining = deadline - time.monotonic()
        if remaining <= 0:
            return False, last_detail
        time.sleep(min(max(0.0, poll_interval), remaining))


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


def _pid_file_alive(pid_file: Path) -> bool:
    try:
        pid = int(pid_file.read_text(encoding="utf-8").strip())
    except (OSError, ValueError):
        return False
    if pid <= 0:
        return False
    try:
        os.kill(pid, 0)
    except OSError:
        return False
    # A background child can briefly remain a zombie; treat that as exited.
    try:
        stat = Path(f"/proc/{pid}/stat").read_text(encoding="utf-8", errors="ignore")
        state = stat.rsplit(")", 1)[1].split()[0]
        if state == "Z":
            return False
    except (OSError, IndexError):
        pass
    return True


def _alive_check_for(pid_file: Optional[str]) -> Optional[Callable[[], bool]]:
    if not pid_file:
        return None
    path = Path(pid_file)
    return lambda: _pid_file_alive(path)


def main(argv: Optional[List[str]] = None) -> None:
    parser = argparse.ArgumentParser(description="Cloudflare Quick Tunnel readiness helpers.")
    subparsers = parser.add_subparsers(dest="command", required=True)

    wait_url = subparsers.add_parser("wait-url", help="Wait for a Quick Tunnel URL in a log file.")
    wait_url.add_argument("--log", required=True)
    wait_url.add_argument("--timeout", type=float, default=60.0)
    wait_url.add_argument("--interval", type=float, default=0.5)
    wait_url.add_argument("--pid-file", default=None)

    wait_health = subparsers.add_parser("wait-health", help="Wait for the public worker health check.")
    wait_health.add_argument("--url", required=True)
    wait_health.add_argument("--timeout", type=float, default=90.0)
    wait_health.add_argument("--interval", type=float, default=2.0)
    wait_health.add_argument("--request-timeout", type=float, default=8.0)
    wait_health.add_argument("--pid-file", default=None)

    args = parser.parse_args(argv)
    alive = _alive_check_for(args.pid_file)

    if args.command == "wait-url":
        url = wait_for_tunnel_url(
            Path(args.log),
            timeout_seconds=args.timeout,
            poll_interval=args.interval,
            alive_check=alive,
        )
        if not url:
            print("Failed to discover a Cloudflare Quick Tunnel URL.", file=sys.stderr)
            raise SystemExit(1)
        print(url)
        return

    ok, detail = wait_for_public_health(
        args.url,
        timeout_seconds=args.timeout,
        poll_interval=args.interval,
        request_timeout=args.request_timeout,
        alive_check=alive,
    )
    print(detail, file=sys.stderr)
    if not ok:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
