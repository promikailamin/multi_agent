"""GitHub Release rendezvous helper for the 'models list' registry."""

from __future__ import annotations

import json
import os
import random
import time
import urllib.error
import urllib.request
from typing import Any, Dict, Optional

DEFAULT_RELEASE_TAG = "models-list"
DEFAULT_RELEASE_TITLE = "models list"

SLOT_TO_WORKER: Dict[str, str] = {
    "model_1": "architect",
    "model_2": "developer",
    "model_3": "debugger",
    "model_4": "worker",
    "model_5": "reviewer",
    "model_6": "tester",
}

WORKER_TO_SLOT: Dict[str, str] = {v: k for k, v in SLOT_TO_WORKER.items()}


class GitHubReleaseError(RuntimeError):
    """Raised when a GitHub Release API operation fails."""


def _api_request(
    method: str,
    url: str,
    token: Optional[str] = None,
    payload: Optional[Dict[str, Any]] = None,
    timeout: float = 20.0,
) -> Dict[str, Any]:
    headers = {
        "Accept": "application/vnd.github+json",
        "X-GitHub-Api-Version": "2022-11-28",
        "User-Agent": "distributed-coding-agent",
    }
    if token:
        headers["Authorization"] = f"Bearer {token}"

    data: Optional[bytes] = None
    if payload is not None:
        headers["Content-Type"] = "application/json"
        data = json.dumps(payload).encode("utf-8")

    req = urllib.request.Request(url, data=data, headers=headers, method=method)
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            raw = resp.read().decode("utf-8")
            return json.loads(raw) if raw else {}
    except urllib.error.HTTPError as exc:
        body = exc.read().decode("utf-8", errors="ignore")
        raise GitHubReleaseError(f"GitHub API {method} {url} failed ({exc.code}): {body[:300]}") from exc
    except urllib.error.URLError as exc:
        raise GitHubReleaseError(f"GitHub API {method} {url} network error: {exc.reason}") from exc


def get_release_by_tag(
    repo: str,
    tag: str = DEFAULT_RELEASE_TAG,
    token: Optional[str] = None,
) -> Optional[Dict[str, Any]]:
    """Return the release object for `tag`, or None if it does not exist (404)."""
    url = f"https://api.github.com/repos/{repo}/releases/tags/{tag}"
    try:
        return _api_request("GET", url, token=token)
    except GitHubReleaseError as exc:
        if "(404)" in str(exc):
            return None
        raise


def recreate_empty_release(
    repo: str,
    token: str,
    tag: str = DEFAULT_RELEASE_TAG,
    title: str = DEFAULT_RELEASE_TITLE,
    target_commitish: Optional[str] = None,
) -> Dict[str, Any]:
    """Delete any existing release with `tag` and create a fresh one with body '{}'."""
    existing = get_release_by_tag(repo, tag=tag, token=token)
    if existing and "id" in existing:
        delete_url = f"https://api.github.com/repos/{repo}/releases/{existing['id']}"
        try:
            _api_request("DELETE", delete_url, token=token)
        except GitHubReleaseError as exc:
            if "(404)" not in str(exc):
                raise

    create_url = f"https://api.github.com/repos/{repo}/releases"
    payload: Dict[str, Any] = {
        "tag_name": tag,
        "name": title,
        "body": "{}",
        "draft": False,
        "prerelease": False,
    }
    if target_commitish:
        payload["target_commitish"] = target_commitish
    return _api_request("POST", create_url, token=token, payload=payload)


def parse_models_body(body: Optional[str]) -> Dict[str, str]:
    """Parse release description JSON into a clean {model_key: url} dict."""
    if not body or not body.strip():
        return {}
    try:
        data = json.loads(body)
    except json.JSONDecodeError:
        return {}
    if not isinstance(data, dict):
        return {}
    return {
        str(k): str(v).rstrip("/")
        for k, v in data.items()
        if isinstance(k, str) and isinstance(v, str) and v.strip()
    }


def register_model_url(
    repo: str,
    token: str,
    model_key: str,
    model_url: str,
    tag: str = DEFAULT_RELEASE_TAG,
    title: str = DEFAULT_RELEASE_TITLE,
    max_retries: int = 8,
) -> Dict[str, str]:
    """Fetch the 'models list' release, add model_key: model_url, and verify persistence."""
    clean_url = model_url.strip().rstrip("/")
    for attempt in range(1, max_retries + 1):
        release = get_release_by_tag(repo, tag=tag, token=token)
        if release is None:
            # Wait briefly so concurrent runners don't both delete/recreate each other's release.
            time.sleep(0.5 + random.uniform(0.2, 1.0))
            release = get_release_by_tag(repo, tag=tag, token=token)
            if release is None:
                try:
                    release = recreate_empty_release(repo, token=token, tag=tag, title=title)
                except GitHubReleaseError:
                    release = get_release_by_tag(repo, tag=tag, token=token)
                    if release is None:
                        continue

        release_id = release["id"]
        models = parse_models_body(release.get("body"))
        if models.get(model_key) == clean_url and attempt > 1:
            return models
        models[model_key] = clean_url

        patch_url = f"https://api.github.com/repos/{repo}/releases/{release_id}"
        try:
            _api_request(
                "PATCH",
                patch_url,
                token=token,
                payload={
                    "name": title,
                    "body": json.dumps(models, indent=2, sort_keys=True),
                },
            )
        except GitHubReleaseError:
            if attempt < max_retries:
                time.sleep(0.5 + random.uniform(0.2, 1.0))
                continue
            raise

        # Re-read to detect concurrent read-modify-write overwrite from sibling runners.
        time.sleep(0.4 + random.uniform(0.1, 0.9))
        verified = get_release_by_tag(repo, tag=tag, token=token)
        verified_models = parse_models_body(verified.get("body") if verified else None)
        if verified_models.get(model_key) == clean_url:
            return verified_models

        if attempt < max_retries:
            time.sleep(0.5 + random.uniform(0.2, 1.0))

    raise GitHubReleaseError(
        f"Failed to persist {model_key} in release '{title}' after {max_retries} attempts."
    )


def ensure_model_registered(
    repo: str,
    token: str,
    model_key: str,
    model_url: str,
    tag: str = DEFAULT_RELEASE_TAG,
    title: str = DEFAULT_RELEASE_TITLE,
) -> Dict[str, str]:
    """Heartbeat check: re-register only if this worker's key is missing or stale."""
    clean_url = model_url.strip().rstrip("/")
    current = fetch_release_models(repo, tag=tag, token=token)
    if current.get(model_key) == clean_url:
        return current
    return register_model_url(
        repo=repo,
        token=token,
        model_key=model_key,
        model_url=clean_url,
        tag=tag,
        title=title,
    )


def reset_release_body(
    repo: str,
    token: str,
    tag: str = DEFAULT_RELEASE_TAG,
    title: str = DEFAULT_RELEASE_TITLE,
    max_retries: int = 4,
) -> Dict[str, Any]:
    """Set the release description back to '{}' (zero JSON) with transient-error retries."""
    last_err: Optional[Exception] = None
    for attempt in range(1, max_retries + 1):
        try:
            release = get_release_by_tag(repo, tag=tag, token=token)
            if release is None:
                return recreate_empty_release(repo, token=token, tag=tag, title=title)
            patch_url = f"https://api.github.com/repos/{repo}/releases/{release['id']}"
            return _api_request(
                "PATCH",
                patch_url,
                token=token,
                payload={"name": title, "body": "{}"},
            )
        except GitHubReleaseError as exc:
            last_err = exc
            if attempt < max_retries:
                time.sleep(1.0 * attempt)
    raise GitHubReleaseError(f"Failed to reset release '{title}' after {max_retries} attempts: {last_err}")


def fetch_release_models(
    repo: str,
    tag: str = DEFAULT_RELEASE_TAG,
    token: Optional[str] = None,
) -> Dict[str, str]:
    """Fetch and parse the {model_1..model_6: url} map from the release."""
    release = get_release_by_tag(repo, tag=tag, token=token)
    if release is None:
        return {}
    return parse_models_body(release.get("body"))


def main() -> None:
    """Simple CLI helper invoked by .github/workflows/models.yml."""
    import sys

    if len(sys.argv) < 2:
        raise SystemExit("Usage: python -m server.github_release <init|register|heartbeat|reset>")

    action = sys.argv[1]
    repo = os.environ.get("GITHUB_REPOSITORY", "").strip()
    token = os.environ.get("PAT_TOKEN", "").strip()
    if not repo or not token:
        raise SystemExit("ERROR: GITHUB_REPOSITORY and PAT_TOKEN environment variables are required.")

    tag = os.environ.get("RELEASE_TAG", DEFAULT_RELEASE_TAG)
    title = os.environ.get("RELEASE_TITLE", DEFAULT_RELEASE_TITLE)

    if action == "init":
        ref_sha = os.environ.get("GITHUB_SHA")
        recreate_empty_release(repo, token=token, tag=tag, title=title, target_commitish=ref_sha)
        print(f"Created/recreated release '{title}' (tag={tag}) with body '{{}}'.")
    elif action == "register":
        model_key = os.environ["MODEL_KEY"]
        model_url = os.environ["TUNNEL_URL"]
        models = register_model_url(repo, token=token, model_key=model_key, model_url=model_url, tag=tag, title=title)
        print(f"Registered {model_key} in '{title}'. Total models listed: {len(models)}/6.")
    elif action == "heartbeat":
        model_key = os.environ["MODEL_KEY"]
        model_url = os.environ["TUNNEL_URL"]
        ensure_model_registered(repo, token=token, model_key=model_key, model_url=model_url, tag=tag, title=title)
    elif action == "reset":
        reset_release_body(repo, token=token, tag=tag, title=title)
        print(f"Reset release '{title}' (tag={tag}) description to '{{}}'.")
    else:
        raise SystemExit(f"Unknown action: {action}")


if __name__ == "__main__":
    main()
