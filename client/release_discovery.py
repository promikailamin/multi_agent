"""Client-side discovery of the 6 worker URLs from the GitHub 'models list' release."""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import Dict, List, Optional
from urllib.parse import urlparse

from server.github_release import (
    DEFAULT_RELEASE_TAG,
    SLOT_TO_WORKER,
    GitHubReleaseError,
    fetch_release_models,
)

EXPECTED_SLOTS: List[str] = ["model_1", "model_2", "model_3", "model_4", "model_5", "model_6"]


def _is_valid_http_url(url: str) -> bool:
    try:
        parsed = urlparse(url)
    except ValueError:
        return False
    return parsed.scheme in {"http", "https"} and bool(parsed.netloc)


@dataclass
class ReleaseDiscoveryResult:
    repo: str
    tag: str
    models: Dict[str, str]
    ready_count: int
    total_expected: int
    all_ready: bool
    missing_slots: List[str]
    last_error: Optional[str] = None
    unhealthy_slots: List[str] = field(default_factory=list)

    def worker_url_map(self) -> Dict[str, str]:
        """Map model_1..model_6 keys to worker IDs (architect..tester)."""
        mapping: Dict[str, str] = {}
        for slot, worker_id in SLOT_TO_WORKER.items():
            if slot in self.models and self.models[slot]:
                mapping[worker_id] = self.models[slot]
        return mapping


def scan_release_models(
    repo: str,
    tag: str = DEFAULT_RELEASE_TAG,
    token: Optional[str] = None,
) -> ReleaseDiscoveryResult:
    """Fetch the 'models list' release once and check whether all 6 models are listed."""
    models = fetch_release_models(repo=repo, tag=tag, token=token)
    present = {
        slot: models[slot]
        for slot in EXPECTED_SLOTS
        if slot in models and _is_valid_http_url(models[slot])
    }
    missing = [slot for slot in EXPECTED_SLOTS if slot not in present]
    return ReleaseDiscoveryResult(
        repo=repo,
        tag=tag,
        models=present,
        ready_count=len(present),
        total_expected=len(EXPECTED_SLOTS),
        all_ready=(len(missing) == 0),
        missing_slots=missing,
    )


def wait_for_all_models(
    repo: str,
    tag: str = DEFAULT_RELEASE_TAG,
    token: Optional[str] = None,
    timeout_seconds: float = 900.0,
    poll_interval: float = 10.0,
) -> ReleaseDiscoveryResult:
    """Poll the 'models list' release until all 6 model URLs appear, tolerating transient errors."""
    deadline = time.monotonic() + timeout_seconds
    last_result = ReleaseDiscoveryResult(
        repo=repo,
        tag=tag,
        models={},
        ready_count=0,
        total_expected=len(EXPECTED_SLOTS),
        all_ready=False,
        missing_slots=list(EXPECTED_SLOTS),
    )

    while True:
        try:
            last_result = scan_release_models(repo=repo, tag=tag, token=token)
            if last_result.all_ready:
                return last_result
        except GitHubReleaseError as exc:
            last_result.last_error = str(exc)

        if time.monotonic() >= deadline:
            return last_result
        time.sleep(poll_interval)
