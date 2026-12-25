"""Tests for GitHub Release 'models list' rendezvous and 6-model discovery."""

import json
import unittest
from unittest.mock import patch

from client.release_discovery import scan_release_models
from server.github_release import (
    DEFAULT_RELEASE_TAG,
    DEFAULT_RELEASE_TITLE,
    recreate_empty_release,
    register_model_url,
    reset_release_body,
)


class _FakeGitHubReleaseStore:
    """In-memory mock of GitHub Releases API."""

    def __init__(self) -> None:
        self.next_id = 1
        self.release = None
        self.calls = []

    def api_request(self, method, url, token=None, payload=None, timeout=20.0):
        self.calls.append((method, url, payload))
        if method == "GET" and f"/releases/tags/{DEFAULT_RELEASE_TAG}" in url:
            if self.release is None:
                from server.github_release import GitHubReleaseError
                raise GitHubReleaseError(f"GitHub API GET {url} failed (404): Not Found")
            return dict(self.release)
        if method == "DELETE":
            self.release = None
            return {}
        if method == "POST" and url.endswith("/releases"):
            self.release = {
                "id": self.next_id,
                "tag_name": payload["tag_name"],
                "name": payload["name"],
                "body": payload["body"],
            }
            self.next_id += 1
            return dict(self.release)
        if method == "PATCH":
            self.release["name"] = payload["name"]
            self.release["body"] = payload["body"]
            return dict(self.release)
        raise AssertionError(f"Unexpected API call: {method} {url}")


class TestReleaseRendezvous(unittest.TestCase):
    def test_init_register_six_models_discover_and_reset(self) -> None:
        store = _FakeGitHubReleaseStore()
        with patch("server.github_release._api_request", side_effect=store.api_request), patch(
            "server.github_release.time.sleep", return_value=None
        ):
            # 1. Workflow start: create/recreate release with title "models list" and body "{}"
            created = recreate_empty_release("owner/repo", token="ghp_test")
            self.assertEqual(created["name"], DEFAULT_RELEASE_TITLE)
            self.assertEqual(created["body"], "{}")

            # 2. Register first 5 models -> client sees not ready
            for idx in range(1, 6):
                register_model_url(
                    "owner/repo",
                    token="ghp_test",
                    model_key=f"model_{idx}",
                    model_url=f"https://m{idx}.trycloudflare.com",
                )
            mid_scan = scan_release_models("owner/repo", token="ghp_test")
            self.assertFalse(mid_scan.all_ready)
            self.assertEqual(mid_scan.ready_count, 5)
            self.assertEqual(mid_scan.missing_slots, ["model_6"])

            # 3. Register 6th model -> client sees all 6 ready
            register_model_url(
                "owner/repo",
                token="ghp_test",
                model_key="model_6",
                model_url="https://m6.trycloudflare.com",
            )
            full_scan = scan_release_models("owner/repo", token="ghp_test")
            self.assertTrue(full_scan.all_ready)
            self.assertEqual(full_scan.ready_count, 6)
            url_map = full_scan.worker_url_map()
            self.assertEqual(url_map["architect"], "https://m1.trycloudflare.com")
            self.assertEqual(url_map["tester"], "https://m6.trycloudflare.com")

            # 4. Workflow end/cancel/error: reset release description to "{}"
            reset_release_body("owner/repo", token="ghp_test")
            self.assertEqual(json.loads(store.release["body"]), {})
            after_reset = scan_release_models("owner/repo", token="ghp_test")
            self.assertFalse(after_reset.all_ready)
            self.assertEqual(after_reset.ready_count, 0)


if __name__ == "__main__":
    unittest.main()
