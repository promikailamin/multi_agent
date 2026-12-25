"""Additional tests for GitHub Release rendezvous, discovery, and retries."""

from __future__ import annotations

import io
import json
import os
import sys
import unittest
import urllib.error
from contextlib import redirect_stdout
from unittest.mock import patch

from client.release_discovery import (
    EXPECTED_SLOTS,
    ReleaseDiscoveryResult,
    scan_release_models,
    wait_for_all_models,
)
from server import github_release
from server.github_release import (
    DEFAULT_RELEASE_TAG,
    SLOT_TO_WORKER,
    GitHubReleaseError,
    _api_request,
    ensure_model_registered,
    fetch_release_models,
    get_release_by_tag,
    main,
    parse_models_body,
    recreate_empty_release,
    register_model_url,
    reset_release_body,
)


class _FakeResponse:
    def __init__(self, payload):
        self._raw = json.dumps(payload).encode() if payload is not None else b""

    def read(self):
        return self._raw

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        return False


class TestGitHubApiRequest(unittest.TestCase):
    def test_api_request_builds_headers_and_decodes_json(self) -> None:
        captured = {}

        def fake_urlopen(req, timeout):
            captured["method"] = req.get_method()
            captured["url"] = req.full_url
            captured["headers"] = {k.lower(): v for k, v in req.header_items()}
            captured["data"] = req.data
            captured["timeout"] = timeout
            return _FakeResponse({"id": 7, "name": "models list"})

        with patch("urllib.request.urlopen", side_effect=fake_urlopen):
            result = _api_request("PATCH", "https://api.github.com/x", token="tok", payload={"a": 1}, timeout=3)
        self.assertEqual(result, {"id": 7, "name": "models list"})
        self.assertEqual(captured["method"], "PATCH")
        self.assertEqual(captured["headers"]["authorization"], "Bearer tok")
        self.assertEqual(captured["headers"]["content-type"], "application/json")
        self.assertEqual(captured["headers"]["x-github-api-version"], "2022-11-28")
        self.assertEqual(json.loads(captured["data"]), {"a": 1})
        self.assertEqual(captured["timeout"], 3)

    def test_api_request_handles_empty_response_and_get_without_token(self) -> None:
        captured = {}

        def fake_urlopen(req, timeout):
            captured["auth"] = req.get_header("Authorization")
            captured["data"] = req.data
            return _FakeResponse(None)

        with patch("urllib.request.urlopen", side_effect=fake_urlopen):
            self.assertEqual(_api_request("GET", "https://api.github.com/x"), {})
        self.assertIsNone(captured["auth"])
        self.assertIsNone(captured["data"])

    def test_api_request_wraps_http_and_network_errors(self) -> None:
        err = urllib.error.HTTPError(
            "https://api.github.com/x", 404, "Not Found", {}, io.BytesIO(b'{"message":"Not Found"}')
        )
        with patch("urllib.request.urlopen", side_effect=err), self.assertRaisesRegex(
            GitHubReleaseError, r"\(404\).*Not Found"
        ):
            _api_request("GET", "https://api.github.com/x")

        with patch("urllib.request.urlopen", side_effect=urllib.error.URLError("dns down")), self.assertRaisesRegex(
            GitHubReleaseError, "network error: dns down"
        ):
            _api_request("GET", "https://api.github.com/x")


class TestReleaseHelpers(unittest.TestCase):
    def test_parse_models_body_filters_bad_values(self) -> None:
        self.assertEqual(parse_models_body(None), {})
        self.assertEqual(parse_models_body("not-json"), {})
        self.assertEqual(parse_models_body("[]"), {})
        self.assertEqual(
            parse_models_body('{"model_1": "https://a.test/", "bad": 3, "empty": "  ", "model_2": "ok"}'),
            {"model_1": "https://a.test", "model_2": "ok"},
        )

    def test_get_release_by_tag_404_and_success(self) -> None:
        with patch.object(github_release, "_api_request", return_value={"id": 1}):
            self.assertEqual(get_release_by_tag("o/r", token="t"), {"id": 1})
        with patch.object(
            github_release, "_api_request", side_effect=GitHubReleaseError("GitHub API GET x failed (404): no")
        ):
            self.assertIsNone(get_release_by_tag("o/r", token="t"))
        with patch.object(
            github_release, "_api_request", side_effect=GitHubReleaseError("GitHub API GET x failed (500): no")
        ), self.assertRaises(GitHubReleaseError):
            get_release_by_tag("o/r", token="t")

    def test_recreate_empty_release_deletes_existing_and_posts(self) -> None:
        calls = []

        def fake_request(method, url, token=None, payload=None, timeout=20.0):
            calls.append((method, url, payload))
            if method == "GET":
                return {"id": 99}
            if method == "DELETE":
                return {}
            if method == "POST":
                return {"id": 100, **payload}
            raise AssertionError(method)

        with patch.object(github_release, "_api_request", side_effect=fake_request):
            created = recreate_empty_release(
                "o/r", token="t", target_commitish="abc123"
            )
        self.assertEqual(created["body"], "{}")
        self.assertEqual(created["name"], "models list")
        self.assertEqual(created["tag_name"], DEFAULT_RELEASE_TAG)
        self.assertEqual(created["target_commitish"], "abc123")
        self.assertEqual([c[0] for c in calls], ["GET", "DELETE", "POST"])

    def test_recreate_empty_release_ignores_missing_delete_target(self) -> None:
        calls = []

        def fake_request(method, url, token=None, payload=None, timeout=20.0):
            calls.append(method)
            if method == "GET":
                return {"id": 99}
            if method == "DELETE":
                raise GitHubReleaseError("GitHub API DELETE x failed (404): gone")
            return {"id": 100, **payload}

        with patch.object(github_release, "_api_request", side_effect=fake_request):
            created = recreate_empty_release("o/r", token="t")
        self.assertEqual(created["id"], 100)
        self.assertEqual(calls, ["GET", "DELETE", "POST"])

    def test_reset_release_body_patches_existing_and_retries(self) -> None:
        calls = {"n": 0}

        def fake_request(method, url, token=None, payload=None, timeout=20.0):
            calls["n"] += 1
            if calls["n"] == 1:
                raise GitHubReleaseError("temporary 502")
            return {"id": 1, "name": payload["name"], "body": payload["body"]}

        with patch.object(github_release, "get_release_by_tag", return_value={"id": 1}), patch.object(
            github_release, "_api_request", side_effect=fake_request
        ), patch("server.github_release.time.sleep", return_value=None):
            result = reset_release_body("o/r", token="t", max_retries=3)
        self.assertEqual(result["body"], "{}")
        self.assertEqual(calls["n"], 2)

    def test_reset_release_body_recreates_when_release_missing(self) -> None:
        with patch.object(github_release, "get_release_by_tag", return_value=None), patch.object(
            github_release, "recreate_empty_release", return_value={"id": 5, "body": "{}"}
        ) as recreate:
            result = reset_release_body("o/r", token="t")
        self.assertEqual(result["body"], "{}")
        recreate.assert_called_once()

    def test_reset_release_body_raises_after_exhausting_retries(self) -> None:
        with patch.object(github_release, "get_release_by_tag", return_value={"id": 1}), patch.object(
            github_release, "_api_request", side_effect=GitHubReleaseError("still broken")
        ), patch("server.github_release.time.sleep", return_value=None), self.assertRaisesRegex(
            GitHubReleaseError, "Failed to reset release"
        ):
            reset_release_body("o/r", token="t", max_retries=2)

    def test_register_model_url_creates_missing_release(self) -> None:
        state = {"release": None, "next_id": 1}
        calls = []

        def fake_request(method, url, token=None, payload=None, timeout=20.0):
            calls.append((method, url))
            if method == "GET":
                if state["release"] is None:
                    raise GitHubReleaseError(f"GitHub API GET {url} failed (404): Not Found")
                return dict(state["release"])
            if method == "POST":
                state["release"] = {
                    "id": state["next_id"],
                    "name": payload["name"],
                    "tag_name": payload["tag_name"],
                    "body": payload["body"],
                }
                return dict(state["release"])
            if method == "PATCH":
                state["release"]["body"] = payload["body"]
                state["release"]["name"] = payload["name"]
                return dict(state["release"])
            raise AssertionError(method)

        with patch.object(github_release, "_api_request", side_effect=fake_request), patch(
            "server.github_release.time.sleep", return_value=None
        ):
            models = register_model_url(
                "o/r", token="t", model_key="model_1", model_url="https://m1.trycloudflare.com/"
            )
        self.assertEqual(models, {"model_1": "https://m1.trycloudflare.com"})
        methods = [c[0] for c in calls]
        self.assertIn("POST", methods)
        self.assertIn("PATCH", methods)

    def test_register_model_url_retries_when_verification_loses_update(self) -> None:
        state = {"release": None, "patches": 0, "lose_next": True}

        def fake_request(method, url, token=None, payload=None, timeout=20.0):
            if method == "GET":
                return dict(state["release"])
            if method == "PATCH":
                state["patches"] += 1
                if not state["lose_next"]:
                    state["release"]["body"] = payload["body"]
                state["lose_next"] = False
                return dict(state["release"])
            raise AssertionError(method)

        state["release"] = {"id": 1, "name": "models list", "body": "{}"}
        with patch.object(github_release, "_api_request", side_effect=fake_request), patch(
            "server.github_release.time.sleep", return_value=None
        ):
            models = register_model_url(
                "o/r", token="t", model_key="model_1", model_url="https://m1.trycloudflare.com", max_retries=3
            )
        self.assertEqual(models, {"model_1": "https://m1.trycloudflare.com"})
        self.assertEqual(state["patches"], 2)

    def test_register_model_url_fails_after_max_retries(self) -> None:
        state = {"release": {"id": 1, "name": "models list", "body": "{}"}}

        def fake_request(method, url, token=None, payload=None, timeout=20.0):
            if method == "GET":
                return dict(state["release"])
            if method == "PATCH":
                # Simulate a sibling runner always overwriting this key.
                return dict(state["release"])
            raise AssertionError(method)

        with patch.object(github_release, "_api_request", side_effect=fake_request), patch(
            "server.github_release.time.sleep", return_value=None
        ), self.assertRaisesRegex(GitHubReleaseError, "Failed to persist model_1"):
            register_model_url(
                "o/r", token="t", model_key="model_1", model_url="https://m1.test", max_retries=2
            )

    def test_register_model_url_returns_early_when_key_persisted_on_retry(self) -> None:
        state = {"gets": 0, "patches": 0}

        def fake_request(method, url, token=None, payload=None, timeout=20.0):
            if method == "GET":
                state["gets"] += 1
                body = "{}" if state["gets"] == 1 else '{"model_1": "https://m1.test"}'
                return {"id": 1, "name": "models list", "body": body}
            if method == "PATCH":
                state["patches"] += 1
                raise GitHubReleaseError("temporary PATCH failure")
            raise AssertionError(method)

        with patch.object(github_release, "_api_request", side_effect=fake_request), patch(
            "server.github_release.time.sleep", return_value=None
        ):
            models = register_model_url(
                "o/r", token="t", model_key="model_1", model_url="https://m1.test", max_retries=3
            )
        self.assertEqual(models["model_1"], "https://m1.test")
        self.assertEqual(state["patches"], 1)
        self.assertEqual(state["gets"], 2)

    def test_ensure_model_registered_heartbeat(self) -> None:
        with patch.object(github_release, "fetch_release_models", return_value={"model_1": "https://m1.test"}):
            current = ensure_model_registered(
                "o/r", token="t", model_key="model_1", model_url="https://m1.test/"
            )
        self.assertEqual(current, {"model_1": "https://m1.test"})

        with patch.object(github_release, "fetch_release_models", return_value={}), patch.object(
            github_release, "register_model_url", return_value={"model_2": "https://m2.test"}
        ) as register:
            result = ensure_model_registered(
                "o/r", token="t", model_key="model_2", model_url="https://m2.test"
            )
        self.assertEqual(result, {"model_2": "https://m2.test"})
        register.assert_called_once()

    def test_fetch_release_models_handles_missing_release(self) -> None:
        with patch.object(github_release, "get_release_by_tag", return_value=None):
            self.assertEqual(fetch_release_models("o/r"), {})
        with patch.object(
            github_release, "get_release_by_tag", return_value={"body": '{"model_1": "https://m1.test"}'}
        ):
            self.assertEqual(fetch_release_models("o/r"), {"model_1": "https://m1.test"})


class TestGitHubReleaseCLI(unittest.TestCase):
    def _run_main(self, action: str, extra_env=None):
        env = {
            "GITHUB_REPOSITORY": "owner/repo",
            "PAT_TOKEN": "tok",
            "RELEASE_TAG": "models-list",
            "RELEASE_TITLE": "models list",
        }
        if extra_env:
            env.update(extra_env)
        output = io.StringIO()
        with patch.dict(os.environ, env, clear=True), patch.object(sys, "argv", ["prog", action]), redirect_stdout(output):
            main()
        return output.getvalue()

    def test_init_register_heartbeat_reset_commands(self) -> None:
        with patch.object(github_release, "recreate_empty_release", return_value={"id": 1}) as recreate:
            out = self._run_main("init", {"GITHUB_SHA": "abc"})
        self.assertIn("Created/recreated release", out)
        self.assertEqual(recreate.call_args.kwargs["target_commitish"], "abc")

        with patch.object(
            github_release, "register_model_url", return_value={"model_1": "https://m1.test"}
        ) as register:
            out = self._run_main(
                "register", {"MODEL_KEY": "model_1", "TUNNEL_URL": "https://m1.test"}
            )
        self.assertIn("1/6", out)
        self.assertEqual(register.call_args.kwargs["model_key"], "model_1")

        with patch.object(github_release, "ensure_model_registered", return_value={}) as ensure:
            self._run_main("heartbeat", {"MODEL_KEY": "model_1", "TUNNEL_URL": "https://m1.test"})
        ensure.assert_called_once()

        with patch.object(github_release, "reset_release_body", return_value={}) as reset:
            out = self._run_main("reset")
        self.assertIn("Reset release", out)
        reset.assert_called_once()

    def test_main_handles_usage_and_unknown_action(self) -> None:
        with patch.object(sys, "argv", ["prog"]), self.assertRaises(SystemExit):
            main()
        with patch.dict(os.environ, {"GITHUB_REPOSITORY": "owner/repo", "PAT_TOKEN": ""}, clear=True), patch.object(
            sys, "argv", ["prog", "init"]
        ), self.assertRaises(SystemExit):
            main()
        with patch.dict(
            os.environ, {"GITHUB_REPOSITORY": "owner/repo", "PAT_TOKEN": "tok"}, clear=True
        ), patch.object(sys, "argv", ["prog", "bogus"]), self.assertRaises(SystemExit):
            main()


class TestReleaseDiscoveryExtra(unittest.TestCase):
    def _result(self, ready=True):
        models = {slot: f"https://{slot}.trycloudflare.com" for slot in EXPECTED_SLOTS}
        if not ready:
            models.pop("model_6")
        return ReleaseDiscoveryResult(
            repo="owner/repo",
            tag=DEFAULT_RELEASE_TAG,
            models=models,
            ready_count=len(models),
            total_expected=len(EXPECTED_SLOTS),
            all_ready=ready,
            missing_slots=[] if ready else ["model_6"],
        )

    def test_worker_url_map_maps_all_six_slots_in_order(self) -> None:
        mapping = self._result().worker_url_map()
        self.assertEqual(list(mapping), list(SLOT_TO_WORKER.values()))
        self.assertEqual(mapping["architect"], "https://model_1.trycloudflare.com")
        self.assertEqual(mapping["tester"], "https://model_6.trycloudflare.com")

    def test_scan_filters_invalid_and_unknown_slots(self) -> None:
        urls = {slot: f"https://{slot}.trycloudflare.com" for slot in EXPECTED_SLOTS}
        urls["model_1"] = "ftp://invalid"
        urls["model_2"] = "https://"
        urls["extra"] = "https://extra.trycloudflare.com"
        with patch("client.release_discovery.fetch_release_models", return_value=urls):
            result = scan_release_models("owner/repo")
        self.assertEqual(result.ready_count, 4)
        self.assertEqual(result.missing_slots, ["model_1", "model_2"])
        self.assertNotIn("extra", result.models)

    def test_wait_timeout_records_last_error(self) -> None:
        with patch(
            "client.release_discovery.scan_release_models", side_effect=GitHubReleaseError("502 Bad Gateway")
        ) as scan:
            result = wait_for_all_models("owner/repo", timeout_seconds=0)
        self.assertFalse(result.all_ready)
        self.assertIn("502", result.last_error)
        self.assertEqual(scan.call_count, 1)

    def test_wait_returns_incomplete_result_at_deadline(self) -> None:
        with patch("client.release_discovery.scan_release_models", return_value=self._result(ready=False)) as scan, patch(
            "client.release_discovery.time.monotonic", side_effect=[0.0, 5.0]
        ), patch("client.release_discovery.time.sleep", return_value=None):
            result = wait_for_all_models("owner/repo", timeout_seconds=5, poll_interval=1)
        self.assertFalse(result.all_ready)
        self.assertEqual(result.missing_slots, ["model_6"])
        self.assertEqual(scan.call_count, 1)

    def test_wait_returns_immediately_when_ready(self) -> None:
        with patch("client.release_discovery.scan_release_models", return_value=self._result(ready=True)), patch(
            "client.release_discovery.time.sleep"
        ) as sleep:
            result = wait_for_all_models("owner/repo", timeout_seconds=5)
        self.assertTrue(result.all_ready)
        self.assertEqual(result.ready_count, 6)
        sleep.assert_not_called()


if __name__ == "__main__":
    unittest.main()
