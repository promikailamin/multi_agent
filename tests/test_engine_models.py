"""Model backends and the pool that manages them, over a mocked transport."""

from __future__ import annotations

import json
import threading
import time

import httpx
import pytest
from engine_support import ProjectCase, make_pool

from client.engine import pool as pool_module
from client.engine.llm import Cancelled, LLMError, LLMStalled, OllamaBackend, WorkerBackend
from client.engine.pool import Model, ModelPool, model_size, probe
from client.engine.settings import EngineSettings

MESSAGES = [{"role": "system", "content": "s"}, {"role": "user", "content": "u"}]


def factory(handler):
    def _make(**kwargs):
        return httpx.Client(transport=httpx.MockTransport(handler), **kwargs)

    return _make


def worker(handler, **kwargs):
    return WorkerBackend("http://w/", poll_interval=0.001, client_factory=factory(handler), **kwargs)


def jobs(*states, submit=202, seen=None):
    """A worker that accepts a job and then reports ``states`` in turn."""
    remaining = list(states)

    def handler(request):
        if seen is not None:
            seen.append((request.method, request.url.path, request.content))
        if request.method == "POST":
            return httpx.Response(submit, json={"job_id": "j1"})
        state = remaining.pop(0) if len(remaining) > 1 else remaining[0]
        if isinstance(state, int):
            return httpx.Response(state)
        return httpx.Response(200, json=state)

    return handler


def test_generate_job_is_polled_to_completion():
    progress = []
    done = {"status": "completed", "content": "hi", "done_reason": "length", "prompt_tokens": 3, "output_tokens": 4}
    backend = worker(jobs({"status": "running", "chars": 1}, 502, done))
    result = backend.generate(MESSAGES, json_mode=True, on_progress=progress.append)
    assert (result.text, result.truncated, result.prompt_tokens, result.output_tokens) == ("hi", True, 3, 4)
    assert progress[0] == 1


def test_old_workers_are_used_through_the_jobs_api():
    seen = []

    def handler(request):
        seen.append(request.url.path)
        if request.url.path == "/v1/generate":
            return httpx.Response(404)
        if request.method == "POST":
            assert "### USER" in json.loads(request.content)["task"]["description"]
            return httpx.Response(202, json={"job_id": "j"})
        return httpx.Response(200, json={"status": "completed", "response": {"raw_output": "old"}})

    backend = worker(handler)
    assert backend.generate(MESSAGES).text == "old"
    assert backend.legacy and backend.generate(MESSAGES).text == "old"
    assert seen.count("/v1/generate") == 1


@pytest.mark.parametrize(
    "state, match",
    [
        ({"status": "failed", "error": "boom"}, "boom"),
        ({"status": "weird"}, "unexpected"),
        (404, "no longer has"),
        (500, "Lost contact"),
    ],
)
def test_job_failures(state, match):
    with pytest.raises(LLMError, match=match):
        worker(jobs(state), lost_contact_timeout=0.01).generate(MESSAGES)


def test_a_model_that_keeps_writing_is_never_cut_off():
    """Total time is far beyond the limit, but no single silence is."""
    count = iter(range(1, 1000))
    started = time.monotonic()

    def handler(request):
        if request.method == "POST":
            return httpx.Response(202, json={"job_id": "j"})
        chars = next(count)
        if time.monotonic() - started < 0.4:
            return httpx.Response(200, json={"status": "running", "chars": chars})
        return httpx.Response(200, json={"status": "completed", "content": "slow but done"})

    assert worker(handler, stall_timeout=0.1).generate(MESSAGES).text == "slow but done"
    assert time.monotonic() - started >= 0.4


def test_silent_model_is_given_up_on_only_after_the_limit():
    seen = []
    started = time.monotonic()
    with pytest.raises(LLMError, match="No new output"):
        worker(jobs({"status": "running"}, seen=seen), stall_timeout=0.2).generate(MESSAGES)
    assert time.monotonic() - started >= 0.2
    assert seen[-1][1] == "/v1/cancel"


def test_zero_means_wait_forever():
    running = [{"status": "running"}] * 50
    done = {"status": "completed", "content": "at last"}
    assert worker(jobs(*running, done), stall_timeout=0).generate(MESSAGES).text == "at last"


def test_short_outage_is_waited_out():
    done = {"status": "completed", "content": "still here"}
    assert worker(jobs(*([502] * 20), done)).generate(MESSAGES).text == "still here"


def test_rejected_invalid_and_unreachable_submissions():
    with pytest.raises(LLMError, match="rejected"):
        worker(lambda r: httpx.Response(422, text="no")).generate(MESSAGES)
    with pytest.raises(LLMError, match="invalid job"):
        worker(lambda r: httpx.Response(202, json={})).generate(MESSAGES)
    with pytest.raises(LLMError, match="HTTP 530"):
        worker(lambda r: httpx.Response(530)).generate(MESSAGES)

    def refuse(request):
        raise httpx.ConnectError("refused")

    with pytest.raises(LLMError, match="refused"):
        worker(refuse).generate(MESSAGES)


def test_cancel_tells_the_worker():
    seen = []
    cancel = threading.Event()

    def progress(_):
        cancel.set()

    with pytest.raises(Cancelled):
        worker(jobs({"status": "running"}, seen=seen)).generate(MESSAGES, cancel=cancel, on_progress=progress)
    assert seen[-1][1] == "/v1/cancel"
    with pytest.raises(Cancelled):
        worker(jobs({})).generate(MESSAGES, cancel=cancel)


def ollama(lines, status=200):
    body = "\n".join(json.dumps(line) for line in lines)
    seen = []

    def handler(request):
        seen.append(json.loads(request.content))
        return httpx.Response(status, text=body)

    return OllamaBackend("http://o", "m:7b", 4000, client_factory=factory(handler)), seen


def test_ollama_streams_and_sets_context():
    backend, seen = ollama(
        [{"message": {"content": "he"}}, {"message": {"content": "y"}}, {"done": True, "done_reason": "stop"}]
    )
    sizes = []
    result = backend.generate(MESSAGES, json_mode=True, on_progress=sizes.append)
    assert result.text == "hey" and not result.truncated and sizes == [2, 3]
    assert seen[0]["options"]["num_ctx"] == 4000 and seen[0]["format"] == "json"


@pytest.mark.parametrize(
    "lines, status, match",
    [([{"error": "bad"}], 200, "bad"), ([{"message": {"content": "x"}}], 200, "ended before"), ([], 500, "failed")],
)
def test_ollama_failures(lines, status, match):
    backend, _ = ollama(lines, status)
    with pytest.raises(LLMError, match=match):
        backend.generate(MESSAGES)


def test_ollama_cancel():
    cancel = threading.Event()
    release = threading.Event()

    def handler(request):
        release.wait(2)
        return httpx.Response(200, text="")

    backend = OllamaBackend("http://o", "m", client_factory=factory(handler))
    threading.Timer(0.1, cancel.set).start()
    with pytest.raises(Cancelled):
        backend.generate(MESSAGES, cancel=cancel)
    release.set()


def probed(handler, **kwargs):
    model = Model("m", url="http://m", **kwargs)
    probe(model, 8192, factory(handler))
    return model


def test_probe_worker_and_ollama():
    health = {"status": "ok", "model": "q:3b", "ollama": {"model_loaded": True}}
    old = probed(lambda r: httpx.Response(200, json=health))
    assert (old.kind, old.ready, old.legacy, old.context_length) == ("worker", True, True, 4096)
    new = probed(lambda r: httpx.Response(200, json={**health, "features": ["generate"], "context_length": 6000}))
    assert (new.legacy, new.context_length) == (False, 6000)
    loading = probed(lambda r: httpx.Response(503, json={**health, "status": "degraded"}))
    assert loading.status == "degraded"

    def tags(names):
        return lambda r: (
            httpx.Response(200, json={"models": [{"name": n} for n in names]})
            if r.url.path == "/api/tags"
            else httpx.Response(404)
        )

    plain = probed(tags(["a:1b", "b:2b"]), model="b:2b")
    assert (plain.kind, plain.model, plain.ready) == ("ollama", "b:2b", True)
    assert probed(tags([])).status == "degraded"
    assert probed(tags(["a"]), kind="worker").status == "offline"
    assert probed(lambda r: httpx.Response(500)).status == "offline"
    empty = Model("m")
    probe(empty, 8192)
    assert empty.status == "unconfigured"


def test_sizes_and_tiers():
    assert model_size("qwen2.5-coder:7b-instruct-q4_K_M") == 7
    assert model_size("llama") == 0
    pool = make_pool(lambda *a: "x")
    assert pool.large_ids() == {"architect", "developer"}
    for model in pool.models.values():
        model.model = "same:3b"
    assert pool.large_ids() == {"architect", "developer"}
    pool.models["tester"].tier = "large"
    assert pool.large_ids() == {"tester"}
    pool.models["tester"].tier = ""
    for model in pool.models.values():
        model.tier = "small"
    assert len(pool.large_ids()) == 6


def test_picking_models():
    pool = make_pool(lambda *a: "x")
    assert pool.pick("tester").id == "tester"
    assert pool.pick("tester", hard=True).id in {"architect", "developer"}
    assert pool.pick("tester", busy={"tester"}).id != "tester"
    assert pool.pick(busy=set(pool.models)) is None
    assert pool.pick("worker", exclude={"worker"}).id != "worker"
    assert pool.lead().id == "architect"
    assert pool.weight("architect") == 2 and pool.weight("tester") == 1


def test_failover_takes_a_dead_model_out():
    def brain(model_id, messages, json_mode):
        if model_id == "architect":
            return LLMError("down")
        if model_id == "developer":
            return RuntimeError("crashed")
        return "ok"

    pool = make_pool(brain)
    for _ in range(2):
        used, result = pool.generate_failover("architect", MESSAGES)
        assert used not in {"architect", "developer"} and result.text == "ok"
    assert pool.models["architect"].status == "offline"
    assert pool.models[used].calls >= 1 and pool.models[used].chars_in > 0
    with pytest.raises(LLMError, match="not configured"):
        pool.generate("ghost", MESSAGES)
    everything_down = make_pool(lambda *a: LLMError("x"), ids=("architect",))
    with pytest.raises(LLMError, match="No model could answer"):
        everything_down.generate_failover("architect", MESSAGES)


def test_slow_models_are_reported_while_waiting():
    def brain(*args):
        time.sleep(0.2)
        return "late reply"

    pool = make_pool(brain, ids=("worker",), settings=EngineSettings(slow_notice=0.03))
    notices = []
    pool.on_slow = lambda model_id, seconds, chars: notices.append((model_id, seconds))
    assert pool.generate("worker", MESSAGES).text == "late reply"
    assert notices and notices[0][0] == "worker"
    count = len(notices)
    time.sleep(0.1)
    assert len(notices) == count  # silent once the reply has arrived


def test_silent_ollama_is_reported_clearly():
    def handler(request):
        raise httpx.ReadTimeout("")

    backend = OllamaBackend("http://o", "m", stall_timeout=5, client_factory=factory(handler))
    with pytest.raises(LLMError, match="no new output for 5s"):
        backend.generate(MESSAGES)


def test_stalled_request_is_tried_on_one_other_model_only():
    tried = []

    def brain(model_id, *args):
        tried.append(model_id)
        return LLMStalled("silent")

    with pytest.raises(LLMError, match="No model could answer"):
        make_pool(brain).generate_failover("developer", MESSAGES)
    assert tried == ["developer", "architect"]


def test_cancelled_generation_is_not_a_failure():
    pool = make_pool(lambda *a: Cancelled(), ids=("worker",))
    with pytest.raises(Cancelled):
        pool.generate("worker", MESSAGES)
    assert pool.models["worker"].failures == 0


def test_backends_are_built_from_the_model_kind():
    pool = ModelPool(
        [Model("a", url="http://a", kind="ollama"), Model("b", url="http://b", legacy=True)], EngineSettings()
    )
    assert isinstance(pool._backend_for(pool.models["a"]), OllamaBackend)
    built = pool._backend_for(pool.models["b"])
    assert isinstance(built, WorkerBackend) and built.legacy


class PoolConfigTests(ProjectCase):
    def test_config_models_discovery_and_refresh(self):
        settings = EngineSettings(
            models=[{"id": "local", "url": "http://l/"}, {"id": "architect"}, "junk", {"url": "x"}]
        )
        pool = ModelPool.from_config(
            self.config(),
            settings,
            probe_fn=lambda m, c: setattr(m, "status", "ready" if m.url else "unconfigured"),
            discover_fn=lambda: {"architect": "https://new/", "extra": "https://extra"},
        )
        self.assertEqual("http://l", pool.models["local"].url)
        self.assertEqual(7, len(pool.models))
        pool.refresh()
        self.assertEqual(["local"], [m.id for m in pool.ready()])
        self.assertEqual(2, pool.discover())
        self.assertEqual(0, pool.discover())
        pool.refresh(["architect"])
        self.assertTrue(pool.models["architect"].ready)
        pool.set_url("another", "http://z/", "m:1b")
        self.assertEqual(("http://z", "m:1b"), (pool.models["another"].url, pool.models["another"].model))
        self.assertEqual(0, ModelPool([], settings).discover())
        self.assertEqual([], ModelPool([], settings).refresh())


def test_default_probe_is_used(monkeypatch):
    calls = []
    monkeypatch.setattr(pool_module, "probe", lambda m, c: calls.append(m.id))
    ModelPool([Model("a")]).refresh()
    assert calls == ["a"]
