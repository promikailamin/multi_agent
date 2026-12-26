"""Multi-model management: health, tiers, routing, leasing, failover and discovery."""

from __future__ import annotations

import re
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from typing import Any, Callable, Dict, Iterable, List, Optional, Set, Tuple

import httpx

from client.config import DEFAULT_WORKERS, AgentConfig
from client.engine.llm import (
    Cancelled,
    Generation,
    LLMError,
    LLMStalled,
    Message,
    OllamaBackend,
    ProgressFn,
    WorkerBackend,
    check_cancel,
)
from client.engine.settings import EngineSettings

_SIZE_RE = re.compile(r"(?<![A-Za-z0-9.])(\d+(?:\.\d+)?)b(?![A-Za-z0-9])", re.IGNORECASE)
LEADS = ("architect", "developer")
LEGACY_CONTEXT_LENGTH = 4096


def model_size(name: str) -> float:
    """Parameter count in billions parsed from an Ollama tag, or 0 when unknown."""
    match = _SIZE_RE.search(name or "")
    return float(match.group(1)) if match else 0.0


@dataclass
class Model:
    id: str
    url: str = ""
    model: str = ""
    kind: str = "auto"  # auto | worker | ollama
    tier: str = ""  # optional explicit override: large | small
    status: str = "unknown"
    detail: str = ""
    context_length: int = 8192
    legacy: bool = False
    calls: int = 0
    failures: int = 0
    consecutive_failures: int = 0
    chars_in: int = 0
    chars_out: int = 0
    seconds: float = 0.0
    lock: threading.Lock = field(default_factory=threading.Lock, repr=False)
    backend: Any = field(default=None, repr=False)

    @property
    def ready(self) -> bool:
        return self.status == "ready"


def probe(model: Model, default_context: int, client_factory: Callable[..., httpx.Client] = httpx.Client) -> None:
    """Update a model's status from its worker ``/health`` or Ollama ``/api/tags``."""
    if not model.url:
        model.status, model.detail = "unconfigured", "no URL"
        return
    base = model.url.rstrip("/")
    try:
        with client_factory(timeout=10.0) as client:
            if model.kind != "ollama":
                resp = client.get(f"{base}/health")
                if resp.status_code in {200, 503}:
                    data = resp.json()
                    if isinstance(data, dict) and "ollama" in data:
                        _apply_worker_health(model, data, default_context)
                        return
                if model.kind == "worker":
                    model.status, model.detail = "offline", f"HTTP {resp.status_code}"
                    return
            resp = client.get(f"{base}/api/tags")
            resp.raise_for_status()
            names = [str(m.get("name", "")) for m in resp.json().get("models", [])]
    except (httpx.HTTPError, ValueError, AttributeError) as exc:
        model.status, model.detail = "offline", str(exc)[:120] or type(exc).__name__
        return
    if not names:
        model.status, model.detail = "degraded", "Ollama has no models pulled"
        return
    model.kind = "ollama"
    if model.model not in names:
        model.model = names[0]
    model.context_length = default_context
    model.status, model.detail = "ready", "ollama"


def _apply_worker_health(model: Model, data: Dict[str, Any], default_context: int) -> None:
    model.kind = "worker"
    model.model = str(data.get("model") or model.model)
    features = data.get("features") or []
    model.legacy = "generate" not in features
    reported = data.get("context_length")
    if isinstance(reported, int) and reported > 0:
        model.context_length = reported
    else:
        model.context_length = LEGACY_CONTEXT_LENGTH if model.legacy else default_context
    ollama = data.get("ollama") or {}
    if data.get("status") == "ok" and ollama.get("model_loaded"):
        model.status, model.detail = "ready", "legacy API" if model.legacy else "ok"
    else:
        model.status, model.detail = "degraded", "Ollama not ready or model not loaded"


class ModelPool:
    """Owns every model endpoint and serialises requests per model.

    One in-flight request per model keeps CPU inference predictable and lets
    Ollama reuse its prompt cache between an agent's consecutive turns.
    """

    def __init__(
        self,
        models: Iterable[Model],
        settings: Optional[EngineSettings] = None,
        probe_fn: Optional[Callable[[Model, int], None]] = None,
        discover_fn: Optional[Callable[[], Dict[str, str]]] = None,
    ) -> None:
        self.settings = settings or EngineSettings()
        self.models: Dict[str, Model] = {m.id: m for m in models}
        self._probe = probe_fn or probe
        self._discover = discover_fn
        # Told (model id, seconds, characters so far) while a model is slow.
        self.on_slow: Optional[Callable[[str, float, int], None]] = None

    @classmethod
    def from_config(cls, cfg: AgentConfig, settings: EngineSettings, **kwargs: Any) -> "ModelPool":
        models = [Model(id=wid, url=w.url, model=w.model) for wid, w in cfg.workers.items()]
        known = {m.id for m in models}
        for extra in settings.models:
            if not isinstance(extra, dict) or not extra.get("id") or str(extra["id"]) in known:
                continue
            known.add(str(extra["id"]))
            models.append(
                Model(
                    id=str(extra["id"]),
                    url=str(extra.get("url") or "").rstrip("/"),
                    model=str(extra.get("model") or ""),
                    kind=str(extra.get("kind") or "auto"),
                    tier=str(extra.get("tier") or ""),
                )
            )
        return cls(models, settings, **kwargs)

    # -- health and discovery -------------------------------------------------

    def refresh(self, ids: Optional[Iterable[str]] = None) -> List[Model]:
        targets = [self.models[i] for i in ids] if ids is not None else list(self.models.values())
        if targets:
            with ThreadPoolExecutor(max_workers=len(targets)) as pool:
                list(pool.map(lambda m: self._probe(m, self.settings.context_length), targets))
        for model in targets:
            if model.ready:
                model.consecutive_failures = 0
        return targets

    def discover(self) -> int:
        """Pull fresh tunnel URLs from the release registry. Returns how many changed."""
        if self._discover is None:
            return 0
        changed = 0
        for worker_id, url in self._discover().items():
            model = self.models.get(worker_id)
            if model is None:
                model = self.models[worker_id] = Model(
                    id=worker_id, model=DEFAULT_WORKERS.get(worker_id, {}).get("model", "")
                )
            url = url.rstrip("/")
            if model.url != url:
                model.url, model.backend, model.status = url, None, "unknown"
                changed += 1
        return changed

    def set_url(self, model_id: str, url: str, model_name: str = "", kind: str = "auto") -> Model:
        model = self.models.get(model_id)
        if model is None:
            model = self.models[model_id] = Model(id=model_id)
        model.url, model.backend, model.status = url.rstrip("/"), None, "unknown"
        model.kind = kind
        if model_name:
            model.model = model_name
        return model

    # -- routing ----------------------------------------------------------------

    def ready(self) -> List[Model]:
        return [m for m in self.models.values() if m.ready]

    def large_ids(self) -> Set[str]:
        """The strongest ready models. Size decides; lead roles break an all-equal fleet."""
        ready = self.ready()
        explicit = {m.id for m in ready if m.tier == "large"}
        if explicit:
            return explicit
        candidates = [m for m in ready if m.tier != "small"]
        if not candidates:
            return {m.id for m in ready}
        sizes = {m.id: model_size(m.model) for m in candidates}
        best, worst = max(sizes.values()), min(model_size(m.model) for m in ready)
        if best > worst:
            return {i for i, size in sizes.items() if size == best}
        leads = {m.id for m in candidates if m.id in LEADS}
        return leads or {m.id for m in candidates}

    def is_large(self, model_id: str) -> bool:
        return model_id in self.large_ids()

    def weight(self, model_id: str) -> int:
        return 2 if self.is_large(model_id) else 1

    def pick(
        self,
        role: str = "",
        *,
        hard: bool = False,
        busy: Optional[Set[str]] = None,
        exclude: Optional[Set[str]] = None,
    ) -> Optional[Model]:
        """Choose an idle ready model: hard work needs a large one if any exists."""
        busy = busy or set()
        exclude = exclude or set()
        usable = [m for m in self.ready() if m.id not in exclude]
        large = self.large_ids()
        if hard and any(m.id in large for m in usable):
            usable = [m for m in usable if m.id in large]
        idle = [m for m in usable if m.id not in busy]
        if not idle:
            return None
        for model in idle:
            if model.id == role:
                return model
        prefer_large = hard or role in LEADS
        return min(idle, key=lambda m: ((m.id in large) != prefer_large, m.consecutive_failures, m.calls))

    def lead(self) -> Optional[Model]:
        """The model that plans and breaks ties."""
        return self.pick("architect", hard=True) or self.pick()

    # -- generation -------------------------------------------------------------

    def _backend_for(self, model: Model) -> Any:
        if model.backend is None:
            if model.kind == "ollama":
                model.backend = OllamaBackend(
                    model.url, model.model, model.context_length, self.settings.stall_timeout
                )
            else:
                model.backend = WorkerBackend(
                    model.url,
                    stall_timeout=self.settings.stall_timeout,
                    lost_contact_timeout=self.settings.lost_contact_timeout,
                    poll_interval=self.settings.poll_interval,
                    legacy=model.legacy,
                )
        return model.backend

    def generate(
        self,
        model_id: str,
        messages: List[Message],
        *,
        json_mode: bool = False,
        max_tokens: Optional[int] = None,
        temperature: Optional[float] = None,
        cancel: Optional[threading.Event] = None,
        on_progress: Optional[ProgressFn] = None,
    ) -> Generation:
        model = self.models.get(model_id)
        if model is None or not model.url:
            raise LLMError(f"Model '{model_id}' is not configured.")
        while not model.lock.acquire(timeout=0.2):
            check_cancel(cancel)
        started = time.monotonic()
        done = threading.Event()
        received = [0]

        def _progress(chars: int) -> None:
            received[0] = chars
            if on_progress is not None:
                on_progress(chars)

        if self.on_slow is not None and self.settings.slow_notice > 0:
            watcher = threading.Thread(target=self._watch, args=(model_id, started, received, done), daemon=True)
            watcher.start()
        try:
            result = self._backend_for(model).generate(
                messages,
                json_mode=json_mode,
                max_tokens=max_tokens or self.settings.max_output,
                temperature=self.settings.temperature if temperature is None else temperature,
                cancel=cancel,
                on_progress=_progress,
            )
        except Cancelled:
            raise
        except Exception as exc:
            model.failures += 1
            model.consecutive_failures += 1
            raise exc if isinstance(exc, LLMError) else LLMError(f"{model_id}: {exc}") from exc
        finally:
            done.set()
            model.seconds += time.monotonic() - started
            model.lock.release()
        model.calls += 1
        model.consecutive_failures = 0
        model.chars_in += sum(len(m["content"]) for m in messages)
        model.chars_out += len(result.text)
        result.seconds = time.monotonic() - started
        return result

    def _watch(self, model_id: str, started: float, received: List[int], done: threading.Event) -> None:
        while not done.wait(self.settings.slow_notice):
            if self.on_slow is not None:
                self.on_slow(model_id, time.monotonic() - started, received[0])

    def generate_failover(
        self, preferred: str, messages: List[Message], **kwargs: Any
    ) -> Tuple[str, Generation]:
        """Try the preferred model, then any other ready one (large first if it was large)."""
        large = self.large_ids()
        others = [m.id for m in self.ready() if m.id != preferred]
        others.sort(key=lambda i: (i in large) != (preferred in large))
        errors: List[str] = []
        stalls = 0
        for model_id in [preferred, *others]:
            try:
                return model_id, self.generate(model_id, messages, **kwargs)
            except LLMError as exc:
                errors.append(f"{model_id}: {exc}")
                self._note_failure(model_id)
                stalls += isinstance(exc, LLMStalled)
                # A request two models cannot answer in time is not worth a third long wait.
                if stalls >= 2:
                    break
        raise LLMError("No model could answer. " + " | ".join(errors))

    def _note_failure(self, model_id: str) -> None:
        model = self.models.get(model_id)
        if model is None:
            return
        self._probe(model, self.settings.context_length)
        if model.consecutive_failures >= 2 and model.ready:
            model.status, model.detail = "offline", "repeated request failures"
