"""Shared helpers for the interactive engine tests: isolated projects and scripted models."""

from __future__ import annotations

import json
import os
import re
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from client.config import load_config
from client.engine.events import UI
from client.engine.llm import Generation
from client.engine.pool import Model, ModelPool
from client.engine.settings import EngineSettings

IDS = ("architect", "developer", "debugger", "worker", "reviewer", "tester")


class Scripted:
    """A model backend whose replies come from a Python function."""

    def __init__(self, model_id, brain):
        self.model_id = model_id
        self.brain = brain
        self.requests = []

    def generate(self, messages, json_mode=False, max_tokens=0, temperature=0.0, cancel=None, on_progress=None):
        self.requests.append([dict(m) for m in messages])
        reply = self.brain(self.model_id, messages, json_mode)
        if isinstance(reply, BaseException):
            raise reply
        if on_progress is not None:
            on_progress(len(reply))
        return Generation(text=reply)


def make_pool(brain, ids=IDS, settings=None, **pool_kwargs):
    models = []
    for model_id in ids:
        size = "7b" if model_id in {"architect", "developer"} else "3b"
        models.append(
            Model(
                id=model_id,
                url=f"http://{model_id}.test",
                model=f"qwen2.5-coder:{size}",
                status="ready",
                backend=Scripted(model_id, brain),
            )
        )
    pool_kwargs.setdefault("probe_fn", lambda model, context: None)
    return ModelPool(models, settings or EngineSettings(), **pool_kwargs)


class Recorder(UI):
    def __init__(self):
        self.lines = []

    def info(self, text):
        self.lines.append(text)

    def warn(self, text):
        self.lines.append(f"warn: {text}")

    def tool(self, agent, brief, ok):
        self.lines.append(f"{agent} {brief} {ok}")

    def text(self):
        return "\n".join(self.lines)


def scripted_team(plan=None, scripts=None, verdict=None, extra=None):
    """A whole-team brain.

    ``scripts`` maps a marker found in the first user message to the replies an
    agent gives on its successive turns.
    """
    scripts = scripts or {}

    def brain(model_id, messages, json_mode):
        system = messages[0]["content"]
        first = messages[1]["content"]
        if extra is not None:
            reply = extra(model_id, messages, json_mode)
            if reply is not None:
                return reply
        if system.startswith("You lead a team"):
            return json.dumps(plan or {"mode": "solo", "tasks": []})
        if system.startswith("You review work"):
            return json.dumps(verdict or {"verdict": "approve", "issues": []})
        if system.startswith("You are a senior"):
            return "Read the file first."
        if system.startswith("You are voting"):
            letters = re.findall(r"^\[([A-Z])\](?! \()", messages[-1]["content"], re.M)
            return json.dumps({"best": letters[0]})
        if system.startswith("You are one member"):
            return f"{model_id} recommends SQLite."
        if system.startswith("Summarise"):
            return "Summary: built the thing."
        turns = sum(1 for m in messages if m["role"] == "assistant")
        for marker, replies in scripts.items():
            if marker in first:
                return replies[min(turns, len(replies) - 1)]
        return "<done>Nothing to do.</done>"

    return brain


class ProjectCase(unittest.TestCase):
    """A throwaway project with user config and environment isolated from the host."""

    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self._tmp.cleanup)
        base = Path(self._tmp.name).resolve()
        self.root = base / "project"
        self.root.mkdir()
        self.config_path = base / "home" / "config.yml"
        keep = {k: os.environ[k] for k in ("PATH", "HOME", "SYSTEMROOT") if k in os.environ}
        for patcher in (
            patch.dict(os.environ, keep, clear=True),
            patch("client.config.DEFAULT_CONFIG_PATH", self.config_path),
        ):
            patcher.start()
            self.addCleanup(patcher.stop)

    def config(self, **overrides):
        cfg = load_config(project_root=self.root)
        for key, value in overrides.items():
            setattr(cfg, key, value)
        return cfg

    def write(self, rel, content):
        path = self.root / rel
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(content, encoding="utf-8")
        return path

    def read(self, rel):
        return (self.root / rel).read_text(encoding="utf-8")
