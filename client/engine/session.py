"""Persistent chat sessions under ``.agent/chats/<id>/``."""

from __future__ import annotations

import datetime as dt
import json
import shutil
import time
import uuid
from pathlib import Path
from typing import Any, Dict, List, Optional

from client.engine.journal import write_atomic


def _load_json(path: Path, default: Any) -> Any:
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return default


class Session:
    def __init__(self, directory: Path, meta: Dict[str, Any], messages: List[Dict[str, Any]]) -> None:
        self.directory = directory
        self.meta = meta
        self.messages = messages

    @property
    def id(self) -> str:
        return str(self.meta["id"])

    @property
    def title(self) -> str:
        return str(self.meta.get("title") or "(empty)")

    @property
    def changes_path(self) -> Path:
        return self.directory / "changes.json"

    @property
    def bus_path(self) -> Path:
        return self.directory / "bus.jsonl"

    def transcript_path(self, task_id: str) -> Path:
        return self.directory / "transcripts" / f"{task_id}.jsonl"

    def save(self) -> None:
        agent_dir = self.directory.parent.parent
        agent_dir.mkdir(parents=True, exist_ok=True)
        ignore = agent_dir / ".gitignore"
        if not ignore.exists():
            ignore.write_text("*\n", encoding="utf-8")  # never commit session data
        self.meta["updated"] = time.time()
        write_atomic(self.directory / "meta.json", json.dumps(self.meta, indent=2))
        write_atomic(self.directory / "messages.json", json.dumps(self.messages, indent=2))

    def add(self, role: str, content: str, **extra: Any) -> None:
        if role == "user" and not self.meta.get("title"):
            self.meta["title"] = " ".join(content.split())[:60]
        self.messages.append({"role": role, "content": content, "ts": time.time(), **extra})
        self.save()

    def history_text(self, max_chars: int = 3000) -> str:
        """Most recent turns that fit, oldest first."""
        chosen: List[str] = []
        used = 0
        for message in reversed(self.messages):
            label = {"user": "User", "assistant": "Team", "summary": "Earlier summary"}.get(message["role"], "Note")
            text = f"{label}: {message['content']}"
            if len(text) > max_chars // 2:
                text = text[: max_chars // 2] + " ..."
            if used + len(text) > max_chars and chosen:
                break
            chosen.append(text)
            used += len(text)
        return "\n".join(reversed(chosen))

    def replace_with_summary(self, summary: str) -> None:
        self.messages = [{"role": "summary", "content": summary, "ts": time.time()}]
        self.save()

    def export_markdown(self) -> str:
        parts = [f"# {self.title}", "", f"Session `{self.id}`", ""]
        for message in self.messages:
            heading = {"user": "You", "assistant": "Team", "summary": "Summary"}.get(message["role"], message["role"])
            parts += [f"## {heading}", "", message["content"], ""]
        return "\n".join(parts)


class SessionStore:
    def __init__(self, agent_dir: Path) -> None:
        self.root = agent_dir / "chats"

    def create(self, title: str = "") -> Session:
        """A new session is only written to disk once something happens in it."""
        stamp = dt.datetime.now(dt.timezone.utc).strftime("%Y%m%d-%H%M%S")
        sid = f"{stamp}-{uuid.uuid4().hex[:4]}"
        meta = {"id": sid, "title": title, "created": time.time(), "updated": time.time()}
        return Session(self.root / sid, meta, [])

    def list(self) -> List[Dict[str, Any]]:
        if not self.root.is_dir():
            return []
        found = []
        for directory in self.root.iterdir():
            meta = _load_json(directory / "meta.json", None)
            if isinstance(meta, dict) and meta.get("id") == directory.name:
                found.append(meta)
        return sorted(found, key=lambda m: m.get("updated", 0), reverse=True)

    def resolve(self, ref: str) -> Optional[str]:
        """Match a full id, a unique prefix, or a 1-based position in ``list()``."""
        metas = self.list()
        if ref.isdigit() and 1 <= int(ref) <= len(metas):
            return str(metas[int(ref) - 1]["id"])
        matches = [str(m["id"]) for m in metas if str(m["id"]).startswith(ref) or str(m["id"]).endswith(ref)]
        return matches[0] if len(matches) == 1 else None

    def load(self, ref: str) -> Optional[Session]:
        sid = self.resolve(ref)
        if sid is None:
            return None
        directory = self.root / sid
        return Session(directory, _load_json(directory / "meta.json", {}), _load_json(directory / "messages.json", []))

    def latest(self) -> Optional[Session]:
        metas = self.list()
        return self.load(str(metas[0]["id"])) if metas else None

    def delete(self, ref: str) -> Optional[str]:
        sid = self.resolve(ref)
        if sid is not None:
            shutil.rmtree(self.root / sid)
        return sid
