"""Shared blackboard through which agents tell each other what they know."""

from __future__ import annotations

import json
import threading
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Callable, Dict, List, Optional

# Kinds that are injected into teammates' context. Others are only shown/logged.
SHARED_KINDS = {"note", "file", "decision", "result"}


@dataclass
class TeamMessage:
    sender: str
    text: str
    kind: str = "note"  # note | file | question | answer | vote | decision | result
    to: str = "all"
    task: str = ""
    ts: float = field(default_factory=time.time)


class MessageBus:
    def __init__(
        self,
        log_path: Optional[Path] = None,
        on_post: Optional[Callable[[TeamMessage], None]] = None,
    ) -> None:
        self.log_path = log_path
        self.on_post = on_post
        self.messages: List[TeamMessage] = []
        self._cursors: Dict[str, int] = {}
        self._lock = threading.Lock()

    def post(self, sender: str, text: str, kind: str = "note", to: str = "all", task: str = "") -> TeamMessage:
        message = TeamMessage(sender=sender, text=text.strip(), kind=kind, to=to, task=task)
        with self._lock:
            self.messages.append(message)
            if self.log_path is not None:
                self.log_path.parent.mkdir(parents=True, exist_ok=True)
                with self.log_path.open("a", encoding="utf-8") as handle:
                    handle.write(json.dumps(asdict(message)) + "\n")
        if self.on_post is not None:
            self.on_post(message)
        return message

    def mark(self) -> int:
        with self._lock:
            return len(self.messages)

    def start_reader(self, task: str, since: int) -> None:
        with self._lock:
            self._cursors[task] = since

    def new_for(self, task: str) -> List[TeamMessage]:
        """Teammates' shared messages posted since this task last looked."""
        with self._lock:
            start = self._cursors.get(task, 0)
            self._cursors[task] = len(self.messages)
            return [
                m
                for m in self.messages[start:]
                if m.kind in SHARED_KINDS and m.task != task and m.to in {"all", task}
            ]
