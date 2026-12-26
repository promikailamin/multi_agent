"""Per-turn record of file changes (undo/redo/diff) and file claims between agents."""

from __future__ import annotations

import base64
import difflib
import json
import os
import threading
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Set, Tuple


def _read(path: Path) -> Optional[bytes]:
    return path.read_bytes() if path.is_file() else None


def _encode(data: Optional[bytes]) -> Optional[str]:
    return None if data is None else base64.b64encode(data).decode("ascii")


def _decode(data: Optional[str]) -> Optional[bytes]:
    return None if data is None else base64.b64decode(data)


def _text(data: Optional[bytes]) -> List[str]:
    if data is None:
        return []
    if b"\x00" in data[:4096]:
        return ["<binary content>\n"]
    lines = data.decode("utf-8", errors="replace").splitlines(keepends=True)
    if lines and not lines[-1].endswith("\n"):
        lines[-1] += "\n"
    return lines


def unified_diff(path: str, before: Optional[bytes], after: Optional[bytes]) -> str:
    return "".join(
        difflib.unified_diff(
            _text(before),
            _text(after),
            fromfile=f"a/{path}" if before is not None else "/dev/null",
            tofile=f"b/{path}" if after is not None else "/dev/null",
        )
    )


def write_atomic(path: Path, payload: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(payload, encoding="utf-8")
    os.replace(tmp, path)


class Journal:
    """Changesets, one per user turn, stored as ``changes.json`` in the session."""

    def __init__(self, root: Path, store: Path) -> None:
        self.root = root
        self.store = store
        self._lock = threading.RLock()
        self.turns: List[Dict[str, Any]] = []
        if store.is_file():
            try:
                self.turns = json.loads(store.read_text(encoding="utf-8"))
            except (OSError, json.JSONDecodeError):
                self.turns = []
        self._current: Optional[Dict[str, Any]] = None

    def _save(self) -> None:
        write_atomic(self.store, json.dumps(self.turns))

    def _listed(self, turn: Dict[str, Any]) -> bool:
        # Identity, not equality: two turns can hold identical changes.
        return any(t is turn for t in self.turns)

    def begin(self, label: str) -> None:
        with self._lock:
            self._current = {"label": label[:200], "files": {}, "undone": False}

    def record_before(self, rel: str) -> None:
        """Call before touching a file; only the first state per turn is kept."""
        with self._lock:
            if self._current is None:
                self.begin("manual change")
            assert self._current is not None
            files = self._current["files"]
            if rel in files:
                return
            files[rel] = {"before": _encode(_read(self.root / rel)), "after": None}
            if not self._listed(self._current):
                # A new change makes previously undone turns unreachable.
                self.turns = [t for t in self.turns if not t.get("undone")]
                self.turns.append(self._current)
            self._save()

    def commit(self) -> List[str]:
        """Capture final contents and return the paths that really changed."""
        with self._lock:
            turn = self._current
            self._current = None
            if turn is None or not self._listed(turn):
                return []
            for rel, entry in list(turn["files"].items()):
                entry["after"] = _encode(_read(self.root / rel))
                if entry["after"] == entry["before"]:
                    del turn["files"][rel]
            if not turn["files"]:
                self.turns = [t for t in self.turns if t is not turn]
            self._save()
            return sorted(turn["files"])

    def changed_now(self) -> List[str]:
        with self._lock:
            if self._current is None:
                return []
            return sorted(
                rel
                for rel, e in self._current["files"].items()
                if _encode(_read(self.root / rel)) != e["before"]
            )

    def diff(self) -> str:
        """Diff of the active turn, or of the last turn that is still applied."""
        with self._lock:
            if self._current is not None:
                return "".join(
                    unified_diff(rel, _decode(e["before"]), _read(self.root / rel))
                    for rel, e in sorted(self._current["files"].items())
                )
            turn = next((t for t in reversed(self.turns) if not t.get("undone")), None)
            if turn is None:
                return ""
            return "".join(
                unified_diff(rel, _decode(e["before"]), _decode(e["after"]))
                for rel, e in sorted(turn["files"].items())
            )

    def _swap(self, turn: Dict[str, Any], expect: str, restore: str, force: bool) -> Tuple[List[str], List[str]]:
        conflicts = [
            rel for rel, e in turn["files"].items() if _encode(_read(self.root / rel)) != e[expect]
        ]
        if conflicts and not force:
            return [], sorted(conflicts)
        for rel, entry in turn["files"].items():
            target = self.root / rel
            if self.root.resolve() not in target.resolve().parents:
                continue  # never follow a link out of the project
            data = _decode(entry[restore])
            if data is None:
                if target.is_file():
                    target.unlink()
            else:
                target.parent.mkdir(parents=True, exist_ok=True)
                target.write_bytes(data)
        return sorted(turn["files"]), []

    def undo(self, force: bool = False) -> Tuple[List[str], List[str]]:
        """Returns ``(restored, conflicts)``; conflicts mean you edited since."""
        with self._lock:
            turn = next((t for t in reversed(self.turns) if not t.get("undone")), None)
            if turn is None:
                return [], []
            restored, conflicts = self._swap(turn, "after", "before", force)
            if restored:
                turn["undone"] = True
                self._save()
            return restored, conflicts

    def redo(self, force: bool = False) -> Tuple[List[str], List[str]]:
        with self._lock:
            turn = next((t for t in self.turns if t.get("undone")), None)
            if turn is None:
                return [], []
            restored, conflicts = self._swap(turn, "before", "after", force)
            if restored:
                turn["undone"] = False
                self._save()
            return restored, conflicts


class Claims:
    """Stops two agents that are working in parallel from editing the same file."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self.planned: Dict[str, Set[str]] = {}
        self.held: Dict[str, str] = {}

    def plan(self, task_id: str, files: Iterable[str]) -> None:
        with self._lock:
            self.planned[task_id] = set(files)

    def acquire(self, task_id: str, path: str) -> Optional[str]:
        """Claim ``path`` for a task. Returns the reason when refused."""
        with self._lock:
            holder = self.held.get(path)
            if holder and holder != task_id:
                return f"{path} is being edited by task {holder} right now."
            if path not in self.planned.get(task_id, set()):
                for other, files in self.planned.items():
                    if other != task_id and path in files:
                        return f"{path} belongs to task {other} in the plan."
            self.held[path] = task_id
            return None

    def blocked(self, task_id: str, files: Iterable[str], running: Iterable[str]) -> bool:
        """Would starting ``task_id`` collide with a task that is running?"""
        wanted = set(files)
        with self._lock:
            for other in running:
                if wanted & self.planned.get(other, set()):
                    return True
            return any(self.held.get(p) not in (None, task_id) for p in wanted)

    def release(self, task_id: str) -> None:
        with self._lock:
            self.planned.pop(task_id, None)
            self.held = {p: t for p, t in self.held.items() if t != task_id}
