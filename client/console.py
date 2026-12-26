"""Terminal rendering of engine events, approvals and interruptible background work."""

from __future__ import annotations

import os
import queue
import sys
import threading
import time
from dataclasses import dataclass, field
from typing import Any, Callable, Dict, Optional, Sequence, TextIO, TypeVar

import click

from client.engine.events import UI

T = TypeVar("T")
_COLORS = {
    "architect": "magenta",
    "developer": "blue",
    "debugger": "red",
    "worker": "cyan",
    "reviewer": "yellow",
    "tester": "green",
}
_FRAMES = "|/-\\"


def _printable(text: str) -> str:
    """Model output must not be able to send control sequences to the terminal."""
    return "".join(c for c in text if c in "\n\t" or c.isprintable())


def _one_line(text: str, limit: int = 200) -> str:
    flat = " ".join(_printable(text).split())
    return flat if len(flat) <= limit else flat[: limit - 3] + "..."


class Console(UI):
    def __init__(self, stream: Optional[TextIO] = None, color: Optional[bool] = None) -> None:
        self.stream = stream or sys.stdout
        is_terminal = bool(getattr(self.stream, "isatty", lambda: False)())
        # "dumb" terminals cannot redraw the status line.
        self.tty = is_terminal and os.environ.get("TERM") != "dumb"
        self.color = (self.tty and "NO_COLOR" not in os.environ) if color is None else color
        self.lock = threading.RLock()
        self.active: Dict[str, Dict[str, Any]] = {}
        self._status_shown = False
        self._frame = 0

    def style(self, text: str, **kwargs: Any) -> str:
        return click.style(text, **kwargs) if self.color else text

    def _agent(self, name: str) -> str:
        return self.style(name, fg=_COLORS.get(name, "white"), bold=True)

    def clear_status(self) -> None:
        with self.lock:
            if self._status_shown:
                self.stream.write("\r\033[K")
                self._status_shown = False

    def write(self, text: str = "") -> None:
        with self.lock:
            self.clear_status()
            self.stream.write(text + "\n")
            self.stream.flush()

    def block(self, text: str) -> None:
        self.write(_printable(text))

    def render_status(self) -> None:
        """One live line showing what every busy model is doing."""
        if not self.tty:
            return
        with self.lock:
            if not self.active:
                self.clear_status()
                return
            self._frame = (self._frame + 1) % len(_FRAMES)
            parts = []
            for name, info in list(self.active.items()):
                chars = info.get("chars", 0)
                detail = f"{chars} chars" if chars else f"thinking {int(time.monotonic() - info['since'])}s"
                parts.append(f"{name} {detail}")
            line = f"{_FRAMES[self._frame]} " + " · ".join(parts) + "  (Ctrl-C stops)"
            self.stream.write("\r\033[K" + self.style(line[:110], dim=True))
            self.stream.flush()
            self._status_shown = True

    # -- engine events -------------------------------------------------------

    def info(self, text: str) -> None:
        self.write(self.style(_printable(text), dim=True))

    def warn(self, text: str) -> None:
        self.write(self.style(f"! {_printable(text)}", fg="yellow"))

    def agent_started(self, agent: str, model: str, title: str) -> None:
        with self.lock:
            self.active[agent] = {"since": time.monotonic(), "chars": 0}
        self.write(f"* {self._agent(agent)} {self.style(model, dim=True)}  {_one_line(title, 90)}")

    def agent_finished(self, agent: str, ok: bool, summary: str) -> None:
        with self.lock:
            self.active.pop(agent, None)
        mark = self.style("done" if ok else "failed", fg="green" if ok else "red")
        self.write(f"  {self._agent(agent)} {mark} {_one_line(summary, 160)}".rstrip())

    def thought(self, agent: str, text: str) -> None:
        self.write(f"  {self._agent(agent)} | {self.style(_one_line(text), dim=True)}")

    def tool(self, agent: str, brief: str, ok: bool) -> None:
        mark = self.style("+" if ok else "x", fg="green" if ok else "red")
        self.write(f"  {self._agent(agent)} | {mark} {_one_line(brief, 140)}")

    def message(self, message: Any) -> None:
        if message.kind in {"file", "result"}:  # already visible as tool/finish lines
            return
        target = "the team" if message.to == "all" else message.to
        verb = {
            "question": f"asks {target}:",
            "answer": f"replies to {target}:" if message.to != "all" else "proposes:",
            "vote": "|",
            "decision": "decides:",
        }.get(message.kind, "shares:")
        self.write(f"  {self._agent(message.sender)} {verb} {_one_line(message.text, 260)}")

    def progress(self, agent: str, chars: int) -> None:
        with self.lock:
            self.active.setdefault(agent, {"since": time.monotonic()})["chars"] = chars

    def idle(self, agent: str) -> None:
        with self.lock:
            if agent in self.active:
                self.active[agent] = {"since": time.monotonic(), "chars": 0}

    def plan(self, tasks: Sequence[Any]) -> None:
        self.write(self.style("Plan:", bold=True))
        for task in tasks:
            after = f"  after {', '.join(task.depends_on)}" if task.depends_on else ""
            files = f"  [{', '.join(task.files)}]" if task.files else ""
            self.write(f"  {task.id} {self._agent(task.role)} {_one_line(task.title, 80)}{files}{after}")

    def reset(self) -> None:
        with self.lock:
            self.active.clear()
            self.clear_status()


@dataclass
class _Request:
    question: str
    preview: str
    answer: str = "n"
    done: threading.Event = field(default_factory=threading.Event)


class ApprovalBroker:
    """Agents run on worker threads; only the main thread may read the keyboard."""

    def __init__(self, console: Console, interactive: bool, reader: Callable[[str], str] = input) -> None:
        self.console = console
        self.interactive = interactive
        self.reader = reader
        self._requests: "queue.Queue[_Request]" = queue.Queue()

    def ask(self, question: str, preview: str = "") -> str:
        if not self.interactive:
            self.console.warn(f"Denied (not interactive): {question}")
            return "n"
        request = _Request(question, preview)
        if threading.current_thread() is threading.main_thread():
            self._prompt(request)
        else:
            self._requests.put(request)
            request.done.wait()
        return request.answer

    def _prompt(self, request: _Request) -> None:
        with self.console.lock:  # hold other agents' output while asking
            self.console.clear_status()
            if request.preview:
                lines = request.preview.splitlines()
                self.console.block("\n".join(lines[:60]))
                if len(lines) > 60:
                    self.console.write(f"... {len(lines) - 60} more lines")
            try:
                request.answer = self.reader(f"{_printable(request.question)} [y]es / [a]lways / [N]o: ")
            except EOFError:
                request.answer = "n"
            finally:
                request.done.set()

    def pump(self) -> None:
        while True:
            try:
                request = self._requests.get_nowait()
            except queue.Empty:
                return
            self._prompt(request)

    def deny_all(self) -> None:
        while True:
            try:
                self._requests.get_nowait().done.set()
            except queue.Empty:
                return


def run_interruptible(
    work: Callable[[], T], console: Console, broker: ApprovalBroker, cancel: threading.Event
) -> T:
    """Run ``work`` in the background so Ctrl-C can stop it cleanly."""
    cancel.clear()
    outcome: Dict[str, Any] = {}

    def _target() -> None:
        try:
            outcome["value"] = work()
        except BaseException as exc:  # re-raised on the main thread
            outcome["error"] = exc

    thread = threading.Thread(target=_target, daemon=True)
    thread.start()
    while thread.is_alive():
        try:
            broker.pump()
            console.render_status()
            thread.join(0.15)
        except KeyboardInterrupt:
            if cancel.is_set():
                raise  # second Ctrl-C: give up waiting
            cancel.set()
            broker.deny_all()
            console.warn("Stopping... (Ctrl-C again to quit)")
    console.reset()
    if "error" in outcome:
        raise outcome["error"]
    return outcome["value"]
