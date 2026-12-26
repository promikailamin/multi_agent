"""Interface between the engine and whatever is showing progress to the user."""

from __future__ import annotations

from typing import Any, Sequence


class UI:
    """Silent base class; the terminal renderer overrides these."""

    def info(self, text: str) -> None:
        pass

    def warn(self, text: str) -> None:
        pass

    def agent_started(self, agent: str, model: str, title: str) -> None:
        pass

    def agent_finished(self, agent: str, ok: bool, summary: str) -> None:
        pass

    def thought(self, agent: str, text: str) -> None:
        pass

    def tool(self, agent: str, brief: str, ok: bool) -> None:
        pass

    def message(self, message: Any) -> None:
        pass

    def progress(self, agent: str, chars: int) -> None:
        pass

    def idle(self, agent: str) -> None:
        pass

    def plan(self, tasks: Sequence[Any]) -> None:
        pass
