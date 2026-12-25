"""Approval policy and interactive prompt helpers."""

from __future__ import annotations

from typing import Callable, Optional


class ApprovalManager:
    def __init__(
        self,
        auto_approve: bool = False,
        prompter: Optional[Callable[[str], bool]] = None,
    ) -> None:
        self.auto_approve = auto_approve
        self._prompter = prompter or self._default_prompt

    @staticmethod
    def _default_prompt(message: str) -> bool:
        try:
            answer = input(f"{message} [y/N]: ").strip().lower()
        except EOFError:
            return False
        return answer in {"y", "yes"}

    def request_approval(self, action: str, detail: str = "") -> bool:
        if self.auto_approve:
            return True
        prompt = f"Approve {action}?"
        if detail:
            prompt = f"{prompt}\n{detail}"
        return self._prompter(prompt)
