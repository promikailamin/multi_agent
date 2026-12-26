"""What agents may do without asking the user."""

from __future__ import annotations

import re
import threading
from typing import Callable, List, Optional, Set, Tuple

# (question, preview) -> "y" (once), "a" (always for this kind), anything else = no
AskFn = Callable[[str, str], str]

_DESTRUCTIVE = [
    r"\brm\s+(?:-[a-zA-Z]*[rRf]|--recursive|--force)",
    r"\brmdir\b",
    r"\bfind\b.*\s-(?:delete|exec\s+rm)\b",
    r"\bgit\s+(?:push|clean|reset\s+--hard|checkout\s+(?:--\s+)?\.|restore\b|branch\s+-D|stash\s+(?:drop|clear))",
    r"\bsudo\b|\bsu\s+-",
    r"\bmkfs\b|\bdd\s+if=|>\s*/dev/(?!null\b)",
    r"\b(?:shutdown|reboot|halt|poweroff)\b",
    r"\bkill(?:all)?\s+-9\b|\bpkill\b",
    r"\bchmod\s+-R\b|\bchown\s+-R\b",
    r"\b(?:curl|wget)\b[^|;&]*\|\s*(?:sudo\s+)?(?:ba|z)?sh\b",
    r"\b(?:npm|yarn|pnpm)\s+publish\b|\btwine\s+upload\b",
    r"\bdrop\s+(?:table|database)\b",
    r"\bgh\s+(?:repo|release)\s+delete\b",
    r"\btruncate\s+-s\b",
    r"(?:^|[\s=])\.env(?:\.(?!example)[\w-]+)?(?=$|[\s;|&>])",
    r"(?:^|\s)(?:~|/etc|/home|/root|/var|/usr)/",
    r"(?:^|[\s;&|])cd\s+(?:\.\.|/|~)",
    r":\(\)\s*\{",
]
_DESTRUCTIVE_RE = re.compile("|".join(f"(?:{p})" for p in _DESTRUCTIVE), re.IGNORECASE)
_SHELL_OPERATORS = (";", "&&", "||", "|", "`", "$(", "\n", "\r", ">", "<")


def is_risky_command(command: str) -> bool:
    """Commands that can lose work, leak secrets or reach outside the project."""
    return bool(_DESTRUCTIVE_RE.search(command))


class Permissions:
    """Policy for ``write``, ``delete`` and ``shell`` actions.

    ask  - confirm every change and command
    auto - edits run (they can be undone); deletes and risky commands confirm
    yolo - never confirm
    """

    def __init__(
        self,
        mode: str = "auto",
        ask: Optional[AskFn] = None,
        require_shell_approval: bool = False,
        require_delete_approval: bool = True,
        enforce_allowlist: bool = False,
        allowlist: Optional[List[str]] = None,
    ) -> None:
        self.mode = mode
        self.ask = ask
        self.require_shell_approval = require_shell_approval
        self.require_delete_approval = require_delete_approval
        self.enforce_allowlist = enforce_allowlist
        self.allowlist = allowlist or []
        self.always: Set[str] = set()
        self._lock = threading.Lock()

    def _allowlisted(self, command: str) -> bool:
        stripped = command.strip()
        if any(op in stripped for op in _SHELL_OPERATORS):
            return False
        return any(stripped == a or stripped.startswith(f"{a} ") for a in self.allowlist)

    def check(self, kind: str, detail: str, preview: str = "") -> Tuple[bool, str]:
        risky = kind == "shell" and is_risky_command(detail)
        if kind == "shell" and self.enforce_allowlist and not self._allowlisted(detail):
            return False, "Command is not on the configured allowlist."
        if self.mode == "yolo":
            return True, ""
        if self.mode == "ask":
            needed = True
        elif kind == "delete":
            needed = self.require_delete_approval
        elif kind == "shell":
            needed = risky or self.require_shell_approval
        else:
            needed = False
        if not needed:
            return True, ""
        key = f"shell:{detail.strip()}" if risky else kind
        with self._lock:  # one question on screen at a time
            if key in self.always:
                return True, ""
            if self.ask is None:
                return False, "This needs user approval and nobody can be asked (use --yolo to allow)."
            label = {"write": "change", "delete": "delete", "shell": "run"}.get(kind, kind)
            warning = " (risky command)" if risky else ""
            answer = self.ask(f"Allow agent to {label} {detail}?{warning}", preview).strip().lower()
            if answer in {"a", "always"}:
                self.always.add(key)
                return True, ""
            if answer in {"y", "yes"}:
                return True, ""
        return False, "The user declined this action."
