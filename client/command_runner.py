"""Local command execution with configurable allowlist, approval, and timeout."""

from __future__ import annotations

import subprocess
from pathlib import Path
from typing import List, Optional

from client.approvals import ApprovalManager
from client.schemas import CommandResult

_ALLOWLIST_BLOCKED_TOKENS = (";", "&&", "||", "|", "`", "$(", "\n", "\r", ">", "<")


class CommandRunner:
    def __init__(
        self,
        project_root: Path,
        allowlist: Optional[List[str]] = None,
        timeout_seconds: int = 120,
        max_output_bytes: int = 65_536,
        require_approval: bool = False,
        enforce_allowlist: bool = False,
        approval_manager: Optional[ApprovalManager] = None,
    ) -> None:
        self.project_root = project_root.resolve()
        self.allowlist = allowlist or []
        self.timeout_seconds = timeout_seconds
        self.max_output_bytes = max_output_bytes
        self.require_approval = require_approval
        self.enforce_allowlist = enforce_allowlist
        self.approval_manager = approval_manager or ApprovalManager(auto_approve=True)

    def is_allowed(self, command: str) -> bool:
        stripped = command.strip()
        if not stripped:
            return False
        if not self.enforce_allowlist:
            return True
        if any(op in stripped for op in _ALLOWLIST_BLOCKED_TOKENS):
            return False
        for allowed in self.allowlist:
            if stripped == allowed or stripped.startswith(f"{allowed} "):
                return True
        return False

    def run(self, command: str) -> CommandResult:
        if not self.is_allowed(command):
            return CommandResult(
                command=command,
                cwd=str(self.project_root),
                exit_code=126,
                stdout="",
                stderr=f"Command rejected by policy allowlist: {command}",
                allowed=False,
            )

        if self.require_approval and not self.approval_manager.request_approval(
            "shell command", command
        ):
            return CommandResult(
                command=command,
                cwd=str(self.project_root),
                exit_code=126,
                stdout="",
                stderr="Command execution cancelled by user.",
                allowed=False,
            )

        try:
            proc = subprocess.run(
                command,
                shell=True,
                cwd=str(self.project_root),
                capture_output=True,
                text=True,
                timeout=self.timeout_seconds,
                check=False,
            )
            return CommandResult(
                command=command,
                cwd=str(self.project_root),
                exit_code=proc.returncode,
                stdout=proc.stdout[: self.max_output_bytes],
                stderr=proc.stderr[: self.max_output_bytes],
                timed_out=False,
                allowed=True,
            )
        except subprocess.TimeoutExpired as exc:
            stdout = (exc.stdout or "") if isinstance(exc.stdout, str) else ""
            stderr = (exc.stderr or "") if isinstance(exc.stderr, str) else ""
            return CommandResult(
                command=command,
                cwd=str(self.project_root),
                exit_code=124,
                stdout=stdout[: self.max_output_bytes],
                stderr=stderr[: self.max_output_bytes] + f"\nTimed out after {self.timeout_seconds}s.",
                timed_out=True,
                allowed=True,
            )
