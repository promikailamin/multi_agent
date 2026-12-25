"""Unified diff validation, application, and ownership enforcement."""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import List, Optional, Tuple

from client.file_operations import FileOperations, PathSafetyError, normalize_rel_path

_HUNK_HEADER_RE = re.compile(r"^@@ -(\d+)(?:,(\d+))? \+(\d+)(?:,(\d+))? @@")


class PatchError(ValueError):
    """Raised when a patch is malformed, unsafe, stale, or conflicts with ownership."""


@dataclass
class Hunk:
    old_start: int
    old_count: int
    new_start: int
    new_count: int
    lines: List[str]


def parse_unified_diff(diff_text: str) -> List[Hunk]:
    """Parse hunks from a unified diff for a single file."""
    hunks: List[Hunk] = []
    current_hunk: Optional[Hunk] = None

    for raw_line in diff_text.splitlines():
        match = _HUNK_HEADER_RE.match(raw_line)
        if match:
            if current_hunk is not None:
                hunks.append(current_hunk)
            old_start = int(match.group(1))
            old_count = int(match.group(2)) if match.group(2) is not None else 1
            new_start = int(match.group(3))
            new_count = int(match.group(4)) if match.group(4) is not None else 1
            current_hunk = Hunk(old_start, old_count, new_start, new_count, [])
            continue
        if current_hunk is None:
            continue
        if raw_line.startswith((" ", "+", "-")):
            current_hunk.lines.append(raw_line)
        elif raw_line.startswith("\\"):
            continue

    if current_hunk is not None:
        hunks.append(current_hunk)
    return hunks


def apply_hunks_to_text(original: str, hunks: List[Hunk]) -> str:
    """Apply parsed unified-diff hunks strictly to original text, preserving line endings."""
    if not hunks:
        raise PatchError("Patch contains no valid diff hunks.")

    newline = "\r\n" if "\r\n" in original else "\n"
    had_trailing_newline = original.endswith(("\n", "\r\n"))
    lines = original.splitlines()
    result: List[str] = []
    cursor = 0

    for hunk in hunks:
        actual_old = sum(1 for entry in hunk.lines if entry[0] in (" ", "-"))
        actual_new = sum(1 for entry in hunk.lines if entry[0] in (" ", "+"))
        if actual_old != hunk.old_count:
            raise PatchError(
                f"Hunk old line count mismatch: header declares {hunk.old_count}, body has {actual_old}."
            )
        if actual_new != hunk.new_count:
            raise PatchError(
                f"Hunk new line count mismatch: header declares {hunk.new_count}, body has {actual_new}."
            )

        if hunk.old_start == 0:
            if lines:
                raise PatchError("Invalid hunk old_start=0 for a non-empty file.")
            target_index = 0
        elif hunk.old_count == 0:
            # Unified diffs address zero-length insertions by the line *after*
            # which to insert (for example @@ -2,0 +3,1 @@ inserts after line 2).
            target_index = hunk.old_start
        else:
            target_index = hunk.old_start - 1

        if target_index < cursor:
            raise PatchError("Overlapping hunks detected in patch.")
        if target_index > len(lines):
            raise PatchError(f"Hunk start line {hunk.old_start} exceeds file length {len(lines)}.")

        result.extend(lines[cursor:target_index])
        pos = target_index

        for entry in hunk.lines:
            prefix = entry[0]
            text = entry[1:]
            if prefix == " ":
                if pos >= len(lines) or lines[pos] != text:
                    raise PatchError(
                        f"Context mismatch at line {pos + 1}: expected {text!r}."
                    )
                result.append(lines[pos])
                pos += 1
            elif prefix == "-":
                if pos >= len(lines) or lines[pos] != text:
                    raise PatchError(
                        f"Deletion mismatch at line {pos + 1}: expected {text!r}."
                    )
                pos += 1
            elif prefix == "+":
                result.append(text)

        cursor = pos

    result.extend(lines[cursor:])
    output = newline.join(result)
    if result and (had_trailing_newline or not original):
        output += newline
    return output


class PatchManager:
    def __init__(self, file_ops: FileOperations) -> None:
        self.file_ops = file_ops

    def validate_patch(
        self,
        path: str,
        unified_diff: str,
        owned_files: Optional[List[str]] = None,
        base_commit: Optional[str] = None,
        current_commit: Optional[str] = None,
    ) -> Tuple[bool, str]:
        """Validate path safety, ownership, base commit, and patch applicability."""
        try:
            resolved = self.file_ops.resolve_safe_path(path)
        except PathSafetyError as exc:
            return False, str(exc)

        if resolved.exists():
            if resolved.is_dir():
                return False, f"Cannot patch directory: {path}"
            if self.file_ops.is_binary_file(resolved):
                return False, f"Cannot patch binary file: {path}"

        rel_posix = resolved.relative_to(self.file_ops.root).as_posix()
        if owned_files is not None and len(owned_files) > 0:
            normalized_owned = {normalize_rel_path(p) for p in owned_files}
            if rel_posix not in normalized_owned:
                return False, f"File '{rel_posix}' is outside task owned_files: {sorted(normalized_owned)}"

        if base_commit and current_commit and base_commit != current_commit:
            return False, f"Patch base commit {base_commit} is stale (current: {current_commit})."

        hunks = parse_unified_diff(unified_diff)
        if not hunks:
            return False, "Patch contains no valid unified-diff hunks."

        original = resolved.read_text(encoding="utf-8", errors="replace") if resolved.exists() else ""
        try:
            apply_hunks_to_text(original, hunks)
        except PatchError as exc:
            return False, str(exc)

        return True, "ok"

    def apply_patch(
        self,
        path: str,
        unified_diff: str,
        owned_files: Optional[List[str]] = None,
        base_commit: Optional[str] = None,
        current_commit: Optional[str] = None,
    ) -> str:
        """Validate and apply a unified diff, returning the updated content."""
        valid, reason = self.validate_patch(
            path=path,
            unified_diff=unified_diff,
            owned_files=owned_files,
            base_commit=base_commit,
            current_commit=current_commit,
        )
        if not valid:
            raise PatchError(reason)

        resolved = self.file_ops.resolve_safe_path(path)
        original = resolved.read_text(encoding="utf-8", errors="replace") if resolved.exists() else ""
        hunks = parse_unified_diff(unified_diff)
        updated = apply_hunks_to_text(original, hunks)

        resolved.parent.mkdir(parents=True, exist_ok=True)
        resolved.write_text(updated, encoding="utf-8")
        return updated
