"""Safe local file operations with strict path confinement and backup/rollback."""

from __future__ import annotations

import fnmatch
import shutil
from pathlib import Path
from typing import Dict, List, Optional


class PathSafetyError(ValueError):
    """Raised when a file operation targets a disallowed or unsafe path."""


def normalize_rel_path(path: str) -> str:
    """Normalize a model-supplied relative path without stripping hidden-file dots."""
    normalized = path.replace("\\", "/").strip()
    while normalized.startswith("./"):
        normalized = normalized[2:]
    return normalized


class FileOperations:
    def __init__(
        self,
        project_root: Path,
        protected_paths: Optional[List[str]] = None,
        max_file_bytes: int = 200_000,
    ) -> None:
        self.root = project_root.resolve()
        self.protected_paths = protected_paths or [".git/", ".agent/", ".env", ".env.*"]
        self.max_file_bytes = max_file_bytes

    def resolve_safe_path(self, relative_path: str, allow_protected: bool = False) -> Path:
        """Resolve a relative path and verify it stays strictly inside the project root."""
        if not relative_path or "\x00" in relative_path:
            raise PathSafetyError(f"Invalid path: {relative_path!r}")

        candidate = Path(relative_path)
        if candidate.is_absolute():
            raise PathSafetyError(f"Absolute paths are rejected: {relative_path}")

        joined = self.root / candidate
        resolved = joined.resolve(strict=False)
        try:
            rel_posix = resolved.relative_to(self.root).as_posix()
        except ValueError as exc:
            raise PathSafetyError(f"Path escapes project root: {relative_path}") from exc

        if not allow_protected and self.is_protected(rel_posix):
            raise PathSafetyError(f"Write to protected path is forbidden: {rel_posix}")

        return resolved

    def is_protected(self, rel_posix: str) -> bool:
        parts = rel_posix.split("/")
        name = parts[-1] if parts else rel_posix
        for pattern in self.protected_paths:
            if pattern.endswith("/"):
                dir_name = pattern.rstrip("/")
                if rel_posix == dir_name or rel_posix.startswith(f"{dir_name}/"):
                    return True
            else:
                if fnmatch.fnmatch(rel_posix, pattern) or fnmatch.fnmatch(name, pattern):
                    return True
        return False

    @staticmethod
    def is_binary_file(path: Path) -> bool:
        try:
            chunk = path.read_bytes()[:4096]
        except OSError:
            return True
        return b"\x00" in chunk

    def read_file(self, relative_path: str) -> str:
        target = self.resolve_safe_path(relative_path, allow_protected=True)
        if not target.exists() or not target.is_file():
            raise FileNotFoundError(f"File not found: {relative_path}")
        if self.is_protected(target.relative_to(self.root).as_posix()):
            raise PathSafetyError(f"Reading protected path is forbidden: {relative_path}")
        size = target.stat().st_size
        if size > self.max_file_bytes:
            raise PathSafetyError(f"File exceeds size limit ({size} > {self.max_file_bytes}): {relative_path}")
        if self.is_binary_file(target):
            raise PathSafetyError(f"Binary file cannot be read as text: {relative_path}")
        return target.read_text(encoding="utf-8", errors="replace")

    def create_file(self, relative_path: str, content: str, overwrite: bool = False) -> Path:
        target = self.resolve_safe_path(relative_path)
        if target.exists() and target.is_dir():
            raise IsADirectoryError(f"Target path is a directory: {relative_path}")
        if target.exists() and not overwrite:
            raise FileExistsError(f"File already exists (overwrite not authorized): {relative_path}")
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(content, encoding="utf-8")
        return target

    def edit_file(
        self,
        relative_path: str,
        new_content: str,
        expected_original: Optional[str] = None,
    ) -> Path:
        target = self.resolve_safe_path(relative_path)
        if not target.exists() or not target.is_file():
            raise FileNotFoundError(f"Cannot edit missing file: {relative_path}")
        if self.is_binary_file(target):
            raise PathSafetyError(f"Cannot edit binary file: {relative_path}")
        current = target.read_text(encoding="utf-8", errors="replace")
        if expected_original is not None and current != expected_original:
            raise ValueError(f"Original content mismatch for {relative_path}; patch is stale.")
        target.write_text(new_content, encoding="utf-8")
        return target

    def delete_file(self, relative_path: str, approved: bool = False, backup_dir: Optional[Path] = None) -> Path:
        if not approved:
            raise PermissionError(f"Deleting {relative_path} requires explicit approval.")
        target = self.resolve_safe_path(relative_path)
        if not target.exists() or not target.is_file():
            raise FileNotFoundError(f"Cannot delete missing file: {relative_path}")
        if backup_dir is not None:
            rel = target.relative_to(self.root)
            dest = backup_dir / rel
            dest.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(target, dest)
        target.unlink()
        return target

    def move_file(self, source_rel: str, dest_rel: str) -> Path:
        src = self.resolve_safe_path(source_rel)
        dst = self.resolve_safe_path(dest_rel)
        if not src.exists():
            raise FileNotFoundError(f"Source file not found: {source_rel}")
        if src.is_dir():
            raise IsADirectoryError(f"Refusing to move directory with move_file: {source_rel}")
        if dst.exists():
            raise FileExistsError(f"Destination already exists: {dest_rel}")
        dst.parent.mkdir(parents=True, exist_ok=True)
        shutil.move(str(src), str(dst))
        return dst

    def snapshot_files(self, paths: List[str]) -> Dict[str, Optional[str]]:
        """Capture current contents (None if absent) for rollback support."""
        snap: Dict[str, Optional[str]] = {}
        for rel in paths:
            try:
                target = self.resolve_safe_path(rel)
            except PathSafetyError:
                continue
            if target.exists() and target.is_file() and not self.is_binary_file(target):
                snap[rel] = target.read_text(encoding="utf-8", errors="replace")
            else:
                snap[rel] = None
        return snap

    def restore_snapshot(self, snapshot: Dict[str, Optional[str]]) -> None:
        """Restore files from a snapshot captured by snapshot_files."""
        for rel, content in snapshot.items():
            target = self.resolve_safe_path(rel)
            if content is None:
                if target.exists() and (target.is_file() or target.is_symlink()):
                    target.unlink()
            else:
                if target.exists() and target.is_dir():
                    raise IsADirectoryError(f"Cannot restore file over directory: {rel}")
                target.parent.mkdir(parents=True, exist_ok=True)
                target.write_text(content, encoding="utf-8")
