"""Project root inspection, git state discovery, and ignore-aware file indexing."""

from __future__ import annotations

import fnmatch
import subprocess
from pathlib import Path
from typing import Dict, List, Optional, Tuple

from client.file_operations import FileOperations
from client.schemas import ProjectSnapshot

MANIFEST_TYPES: Dict[str, str] = {
    "pyproject.toml": "python",
    "setup.py": "python",
    "requirements.txt": "python",
    "package.json": "javascript/typescript",
    "Cargo.toml": "rust",
    "go.mod": "go",
    "pom.xml": "java-maven",
    "build.gradle": "java/android-gradle",
    "build.gradle.kts": "kotlin/android-gradle",
    "CMakeLists.txt": "c/c++-cmake",
    "Makefile": "make",
}


def _load_ignore_patterns(root: Path, ignore_file: str, defaults: List[str]) -> List[str]:
    patterns = list(defaults)
    ig_path = root / ignore_file
    if ig_path.exists() and ig_path.is_file():
        for raw in ig_path.read_text(encoding="utf-8", errors="ignore").splitlines():
            line = raw.strip()
            if not line or line.startswith("#"):
                continue
            patterns.append(line)
    return patterns


def _pattern_matches(rel_posix: str, is_dir: bool, raw_pattern: str) -> bool:
    anchored = raw_pattern.startswith("/")
    norm = raw_pattern.lstrip("/")
    dir_only = norm.endswith("/")
    pat = norm.rstrip("/")
    name = rel_posix.rsplit("/", 1)[-1]
    parts = rel_posix.split("/")

    if dir_only:
        if anchored:
            return rel_posix == pat or rel_posix.startswith(f"{pat}/") or (is_dir and fnmatch.fnmatch(rel_posix, pat))
        if is_dir:
            return any(p == pat or fnmatch.fnmatch(p, pat) for p in parts) or fnmatch.fnmatch(rel_posix, pat)
        return any(p == pat or fnmatch.fnmatch(p, pat) for p in parts[:-1])

    if anchored:
        return fnmatch.fnmatch(rel_posix, pat) or rel_posix.startswith(f"{pat}/")
    return fnmatch.fnmatch(name, pat) or fnmatch.fnmatch(rel_posix, pat)


def _matches_ignore(rel_posix: str, is_dir: bool, patterns: List[str]) -> bool:
    ignored = False
    for raw_pattern in patterns:
        if raw_pattern.startswith("!"):
            neg_pat = raw_pattern[1:]
            if neg_pat and _pattern_matches(rel_posix, is_dir, neg_pat):
                ignored = False
        elif _pattern_matches(rel_posix, is_dir, raw_pattern):
            ignored = True
    return ignored


def _run_git(root: Path, args: List[str]) -> Tuple[int, str]:
    try:
        proc = subprocess.run(
            ["git", *args],
            cwd=str(root),
            capture_output=True,
            text=True,
            timeout=10,
            check=False,
        )
        return proc.returncode, proc.stdout.strip()
    except (OSError, subprocess.SubprocessError):
        return 1, ""


class ProjectInspector:
    def __init__(
        self,
        project_root: Path,
        ignore_file: str = ".gitignore",
        default_exclusions: Optional[List[str]] = None,
        max_file_bytes: int = 200_000,
    ) -> None:
        self.root = project_root.resolve()
        self.ignore_file = ignore_file
        self.default_exclusions = default_exclusions or [
            ".git/",
            ".github/",
            ".agent/",
            "node_modules/",
            "__pycache__/",
            ".venv/",
            "venv/",
            "dist/",
            "build/",
            ".env",
            ".env.*",
            "*.pyc",
            "*.zip",
        ]
        self.max_file_bytes = max_file_bytes

    def list_files(self) -> List[str]:
        patterns = _load_ignore_patterns(self.root, self.ignore_file, self.default_exclusions)
        found: List[str] = []

        def _walk(directory: Path) -> None:
            try:
                entries = sorted(directory.iterdir(), key=lambda p: (not p.is_dir(), p.name.lower()))
            except OSError:
                return
            for entry in entries:
                if entry.is_symlink():
                    continue
                rel = entry.relative_to(self.root).as_posix()
                if entry.is_dir():
                    if _matches_ignore(rel, is_dir=True, patterns=patterns):
                        continue
                    _walk(entry)
                elif entry.is_file():
                    if _matches_ignore(rel, is_dir=False, patterns=patterns):
                        continue
                    found.append(rel)

        _walk(self.root)
        return found

    def detect_project_type(self, files: List[str]) -> Tuple[str, List[str]]:
        top_level = {f for f in files if "/" not in f}
        manifests = [m for m in MANIFEST_TYPES if m in top_level]
        if manifests:
            return MANIFEST_TYPES[manifests[0]], manifests
        return "generic", []

    def build_tree(self, files: List[str], max_lines: int = 200) -> str:
        lines = [f"{self.root.name}/"]
        seen_dirs: set[str] = set()
        for rel in sorted(files):
            parts = rel.split("/")
            for i in range(len(parts) - 1):
                dir_key = "/".join(parts[: i + 1])
                if dir_key not in seen_dirs:
                    seen_dirs.add(dir_key)
                    indent = "  " * (i + 1)
                    lines.append(f"{indent}{parts[i]}/")
            indent = "  " * len(parts)
            lines.append(f"{indent}{parts[-1]}")
            if len(lines) >= max_lines:
                lines.append("  ... (truncated)")
                break
        return "\n".join(lines)

    def _read_readme_summary(self, files: List[str]) -> str:
        for candidate in ("README.md", "README.rst", "README.txt", "README"):
            if candidate in files:
                path = self.root / candidate
                try:
                    if path.is_file() and path.stat().st_size <= self.max_file_bytes and not FileOperations.is_binary_file(path):
                        return path.read_text(encoding="utf-8", errors="replace")[:1500]
                except OSError:
                    continue
        return ""

    def inspect(self) -> ProjectSnapshot:
        files = self.list_files()
        project_type, manifests = self.detect_project_type(files)
        rc_head, git_commit = _run_git(self.root, ["rev-parse", "--short", "HEAD"])
        _, git_status = _run_git(self.root, ["status", "--short"])
        tree = self.build_tree(files)
        readme_summary = self._read_readme_summary(files)
        return ProjectSnapshot(
            root=str(self.root),
            project_type=project_type,
            git_commit=git_commit if rc_head == 0 and git_commit else None,
            git_status=git_status,
            manifests=manifests,
            files=files,
            readme_summary=readme_summary,
            tree=tree,
            metadata={"file_count": len(files)},
        )
