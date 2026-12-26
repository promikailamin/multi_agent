"""File, search and shell tools that agents (and the user) run against the project."""

from __future__ import annotations

import ast
import difflib
import fnmatch
import hashlib
import json
import os
import re
import shutil
import signal
import subprocess
import tempfile
import threading
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Dict, List, Optional, Tuple

import yaml

from client.config import AgentConfig
from client.engine.journal import Claims, Journal, unified_diff
from client.engine.llm import Cancelled
from client.engine.permissions import Permissions
from client.engine.protocol import Action, clean_content
from client.file_operations import FileOperations, PathSafetyError, normalize_rel_path
from client.project_inspector import ProjectInspector

# Agents should see CI files too, so ".github/" is deliberately not excluded.
ENGINE_EXCLUSIONS = [
    ".git/",
    ".agent/",
    "node_modules/",
    "__pycache__/",
    ".venv/",
    "venv/",
    "dist/",
    "build/",
    "target/",
    ".pytest_cache/",
    ".ruff_cache/",
    "*.egg-info/",
    "*.pyc",
    ".coverage",
    ".env",
    ".env.*",
]
_SECRET_ENV = ("PAT_TOKEN", "GH_TOKEN", "GITHUB_TOKEN")
_PLACEHOLDER_RE = re.compile(
    r"^\s*(?:#|//|/\*|<!--|--)\s*(?:"
    r"\.{3}[^\n]*(?:rest|existing|previous|other|same|unchanged|code|remain)"
    r"|(?:\.{3}\s*)?(?:the\s+)?rest of (?:the |this )?(?:code|file|class|function|implementation)"
    r"|(?:\.{3}\s*)?(?:existing|previous|original) (?:code|methods?|functions?|implementation|imports)"
    r"(?:\s+(?:here|remains?\b.*|unchanged|stays?\b.*|goes here))?\s*(?:\.{3})?\s*(?:\*/|-->)?\s*$"
    r")",
    re.IGNORECASE | re.MULTILINE,
)


@dataclass
class ToolResult:
    ok: bool
    output: str
    brief: str = ""
    changed: str = ""


def clip(text: str, limit: int) -> str:
    """Keep both ends: errors and test summaries are usually at the bottom."""
    if len(text) <= limit:
        return text
    head = limit // 3
    return f"{text[:head]}\n... [{len(text) - limit} characters omitted] ...\n{text[-(limit - head):]}"


def syntax_error(path: str, content: str) -> str:
    """Cheap per-language check so a model hears about broken code immediately."""
    suffix = Path(path).suffix.lower()
    try:
        if suffix == ".py":
            ast.parse(content, filename=path)
        elif suffix == ".json" and "//" not in content and "/*" not in content:
            json.loads(content)
        elif suffix in {".yml", ".yaml"} and "{{" not in content:
            list(yaml.compose_all(content))
        elif suffix == ".toml":
            import tomllib

            tomllib.loads(content)
        elif suffix in {".js", ".mjs", ".cjs", ".sh"}:
            checker = ["bash", "-n"] if suffix == ".sh" else ["node", "--check"]
            if shutil.which(checker[0]):
                with tempfile.TemporaryDirectory() as tmp:
                    probe = Path(tmp) / f"check{suffix}"
                    probe.write_text(content, encoding="utf-8")
                    proc = subprocess.run(
                        [*checker, str(probe)], capture_output=True, text=True, timeout=30, check=False
                    )
                if proc.returncode != 0:
                    message = proc.stderr.replace(str(probe), path).strip()
                    # ES module syntax in a .js file is valid for bundlers.
                    if "import statement outside" not in message and "Unexpected token 'export'" not in message:
                        return clip(message, 600)
    except SyntaxError as exc:
        return f"line {exc.lineno}: {exc.msg}"
    except (ValueError, yaml.YAMLError, subprocess.SubprocessError, OSError) as exc:
        return clip(str(exc), 600)
    return ""


def outline(path: str, content: str) -> str:
    """Public names defined in a file, shared so teammates can use them correctly."""
    names: List[str] = []
    suffix = Path(path).suffix.lower()
    if suffix == ".py":
        try:
            tree = ast.parse(content)
        except SyntaxError:
            return ""
        for node in tree.body:
            if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
                names.append(f"{node.name}({ast.unparse(node.args)})")
            elif isinstance(node, ast.ClassDef):
                methods = [
                    n.name
                    for n in node.body
                    if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef)) and not n.name.startswith("_")
                ]
                names.append(f"class {node.name}" + (f" [{', '.join(methods)}]" if methods else ""))
    elif suffix in {".js", ".ts", ".jsx", ".tsx"}:
        names = re.findall(r"^export\s+(?:default\s+)?(?:async\s+)?(?:function|class|const)\s+(\w+)", content, re.M)
    return "; ".join(names[:12])


def _strip_blank_edges(block: str) -> str:
    lines = block.split("\n")
    if lines and not lines[0].strip():
        lines = lines[1:]
    if lines and not lines[-1].strip():
        lines = lines[:-1]
    return "\n".join(lines)


def _indent(lines: List[str]) -> str:
    for line in lines:
        if line.strip():
            return line[: len(line) - len(line.lstrip())]
    return ""


def apply_edit(content: str, search: str, replace: str) -> str:
    """Replace one block, forgiving the whitespace mistakes small models make."""
    search, replace = _strip_blank_edges(search), _strip_blank_edges(replace)
    if not search.strip():
        if not content.strip():
            return replace + "\n"
        raise ValueError("The search block is empty. Copy the exact lines you want to change.")
    count = content.count(search)
    if count == 1:
        return content.replace(search, replace, 1)
    if count > 1:
        raise ValueError(f"The search block matches {count} places. Include more surrounding lines.")

    lines = content.split("\n")
    wanted = search.split("\n")
    size = len(wanted)
    for normalise in (str.rstrip, str.strip):
        target = [normalise(x) for x in wanted]
        hits = [
            i for i in range(len(lines) - size + 1) if [normalise(x) for x in lines[i : i + size]] == target
        ]
        if len(hits) > 1:
            raise ValueError(f"The search block matches {len(hits)} places. Include more surrounding lines.")
        if hits:
            start = hits[0]
            new_lines = replace.split("\n") if replace else []
            have, gave = _indent(lines[start : start + size]), _indent(wanted)
            if have != gave:
                new_lines = [
                    have + line[len(gave) :] if line.startswith(gave) and line.strip() else line
                    for line in new_lines
                ]
            return "\n".join(lines[:start] + new_lines + lines[start + size :])

    best, score = 0, 0.0
    for i in range(max(1, len(lines) - size + 1)):
        ratio = difflib.SequenceMatcher(None, "\n".join(lines[i : i + size]), search).ratio()
        if ratio > score:
            best, score = i, ratio
    closest = "\n".join(lines[best : best + size])
    raise ValueError(f"The search block was not found. The closest lines in the file are:\n{closest}")


def scrubbed_env() -> Dict[str, str]:
    """Release credentials must never reach commands chosen by a remote model."""
    return {k: v for k, v in os.environ.items() if k not in _SECRET_ENV}


def redact(text: str) -> str:
    for key in _SECRET_ENV:
        value = os.environ.get(key, "")
        if len(value) >= 8:
            text = text.replace(value, "[REDACTED]")
    return re.sub(r"\b(?:ghp_[A-Za-z0-9]{20,}|github_pat_[A-Za-z0-9_]{20,})\b", "[REDACTED]", text)


def run_shell(
    command: str,
    cwd: Path,
    timeout: float = 120.0,
    cancel: Optional[threading.Event] = None,
    max_chars: int = 200_000,
) -> Tuple[int, str]:
    """Run a command, killing its whole process group on timeout or interrupt."""
    with tempfile.TemporaryFile() as out:
        try:
            proc = subprocess.Popen(
                command,
                shell=True,
                cwd=str(cwd),
                stdin=subprocess.DEVNULL,
                stdout=out,
                stderr=subprocess.STDOUT,
                env=scrubbed_env(),
                start_new_session=os.name != "nt",
            )
        except OSError as exc:
            return 127, str(exc)

        def _kill() -> None:
            try:
                if os.name != "nt":
                    os.killpg(proc.pid, signal.SIGKILL)
                else:
                    proc.kill()
            except (ProcessLookupError, PermissionError):
                pass
            proc.wait()

        waited = 0.0
        note = ""
        while proc.poll() is None:
            if cancel is not None and cancel.is_set():
                _kill()
                raise Cancelled()
            if waited >= timeout:
                _kill()
                note = f"\n[killed after {timeout:.0f}s timeout]"
                break
            try:
                proc.wait(0.1)
            except subprocess.TimeoutExpired:
                waited += 0.1
        out.seek(0, os.SEEK_END)
        size = out.tell()
        out.seek(max(0, size - max_chars))
        output = out.read().decode("utf-8", errors="replace")
    code = 124 if note else proc.returncode
    return code, redact_output(output) + note
    

def redact_output(text: str) -> str:
    # Bearer headers are redacted too; source files are never rewritten.
    return redact(re.sub(r"(Bearer\s+)[A-Za-z0-9._~+/=-]{8,}", r"\1[REDACTED]", text))


class Workspace:
    """Everything the agents of one session share about the project."""

    def __init__(
        self,
        cfg: AgentConfig,
        journal: Journal,
        permissions: Permissions,
        cancel: Optional[threading.Event] = None,
    ) -> None:
        self.cfg = cfg
        self.root = cfg.project_root
        self.files = FileOperations(self.root, cfg.protected_paths, cfg.max_file_bytes)
        self.inspector = ProjectInspector(
            self.root,
            ignore_file=cfg.ignore_file,
            default_exclusions=ENGINE_EXCLUSIONS,
            max_file_bytes=cfg.max_file_bytes,
        )
        self.journal = journal
        self.permissions = permissions
        self.claims = Claims()
        self.cancel = cancel or threading.Event()
        self.write_lock = threading.RLock()
        self.shell_lock = threading.Lock()

    def list_files(self) -> List[str]:
        return self.inspector.list_files()

    def relative(self, raw: str) -> str:
        """Turn whatever path a model wrote into a project-relative one."""
        path = normalize_rel_path(raw.strip().strip("`'\""))
        if not path:
            raise PathSafetyError("A path is required.")
        candidate = Path(path)
        if candidate.is_absolute():
            try:
                return candidate.resolve().relative_to(self.root).as_posix()
            except ValueError as exc:
                raise PathSafetyError(f"Use a path inside the project, not {path}.") from exc
        prefix = f"{self.root.name}/"
        if path.startswith(prefix) and not (self.root / self.root.name).exists():
            path = path[len(prefix) :]
        return self.files.resolve_safe_path(path, allow_protected=True).relative_to(self.root).as_posix() or "."

    def read_text(self, rel: str) -> str:
        return self.files.read_file(rel)


Observer = Callable[[str, str], None]  # (path, outline)


class Toolbox:
    """One agent's view of the workspace: remembers what it has actually seen."""

    def __init__(
        self,
        workspace: Workspace,
        task_id: str = "main",
        read_only: bool = False,
        output_limit: int = 8000,
        on_change: Optional[Observer] = None,
    ) -> None:
        self.ws = workspace
        self.task_id = task_id
        self.read_only = read_only
        self.output_limit = output_limit
        self.on_change = on_change
        self.seen: Dict[str, str] = {}

    def execute(self, action: Action) -> ToolResult:
        if action.error:
            return ToolResult(False, action.error, f"{action.name} failed: bad syntax")
        handler = getattr(self, f"_tool_{action.name}", None)
        if handler is None:
            return ToolResult(False, f"Unknown tool {action.name}.", action.name)
        if self.read_only and action.name in {"write_file", "edit_file", "delete_file", "move_file", "run"}:
            return ToolResult(False, "Plan mode is read-only. Describe the change instead.", f"blocked {action.name}")
        try:
            return handler(action)
        except Cancelled:
            raise
        except (OSError, ValueError) as exc:  # PathSafetyError is a ValueError
            return ToolResult(False, str(exc), f"{action.name} {action.path} failed")

    @staticmethod
    def _digest(content: str) -> str:
        return hashlib.sha256(content.encode("utf-8", errors="replace")).hexdigest()

    # -- reading ------------------------------------------------------------

    def _tool_read_file(self, action: Action) -> ToolResult:
        rel = self.ws.relative(action.path or action.text())
        target = self.ws.root / rel
        if target.is_dir():
            return self._tool_list_files(Action("list_files", {"path": rel}))
        content = self.ws.read_text(rel)
        lines = content.splitlines()
        start = _as_int(action.attrs.get("start"), 1)
        end = _as_int(action.attrs.get("end"), len(lines))
        chunk = lines[max(0, start - 1) : end]
        note = ""
        budget = self.output_limit
        shown, used = [], 0
        for line in chunk:
            used += len(line) + 1
            if used > budget and shown:
                last = max(1, start) + len(shown) - 1
                note = f'\n[stopped at line {last}; use <read_file path="{rel}" start="{last + 1}"/> for more]'
                break
            shown.append(line)
        self.seen[rel] = self._digest(content)
        body = "\n".join(shown)
        return ToolResult(True, f"{rel} ({len(lines)} lines)\n{body}{note}", f"read {rel} ({len(lines)} lines)")

    def _tool_list_files(self, action: Action) -> ToolResult:
        raw = action.path or action.text() or "."
        prefix = "" if raw in {".", "./", "/"} else self.ws.relative(raw).rstrip("/") + "/"
        pattern = action.attrs.get("pattern", "")
        files = [f for f in self.ws.list_files() if f.startswith(prefix)]
        if pattern:
            files = [f for f in files if fnmatch.fnmatch(f, pattern) or fnmatch.fnmatch(Path(f).name, pattern)]
        if not files:
            return ToolResult(True, f"No files under {raw}.", f"listed {raw} (empty)")
        return ToolResult(True, clip("\n".join(files), self.output_limit), f"listed {raw} ({len(files)} files)")

    def _tool_grep(self, action: Action) -> ToolResult:
        pattern = action.attrs.get("pattern") or action.text()
        if not pattern:
            return ToolResult(False, "grep needs a pattern.", "grep failed")
        flags = re.IGNORECASE if pattern.islower() else 0
        try:
            regex = re.compile(pattern, flags)
        except re.error:
            regex = re.compile(re.escape(pattern), flags)
        raw = action.path or "."
        prefix = "" if raw in {".", "./", "/"} else self.ws.relative(raw)
        matches: List[str] = []
        for rel in self.ws.list_files():
            if prefix and rel != prefix and not rel.startswith(prefix.rstrip("/") + "/"):
                continue
            try:
                content = self.ws.read_text(rel)
            except (OSError, ValueError):
                continue
            for number, line in enumerate(content.splitlines(), start=1):
                if regex.search(line):
                    matches.append(f"{rel}:{number}: {line.strip()[:200]}")
            if len(matches) >= 100:
                break
        output = "\n".join(matches[:100]) or "No matches."
        return ToolResult(True, clip(output, self.output_limit), f"grep {pattern!r}: {len(matches)} matches")

    # -- changing -------------------------------------------------------------

    def _claim(self, rel: str) -> Optional[ToolResult]:
        reason = self.ws.claims.acquire(self.task_id, rel)
        if reason:
            return ToolResult(False, f"{reason} Work on your own files or <share> a note.", f"{rel} is locked")
        return None

    def _commit_write(self, rel: str, old: Optional[str], new: str, verb: str) -> ToolResult:
        if old == new:
            return ToolResult(True, f"{rel} already has exactly this content.", f"{rel} unchanged")
        preview = unified_diff(rel, None if old is None else old.encode(), new.encode())
        allowed, reason = self.ws.permissions.check("write", rel, preview)
        if not allowed:
            return ToolResult(False, reason, f"{verb} {rel} refused")
        with self.ws.write_lock:
            self.ws.journal.record_before(rel)
            self.ws.files.resolve_safe_path(rel)  # protected paths are refused here
            target = self.ws.root / rel
            target.parent.mkdir(parents=True, exist_ok=True)
            data = new.encode("utf-8")
            if old is not None and b"\r\n" in target.read_bytes():
                data = new.replace("\r\n", "\n").replace("\n", "\r\n").encode("utf-8")
            target.write_bytes(data)
        self.seen[rel] = self._digest(self.ws.read_text(rel)) if len(data) <= self.ws.files.max_file_bytes else ""
        added = sum(1 for x in preview.splitlines() if x.startswith("+") and not x.startswith("+++"))
        removed = sum(1 for x in preview.splitlines() if x.startswith("-") and not x.startswith("---"))
        brief = f"{verb} {rel} (+{added} -{removed})"
        problem = syntax_error(rel, new)
        if problem:
            return ToolResult(
                False,
                f"{rel} was saved but has a syntax error: {problem}\nFix it with edit_file.",
                f"{brief}, syntax error",
                rel,
            )
        if self.on_change is not None:
            self.on_change(rel, outline(rel, new))
        return ToolResult(True, f"{brief}. Saved.", brief, rel)

    def _tool_write_file(self, action: Action) -> ToolResult:
        rel = self.ws.relative(action.path)
        self.ws.files.resolve_safe_path(rel)
        content = clean_content(action.body, rel)
        refused = self._claim(rel)
        if refused:
            return refused
        target = self.ws.root / rel
        old: Optional[str] = None
        if target.exists():
            old = self.ws.read_text(rel).replace("\r\n", "\n")
            current = self._digest(self.ws.read_text(rel))
            if self.seen.get(rel) != current:
                # Show it now so the retry does not need an extra read turn.
                self.seen[rel] = current
                return ToolResult(
                    False,
                    f"{rel} already exists and you have not seen its current content. It is:\n"
                    f"{clip(old, self.output_limit)}\nNow change it with edit_file, or resend the COMPLETE file.",
                    f"write {rel} refused: not read yet",
                )
            old_lines, new_lines = len(old.splitlines()), len(content.splitlines())
            if old_lines > 30 and new_lines < old_lines * 0.35:
                return ToolResult(
                    False,
                    f"This would shrink {rel} from {old_lines} to {new_lines} lines. Use edit_file for partial changes.",
                    f"write {rel} refused: would delete most of it",
                )
        placeholder = _PLACEHOLDER_RE.search(content)
        if placeholder and (old is None or placeholder.group(0).strip() not in old):
            return ToolResult(
                False,
                f"Your content contains a placeholder ({placeholder.group(0).strip()!r}). "
                "Write every line of the file, or use edit_file.",
                f"write {rel} refused: placeholder",
            )
        return self._commit_write(rel, old, content, "write")

    def _tool_edit_file(self, action: Action) -> ToolResult:
        rel = self.ws.relative(action.path)
        self.ws.files.resolve_safe_path(rel)
        if not (self.ws.root / rel).is_file():
            return ToolResult(False, f"{rel} does not exist. Create it with write_file.", f"edit {rel} failed")
        refused = self._claim(rel)
        if refused:
            return refused
        old = self.ws.read_text(rel).replace("\r\n", "\n")
        new = old
        for search, replace in action.edits:
            new = apply_edit(new, search, replace)
        if new == old:
            return ToolResult(False, "The replacement is identical to the original; nothing changed.", f"edit {rel}: no-op")
        return self._commit_write(rel, old, new, "edit")

    def _tool_delete_file(self, action: Action) -> ToolResult:
        rel = self.ws.relative(action.path or action.text())
        target = self.ws.files.resolve_safe_path(rel)
        if not target.is_file():
            return ToolResult(False, f"{rel} is not a file.", f"delete {rel} failed")
        refused = self._claim(rel)
        if refused:
            return refused
        allowed, reason = self.ws.permissions.check("delete", rel)
        if not allowed:
            return ToolResult(False, reason, f"delete {rel} refused")
        with self.ws.write_lock:
            self.ws.journal.record_before(rel)
            target.unlink()
        if self.on_change is not None:
            self.on_change(rel, "deleted")
        return ToolResult(True, f"Deleted {rel}.", f"delete {rel}", rel)

    def _tool_move_file(self, action: Action) -> ToolResult:
        source = self.ws.relative(action.attrs.get("from") or action.attrs.get("source") or action.path)
        dest = self.ws.relative(action.attrs.get("to") or action.attrs.get("destination") or "")
        for rel in (source, dest):
            self.ws.files.resolve_safe_path(rel)
            refused = self._claim(rel)
            if refused:
                return refused
        allowed, reason = self.ws.permissions.check("write", f"{source} -> {dest}")
        if not allowed:
            return ToolResult(False, reason, f"move {source} refused")
        with self.ws.write_lock:
            self.ws.journal.record_before(source)
            self.ws.journal.record_before(dest)
            self.ws.files.move_file(source, dest)
        if self.on_change is not None:
            self.on_change(dest, f"moved from {source}")
        return ToolResult(True, f"Moved {source} to {dest}.", f"move {source} -> {dest}", dest)

    def _tool_run(self, action: Action) -> ToolResult:
        command = action.text("command", "cmd")
        if command.startswith("```"):
            command = clean_content("\n" + command, "command.sh").strip()
        if not command:
            return ToolResult(False, "run needs a command.", "run failed")
        allowed, reason = self.ws.permissions.check("shell", command)
        if not allowed:
            return ToolResult(False, reason, f"run refused: {command[:60]}")
        with self.ws.shell_lock:
            code, output = run_shell(command, self.ws.root, self.ws.cfg.command_timeout_seconds, self.ws.cancel)
        first = command.splitlines()[0][:70]
        return ToolResult(
            code == 0,
            f"$ {command}\nexit code {code}\n{clip(output, self.output_limit) or '(no output)'}",
            f"run `{first}` -> exit {code}",
        )


def _as_int(value: Optional[str], default: int) -> int:
    try:
        return int(value) if value is not None else default
    except ValueError:
        return default
