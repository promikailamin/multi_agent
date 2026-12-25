"""Client configuration loader for non-secret settings and env-backed tokens."""

from __future__ import annotations

import os
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional

import yaml

DEFAULT_CONFIG_PATH = Path.home() / ".config" / "distributed-agent" / "config.yml"
REPO_ROOT = Path(__file__).resolve().parent.parent

DEFAULT_WORKERS: Dict[str, Dict[str, str]] = {
    "architect": {"url_env": "ARCHITECT_URL", "token_env": "ARCHITECT_TOKEN", "model": "qwen2.5-coder:7b-instruct-q4_K_M"},
    "developer": {"url_env": "DEVELOPER_URL", "token_env": "DEVELOPER_TOKEN", "model": "qwen2.5-coder:7b-instruct-q4_K_M"},
    "debugger": {"url_env": "DEBUGGER_URL", "token_env": "DEBUGGER_TOKEN", "model": "qwen2.5-coder:3b-instruct-q4_K_M"},
    "worker": {"url_env": "WORKER_URL", "token_env": "WORKER_TOKEN", "model": "qwen2.5-coder:3b-instruct-q4_K_M"},
    "reviewer": {"url_env": "REVIEWER_URL", "token_env": "REVIEWER_TOKEN", "model": "qwen2.5-coder:3b-instruct-q4_K_M"},
    "tester": {"url_env": "TESTER_URL", "token_env": "TESTER_TOKEN", "model": "qwen2.5-coder:3b-instruct-q4_K_M"},
}

_FORBIDDEN_CONFIG_KEY_PARTS = ("token", "secret", "password", "api_key", "apikey", "auth", "bearer")


def _parse_bool(value: Any, default: bool) -> bool:
    if isinstance(value, bool):
        return value
    if value is None:
        return default
    if isinstance(value, (int, float)):
        return bool(value)
    if isinstance(value, str):
        norm = value.strip().lower()
        if norm in {"true", "1", "yes", "on"}:
            return True
        if norm in {"false", "0", "no", "off", ""}:
            return False
    return default


@dataclass
class WorkerEndpointConfig:
    worker_id: str
    url: str
    model: str
    token: Optional[str] = None


@dataclass
class AgentConfig:
    project_root: Path = field(default_factory=lambda: Path(".").resolve())
    ignore_file: str = ".gitignore"
    max_file_bytes: int = 200_000
    max_context_tokens: int = 24_000
    max_parallel_tasks: int = 2
    max_repair_attempts: int = 2
    max_json_retries: int = 1
    require_approval_for_delete: bool = True
    require_approval_for_overwrite: bool = True
    require_approval_for_shell: bool = False
    enforce_allowlist: bool = False
    apply_mode: str = "review"
    command_timeout_seconds: int = 120
    command_allowlist: List[str] = field(default_factory=list)
    default_exclusions: List[str] = field(default_factory=list)
    protected_paths: List[str] = field(default_factory=lambda: [".git/", ".agent/", ".env", ".env.*"])
    workers: Dict[str, WorkerEndpointConfig] = field(default_factory=dict)


_DOTENV_KEY_RE = re.compile(r"^[A-Za-z_][A-Za-z0-9_]*$")


def _parse_dotenv_value(raw: str) -> str:
    value = raw.strip()
    if value and value[0] in {'"', "'"}:
        quote = value[0]
        chars = []
        escaped = False
        for idx in range(1, len(value)):
            ch = value[idx]
            if quote == '"' and escaped:
                chars.append({"n": "\n", "r": "\r", "t": "\t", '"': '"', "\\": "\\"}.get(ch, ch))
                escaped = False
                continue
            if quote == '"' and ch == "\\":
                escaped = True
                continue
            if ch == quote:
                return "".join(chars)
            chars.append(ch)
        return "".join(chars)
    # Inline comments in unquoted values start after whitespace.
    if " #" in value:
        value = value.split(" #", 1)[0].rstrip()
    return value


def _load_dotenv_file(path: Path) -> None:
    """Load KEY=VALUE pairs without overriding variables already present in the environment."""
    if not path.is_file():
        return
    try:
        lines = path.read_text(encoding="utf-8-sig").splitlines()
    except OSError:
        return
    for raw_line in lines:
        line = raw_line.strip()
        if not line or line.startswith("#"):
            continue
        if line.startswith("export "):
            line = line[len("export ") :].lstrip()
        if "=" not in line:
            continue
        key, raw_value = line.split("=", 1)
        key = key.strip()
        if not _DOTENV_KEY_RE.match(key) or key in os.environ:
            continue
        os.environ[key] = _parse_dotenv_value(raw_value)


def _expand_env(value: str) -> str:
    if not value:
        return ""
    return os.path.expandvars(value).strip()


def _load_yaml_file(path: Path) -> Dict[str, Any]:
    if not path.exists():
        return {}
    data = yaml.safe_load(path.read_text(encoding="utf-8"))
    return data if isinstance(data, dict) else {}


def load_config(
    config_path: Optional[Path] = None,
    project_root: Optional[Path] = None,
) -> AgentConfig:
    """Load configuration from defaults, config/safety.yml, user config.yml, and env vars."""
    safety_data = _load_yaml_file(REPO_ROOT / "config" / "safety.yml")
    user_path = config_path or DEFAULT_CONFIG_PATH
    user_data = _load_yaml_file(user_path)

    inspection_cfg = safety_data.get("inspection", {})
    file_ops_cfg = safety_data.get("file_operations", {})
    cmd_cfg = safety_data.get("commands", {})
    orch_cfg = safety_data.get("orchestrator", {})

    user_project = user_data.get("project", {}) if isinstance(user_data.get("project"), dict) else {}
    user_orch = user_data.get("orchestrator", {}) if isinstance(user_data.get("orchestrator"), dict) else {}
    user_cmds = user_data.get("commands", {}) if isinstance(user_data.get("commands"), dict) else {}
    user_workers = user_data.get("workers", {}) if isinstance(user_data.get("workers"), dict) else {}

    resolved_root = (project_root or Path(user_project.get("root", "."))).resolve()
    # A project-local .env is loaded after the project root is known. Existing
    # process environment variables always take precedence over .env values.
    _load_dotenv_file(resolved_root / ".env")
    shared_token = os.environ.get("AGENT_SHARED_TOKEN", "").strip() or None

    workers: Dict[str, WorkerEndpointConfig] = {}
    for wid, defaults in DEFAULT_WORKERS.items():
        uw = user_workers.get(wid, {}) if isinstance(user_workers, dict) else {}
        raw_url = uw.get("url") or os.environ.get(defaults["url_env"], "")
        url = _expand_env(str(raw_url))
        if url.startswith("${") and url.endswith("}"):
            url = ""
        model = str(uw.get("model") or defaults["model"])
        token = os.environ.get(defaults["token_env"], "").strip() or shared_token
        workers[wid] = WorkerEndpointConfig(
            worker_id=wid,
            url=url.rstrip("/"),
            model=model,
            token=token,
        )

    return AgentConfig(
        project_root=resolved_root,
        ignore_file=str(user_project.get("ignore_file", ".gitignore")),
        max_file_bytes=int(user_project.get("max_file_bytes", inspection_cfg.get("max_file_bytes", 200_000))),
        max_context_tokens=int(
            user_project.get("max_context_tokens", inspection_cfg.get("max_context_tokens", 24_000))
        ),
        max_parallel_tasks=int(user_orch.get("max_parallel_tasks", orch_cfg.get("max_parallel_tasks", 2))),
        max_repair_attempts=int(user_orch.get("max_repair_attempts", orch_cfg.get("max_repair_attempts", 2))),
        max_json_retries=int(user_orch.get("max_json_retries", orch_cfg.get("max_json_retries", 1))),
        require_approval_for_delete=_parse_bool(
            user_orch.get("require_approval_for_delete"),
            _parse_bool(file_ops_cfg.get("require_approval_for_delete"), True),
        ),
        require_approval_for_overwrite=_parse_bool(
            user_orch.get("require_approval_for_overwrite"),
            _parse_bool(file_ops_cfg.get("require_approval_for_overwrite"), True),
        ),
        require_approval_for_shell=_parse_bool(
            user_orch.get("require_approval_for_shell", user_cmds.get("require_approval_for_shell")),
            _parse_bool(cmd_cfg.get("require_approval_for_shell"), False),
        ),
        enforce_allowlist=_parse_bool(
            user_orch.get("enforce_allowlist", user_cmds.get("enforce_allowlist")),
            _parse_bool(cmd_cfg.get("enforce_allowlist"), False),
        ),
        apply_mode=str(user_orch.get("apply_mode", orch_cfg.get("apply_mode", "review"))),
        command_timeout_seconds=int(
            user_cmds.get("timeout_seconds", cmd_cfg.get("timeout_seconds", 120))
        ),
        command_allowlist=list(user_cmds.get("allowlist", cmd_cfg.get("allowlist", []))),
        default_exclusions=list(
            user_project.get("default_exclusions", inspection_cfg.get("default_exclusions", []))
        ),
        protected_paths=list(
            user_project.get(
                "protected_paths",
                file_ops_cfg.get("protected_paths", [".git/", ".agent/", ".env", ".env.*"]),
            )
        ),
        workers=workers,
    )


def save_config_value(key: str, value: str, config_path: Optional[Path] = None) -> Path:
    """Persist a non-secret configuration key into config.yml (supports nested dotted keys)."""
    lowered = key.lower()
    if any(part in lowered for part in _FORBIDDEN_CONFIG_KEY_PARTS):
        raise ValueError("Refusing to write secrets or tokens into config.yml. Use environment variables.")

    target = config_path or DEFAULT_CONFIG_PATH
    data = _load_yaml_file(target)

    if key.endswith("_url"):
        wid = key[:-4]
        if wid not in DEFAULT_WORKERS:
            raise ValueError(f"Unknown worker ID for key '{key}'. Expected one of: {', '.join(DEFAULT_WORKERS)}")
        data.setdefault("workers", {}).setdefault(wid, {})["url"] = value.rstrip("/")
    elif "." in key:
        parts = [p for p in key.split(".") if p]
        cursor = data
        for part in parts[:-1]:
            if not isinstance(cursor.get(part), dict):
                cursor[part] = {}
            cursor = cursor[part]
        cursor[parts[-1]] = value
    else:
        data[key] = value

    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(yaml.safe_dump(data, sort_keys=False), encoding="utf-8")
    return target
