"""Typed view over the ``engine:`` section of the YAML configuration."""

from __future__ import annotations

import os
from dataclasses import dataclass, field, fields
from pathlib import Path
from typing import Any, Dict, List, Optional

import yaml

from client import config as client_config
from client.config import AgentConfig

TEAM_MODES = ("auto", "on", "off")
PERMISSION_MODES = ("ask", "auto", "yolo")


@dataclass
class EngineSettings:
    team_mode: str = "auto"
    permission_mode: str = "auto"
    max_steps: int = 16
    max_agents: int = 6
    context_length: int = 8192
    max_output: int = 2048
    temperature: float = 0.2
    plan_vote: bool = True
    review_vote: bool = True
    verify: bool = True
    verify_command: str = ""
    max_fix_rounds: int = 2
    max_help_requests: int = 3
    stall_timeout: float = 1800.0  # seconds without new output; 0 = wait forever
    lost_contact_timeout: float = 120.0  # seconds a worker may stay unreachable
    slow_notice: float = 120.0  # how often to report a slow model; 0 = never
    poll_interval: float = 1.0
    discovery_repo: str = ""
    discovery_tag: str = "models-list"
    models: List[Dict[str, Any]] = field(default_factory=list)

    @classmethod
    def from_config(cls, cfg: AgentConfig) -> "EngineSettings":
        raw = cfg.engine or {}
        values: Dict[str, Any] = {}
        for item in fields(cls):
            if item.name not in raw or raw[item.name] is None:
                continue
            value = raw[item.name]
            default = getattr(cls(), item.name)
            try:
                if isinstance(default, bool):
                    value = client_config._parse_bool(value, default)
                elif isinstance(default, int):
                    value = int(value)
                elif isinstance(default, float):
                    value = float(value)
                elif isinstance(default, list):
                    value = value if isinstance(value, list) else []
                else:
                    value = str(value)
            except (TypeError, ValueError):
                continue
            values[item.name] = value
        settings = cls(**values)
        if settings.team_mode not in TEAM_MODES:
            settings.team_mode = "auto"
        if settings.permission_mode not in PERMISSION_MODES:
            settings.permission_mode = "ask"
        if not settings.discovery_repo:
            settings.discovery_repo = os.environ.get("GITHUB_REPOSITORY", "").strip()
            if settings.discovery_repo == "owner/repo":
                settings.discovery_repo = ""
        return settings


def save_extra_models(models: List[Dict[str, Any]], config_path: Optional[Path] = None) -> Path:
    """Persist user-added model endpoints under ``engine.models``."""
    target = config_path or client_config.DEFAULT_CONFIG_PATH
    data = client_config._load_yaml_file(target)
    if not isinstance(data.get("engine"), dict):
        data["engine"] = {}
    data["engine"]["models"] = models
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(yaml.safe_dump(data, sort_keys=False), encoding="utf-8")
    return target
