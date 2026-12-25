"""Logging setup with automatic secret/token redaction."""

from __future__ import annotations

import logging
import re
from pathlib import Path
from typing import Optional

_SECRET_PATTERNS = [
    (re.compile(r"(Bearer\s+)[A-Za-z0-9._~+/=-]+", re.IGNORECASE), r"\1[REDACTED]"),
    (re.compile(r"((?:TOKEN|SECRET|PASSWORD|API_KEY)\s*[=:]\s*['\"]?)([^\s'\"]+)", re.IGNORECASE), r"\1[REDACTED]"),
    (re.compile(r"\b(?:ghp_[A-Za-z0-9]{20,}|github_pat_[A-Za-z0-9_]{20,})\b"), "[REDACTED]"),
]


def redact_sensitive_text(text: str) -> str:
    result = text
    for pattern, replacement in _SECRET_PATTERNS:
        result = pattern.sub(replacement, result)
    return result


class RedactingFilter(logging.Filter):
    def filter(self, record: logging.LogRecord) -> bool:
        if record.args:
            # Render before redacting so key/value patterns cannot consume a
            # printf placeholder such as ``token=%s`` and break formatting.
            try:
                rendered = record.getMessage()
            except Exception:
                rendered = f"{record.msg} {' '.join(str(a) for a in record.args)}"
            record.msg = redact_sensitive_text(rendered)
            record.args = ()
        elif isinstance(record.msg, str):
            record.msg = redact_sensitive_text(record.msg)
        return True


def configure_logging(
    level: int = logging.INFO,
    log_file: Optional[Path] = None,
    reset: bool = False,
) -> logging.Logger:
    logger = logging.getLogger("distributed_agent")
    logger.setLevel(level)

    if reset:
        logger.handlers.clear()

    formatter = logging.Formatter(
        "%(asctime)s [%(levelname)s] %(name)s: %(message)s",
        datefmt="%Y-%m-%dT%H:%M:%S",
    )
    redactor = RedactingFilter()

    if not any(isinstance(h, logging.StreamHandler) and not isinstance(h, logging.FileHandler) for h in logger.handlers):
        stream_handler = logging.StreamHandler()
        stream_handler.setFormatter(formatter)
        stream_handler.addFilter(redactor)
        logger.addHandler(stream_handler)

    if log_file is not None:
        resolved = log_file.resolve()
        if not any(isinstance(h, logging.FileHandler) and Path(h.baseFilename).resolve() == resolved for h in logger.handlers):
            log_file.parent.mkdir(parents=True, exist_ok=True)
            file_handler = logging.FileHandler(log_file, encoding="utf-8")
            file_handler.setFormatter(formatter)
            file_handler.addFilter(redactor)
            logger.addHandler(file_handler)

    return logger
