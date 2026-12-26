"""Parse tool calls out of free-form model output.

Small models are unreliable with JSON escaping, so the primary syntax is plain
tags with raw file content. JSON tool calls are accepted as a fallback because
some chat templates produce them natively.
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Tuple

TOOLS = (
    "read_file",
    "list_files",
    "grep",
    "write_file",
    "edit_file",
    "delete_file",
    "move_file",
    "run",
    "share",
    "ask_help",
    "ask_team",
    "done",
)
ALIASES = {
    "create_file": "write_file",
    "str_replace": "edit_file",
    "bash": "run",
    "shell": "run",
    "run_command": "run",
    "execute_command": "run",
    "search_files": "grep",
    "ls": "list_files",
    "finish": "done",
    "final_answer": "done",
}
_NAMES = "|".join(sorted([*TOOLS, *ALIASES], key=len, reverse=True))
_ATTR = r"""\s+[\w-]+\s*=\s*(?:"[^"]*"|'[^']*'|[^\s"'<>]+?(?=\s|/?>))"""
_OPEN_RE = re.compile(rf"<({_NAMES})((?:{_ATTR})*)\s*(/?)>")
_ATTR_RE = re.compile(r"""([\w-]+)\s*=\s*(?:"([^"]*)"|'([^']*)'|([^\s"'<>]+))""")
_SEARCH_TAGS_RE = re.compile(
    r"<(search|old)>(.*?)</\1>\s*<(replace|new)>(.*?)</\3>", re.DOTALL
)
_MARKER_RE = re.compile(
    r"^<{5,9} ?SEARCH[^\n]*\n(.*?)^={5,9}[ \t]*\n(.*?)^>{5,9} ?REPLACE[^\n]*$",
    re.DOTALL | re.MULTILINE,
)


@dataclass
class Action:
    name: str
    attrs: Dict[str, str] = field(default_factory=dict)
    body: str = ""
    edits: List[Tuple[str, str]] = field(default_factory=list)
    error: str = ""

    @property
    def path(self) -> str:
        return (self.attrs.get("path") or self.attrs.get("file_path") or "").strip()

    def text(self, *keys: str) -> str:
        """Argument given either as the tag body or as one of the attributes."""
        if self.body.strip():
            return self.body.strip()
        for key in keys:
            if self.attrs.get(key):
                return str(self.attrs[key]).strip()
        return ""


def clean_content(content: str, path: str) -> str:
    """Remove formatting artefacts around file content without touching the code."""
    if content.startswith("\r\n"):
        content = content[2:]
    elif content.startswith("\n"):
        content = content[1:]
    stripped = content.strip()
    if stripped.startswith("```") and stripped.endswith("```") and not path.lower().endswith((".md", ".mdx")):
        lines = stripped.splitlines()
        if len(lines) >= 2 and lines[-1].strip() == "```":
            content = "\n".join(lines[1:-1])
    content = content.rstrip(" \t")
    if content and not content.endswith("\n"):
        content += "\n"
    return content


def _parse_edits(body: str) -> List[Tuple[str, str]]:
    edits = [(m.group(2), m.group(4)) for m in _SEARCH_TAGS_RE.finditer(body)]
    if not edits:
        edits = [(m.group(1), m.group(2)) for m in _MARKER_RE.finditer(body)]
    return edits


def parse_actions(text: str, truncated: bool = False) -> Tuple[str, List[Action]]:
    """Split a reply into ``(prose, actions)``."""
    actions: List[Action] = []
    prose: List[str] = []
    pos = 0
    while True:
        match = _OPEN_RE.search(text, pos)
        if match is None:
            prose.append(text[pos:])
            break
        prose.append(text[pos : match.start()])
        raw_name, raw_attrs, self_closing = match.group(1), match.group(2), match.group(3)
        name = ALIASES.get(raw_name, raw_name)
        attrs = {m.group(1): next(g for g in m.groups()[1:] if g is not None) for m in _ATTR_RE.finditer(raw_attrs)}
        action = Action(name=name, attrs=attrs)
        if self_closing:
            pos = match.end()
        else:
            closing = f"</{raw_name}>"
            end = text.find(closing, match.end())
            if end != -1:
                action.body = text[match.end() : end]
                pos = end + len(closing)
            else:
                following = _OPEN_RE.search(text, match.end())
                stop = following.start() if following else len(text)
                action.body = text[match.end() : stop]
                pos = stop
                # A cut-off file must never be written as if it were complete.
                if name in {"write_file", "edit_file"} and (truncated or following):
                    action.error = (
                        f"<{raw_name}> was not closed with {closing}"
                        + (" because your reply hit the length limit. Send a smaller change." if truncated else ".")
                    )
        if name == "edit_file" and not action.error:
            action.edits = _parse_edits(action.body)
            if not action.edits:
                action.error = "edit_file needs <search>old lines</search><replace>new lines</replace>."
        actions.append(action)

    if not actions:
        json_actions = _parse_json_actions(text)
        if json_actions:
            return "", json_actions
    return "".join(prose).strip(), actions


def _json_objects(text: str) -> List[Dict[str, Any]]:
    decoder = json.JSONDecoder()
    found: List[Dict[str, Any]] = []
    idx = 0
    while True:
        start = text.find("{", idx)
        if start == -1:
            return found
        try:
            obj, end = decoder.raw_decode(text, start)
        except json.JSONDecodeError:
            idx = start + 1
            continue
        if isinstance(obj, dict):
            found.append(obj)
        idx = end


def extract_json(text: str) -> Optional[Dict[str, Any]]:
    """First JSON object in a reply, tolerating fences and surrounding prose."""
    objects = _json_objects(text or "")
    return objects[0] if objects else None


def _parse_json_actions(text: str) -> List[Action]:
    stripped = text.strip()
    blocks = re.findall(r"<tool_call>(.*?)(?:</tool_call>|\Z)", text, re.DOTALL)
    blocks += re.findall(r"```(?:json|tool_call)?[ \t]*\n(.*?)```", text, re.DOTALL)
    if stripped.startswith("{") and stripped.endswith("}"):
        blocks.append(stripped)
    actions: List[Action] = []
    for block in blocks:
        for obj in _json_objects(block):
            action = _action_from_json(obj)
            if action is not None:
                actions.append(action)
    return actions


def _action_from_json(obj: Dict[str, Any]) -> Optional[Action]:
    raw = obj.get("name") or obj.get("tool") or obj.get("action")
    if not isinstance(raw, str):
        return None
    name = ALIASES.get(raw, raw)
    if name not in TOOLS:
        return None
    args = next((obj[k] for k in ("arguments", "parameters", "args") if isinstance(obj.get(k), dict)), None)
    if args is None:
        args = {k: v for k, v in obj.items() if k not in {"name", "tool", "action"}}

    def pick(*keys: str) -> str:
        for key in keys:
            if isinstance(args.get(key), str):
                return args[key]
        return ""

    action = Action(name=name)
    for key, value in args.items():
        if isinstance(value, (str, int)):
            action.attrs[key] = str(value)
    if name == "write_file":
        action.body = pick("content", "text", "body")
    elif name == "edit_file":
        search, replace = pick("search", "old_string", "old"), pick("replace", "new_string", "new")
        if search or replace:
            action.edits = [(search, replace)]
        else:
            action.error = "edit_file needs 'search' and 'replace'."
    elif name == "run":
        action.body = pick("command", "cmd")
    else:
        action.body = pick("message", "summary", "question", "note", "text")
    return action
