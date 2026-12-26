"""The tool-using loop that one model runs to complete one task."""

from __future__ import annotations

import json
import re
import threading
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable, List, Optional

from client.engine import prompts
from client.engine.bus import MessageBus
from client.engine.events import UI
from client.engine.llm import Message, check_cancel
from client.engine.pool import ModelPool
from client.engine.protocol import Action, parse_actions
from client.engine.settings import EngineSettings
from client.engine.tools import Toolbox, clip

_OBSERVING = {"read_file", "list_files", "grep", "run", "ask_help", "ask_team"}
_MAX_ACTIONS_PER_TURN = 8


def estimate_tokens(text: str) -> int:
    """Code averages a little over three characters per token."""
    return len(text) * 2 // 7 + 1


def token_total(messages: List[Message]) -> int:
    return sum(estimate_tokens(m["content"]) + 4 for m in messages)


_BIG_BLOCK = re.compile(r"(<(write_file|edit_file)\b[^>]*>).{200,}?(</\2>)", re.DOTALL)


def fit_context(messages: List[Message], budget: int) -> None:
    """Shrink history in place: old bulky text first, then whole old exchanges."""
    if token_total(messages) <= budget:
        return
    for message in messages[2:-2]:
        content = message["content"]
        if len(content) <= 500:
            continue
        if message["role"] == "assistant":
            content = _BIG_BLOCK.sub(r"\1 [content omitted, see the file] \3", content)
        message["content"] = clip(content, 400)
        if token_total(messages) <= budget:
            return
    dropped = False
    while len(messages) > 4 and token_total(messages) > budget:
        del messages[2:4]  # one assistant reply and the results that followed
        dropped = True
    if dropped:
        messages[1]["content"] += "\n\n(Some earlier steps were removed to save space.)"
    for message in (messages[-1], messages[1]):
        excess = token_total(messages) - budget
        if excess > 0:
            keep = max(600, len(message["content"]) - excess * 4)
            message["content"] = clip(message["content"], keep)


@dataclass
class AgentResult:
    ok: bool
    summary: str
    model: str
    changed: List[str] = field(default_factory=list)
    steps: int = 0
    error: str = ""


AskFn = Callable[["Agent", str], str]


class Agent:
    def __init__(
        self,
        model_id: str,
        task_id: str,
        pool: ModelPool,
        toolbox: Toolbox,
        bus: MessageBus,
        settings: EngineSettings,
        ui: Optional[UI] = None,
        cancel: Optional[threading.Event] = None,
        ask_help: Optional[AskFn] = None,
        ask_team: Optional[AskFn] = None,
        role: str = "",
        read_only: bool = False,
        transcript: Optional[Path] = None,
    ) -> None:
        self.model_id = model_id
        self.task_id = task_id
        self.pool = pool
        self.toolbox = toolbox
        self.bus = bus
        self.settings = settings
        self.ui = ui or UI()
        self.cancel = cancel
        self.ask_help = ask_help
        self.ask_team = ask_team
        self.role = role or model_id
        self.read_only = read_only
        self.transcript = transcript
        self.messages: List[Message] = []
        self.changed: List[str] = []
        self.help_used = 0
        self.team_used = 0

    @property
    def name(self) -> str:
        return self.model_id

    def _limits(self) -> tuple[int, int]:
        """(prompt token budget, reply token limit) for the current model."""
        model = self.pool.models.get(self.model_id)
        window = model.context_length if model else self.settings.context_length
        reply = min(self.settings.max_output, window // 3)
        return max(800, window - reply - 300), reply

    def _think(self) -> tuple[str, bool]:
        budget, reply_limit = self._limits()
        fit_context(self.messages, budget)
        used, generation = self.pool.generate_failover(
            self.model_id,
            self.messages,
            max_tokens=reply_limit,
            cancel=self.cancel,
            on_progress=lambda chars: self.ui.progress(self.name, chars),
        )
        self.ui.idle(self.name)
        if used != self.model_id:
            self.ui.warn(f"{self.model_id} is unavailable; {used} is taking over its task.")
            self.model_id = used
        self._log(generation.text)
        return generation.text, generation.truncated

    def _log(self, reply: str) -> None:
        if self.transcript is None:
            return
        self.transcript.parent.mkdir(parents=True, exist_ok=True)
        with self.transcript.open("a", encoding="utf-8") as handle:
            handle.write(
                json.dumps({"model": self.model_id, "seen": self.messages[-1]["content"], "reply": reply}) + "\n"
            )

    def _execute(self, action: Action, results: List[str]) -> bool:
        """Run one action, append what the model should see, and report success."""
        if action.name == "share":
            note = action.text("message", "note")
            if note:
                self.bus.post(self.name, note, "note", task=self.task_id)
            results.append("Shared with the team.")
            return True
        if action.name in {"ask_help", "ask_team"}:
            question = action.text("question", "message")
            handler = self.ask_help if action.name == "ask_help" else self.ask_team
            if handler is None or not question:
                results.append(f"{action.name} is not available here.")
                return False
            if action.name == "ask_help":
                if self.help_used >= self.settings.max_help_requests:
                    results.append("No more help requests for this task. Decide yourself.")
                    return False
                self.help_used += 1
            else:
                if self.team_used >= 1:
                    results.append("The team already voted once for this task.")
                    return False
                self.team_used += 1
            results.append(handler(self, question))
            return True
        outcome = self.toolbox.execute(action)
        self.ui.tool(self.name, outcome.brief, outcome.ok)
        results.append(f"[{action.name}{' ' + action.path if action.path else ''}] "
                       f"{'ok' if outcome.ok else 'ERROR'}: {outcome.output}")
        if outcome.changed and outcome.changed not in self.changed:
            self.changed.append(outcome.changed)
        return outcome.ok

    def _result(self, ok: bool, summary: str, step: int, error: str = "") -> AgentResult:
        return AgentResult(ok, summary.strip(), self.model_id, list(self.changed), step, error)

    def run(self, brief: str) -> AgentResult:
        self.messages = [
            {"role": "system", "content": prompts.agent_system(self.name, self.role, self.read_only)},
            {"role": "user", "content": brief},
        ]
        failures = repeats = 0
        previous = ""
        nudged = False
        step = 0
        for step in range(1, self.settings.max_steps + 1):
            check_cancel(self.cancel)
            updates = self.bus.new_for(self.task_id)
            if updates:
                news = "\n".join(f"- {m.sender}: {m.text}" for m in updates[-12:])
                self.messages[-1]["content"] += f"\n\nTEAM UPDATES:\n{clip(news, 1500)}"
            reply, truncated = self._think()
            self.messages.append({"role": "assistant", "content": reply})
            prose, actions = parse_actions(reply, truncated)

            if not actions:
                if "```" in reply and not self.read_only and not self.changed and not nudged:
                    nudged = True
                    self.messages.append({
                        "role": "user",
                        "content": "You showed code but called no tool, so nothing changed. Use write_file or "
                        "edit_file now. If you only meant to answer, put the full answer inside <done>.",
                    })
                    continue
                if not reply.strip():
                    self.messages.append({"role": "user", "content": "Your reply was empty. Use a tool or <done>."})
                    failures += 1
                    if failures >= 3:
                        return self._result(False, "", step, "the model kept returning nothing")
                    continue
                return self._result(True, reply, step)

            if prose:
                self.ui.thought(self.name, prose)
            results: List[str] = []
            finished: Optional[str] = None
            failed = observed = False
            for action in actions[:_MAX_ACTIONS_PER_TURN]:
                check_cancel(self.cancel)
                if action.name == "done":
                    finished = action.text("summary", "message") or prose or "Done."
                    break
                ok = self._execute(action, results)
                failed = failed or not ok
                observed = observed or action.name in _OBSERVING

            # A report written before seeing results is a guess, so keep going.
            if finished is not None and not failed and not observed:
                return self._result(True, finished, step)
            if finished is not None:
                results.append("You wrote <done> before seeing these results. Check them, then finish.")

            signature = repr([(a.name, a.attrs, a.body, a.edits) for a in actions if a.name != "done"])
            repeats = repeats + 1 if signature == previous else 0
            previous = signature
            failures = failures + 1 if failed else 0
            if repeats >= 3:
                return self._result(False, prose, step, "stuck repeating the same action")
            if (failures >= 2 or repeats >= 1) and self.ask_help and self.help_used < self.settings.max_help_requests:
                # Escalate on the model's behalf; small models rarely ask in time.
                self.help_used += 1
                failures = 0
                problem = clip("\n".join(results), 2000)
                results.append(self.ask_help(self, f"I am stuck. Latest results:\n{problem}\nWhat should I do next?"))

            budget, _ = self._limits()
            observation = clip("\n\n".join(results), budget * 2) or "Nothing was executed."
            self.messages.append({"role": "user", "content": f"{observation}\n\nContinue. Finish with <done>."})
        return self._result(False, "", step, f"step limit ({self.settings.max_steps}) reached")
