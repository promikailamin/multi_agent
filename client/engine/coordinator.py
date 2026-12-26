"""Turns one user request into coordinated work across the model pool."""

from __future__ import annotations

import json
import re
import shutil
import threading
from concurrent.futures import FIRST_COMPLETED, Future, ThreadPoolExecutor, wait
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Tuple

from client.config import AgentConfig
from client.engine import council, prompts
from client.engine.agent import Agent, AgentResult
from client.engine.bus import MessageBus
from client.engine.events import UI
from client.engine.journal import Journal
from client.engine.llm import Cancelled, LLMError, check_cancel
from client.engine.permissions import AskFn, Permissions
from client.engine.pool import ModelPool
from client.engine.protocol import extract_json
from client.engine.session import Session, SessionStore
from client.engine.settings import EngineSettings
from client.engine.tools import Toolbox, Workspace, clip, outline, run_shell

TASK_ROLES = ("developer", "worker", "debugger", "tester", "reviewer", "architect")
_CODE_SUFFIXES = (
    ".py .js .jsx .ts .tsx .mjs .cjs .go .rs .java .kt .c .cc .cpp .h .hpp .cs .rb .php .sh .swift .vue .svelte"
).split()
_QUESTION_RE = re.compile(
    r"^\s*(?:what|why|how|where|who|which|when|explain|describe|show|list|is|are|does|do|can|could|tell)\b", re.I
)
_MENTION_RE = re.compile(r"(?<![\w@])@([\w./\\-]+)")
MAX_TASKS = 8


@dataclass
class Task:
    id: str
    title: str
    instructions: str
    role: str = "developer"
    files: List[str] = field(default_factory=list)
    depends_on: List[str] = field(default_factory=list)
    hard: bool = False
    status: str = "pending"  # pending | running | done | failed | blocked
    attempts: int = 0
    result: Optional[AgentResult] = None
    note: str = ""


@dataclass
class TurnResult:
    ok: bool
    answer: str
    changed: List[str] = field(default_factory=list)
    tasks: List[Task] = field(default_factory=list)
    cancelled: bool = False


def is_simple(prompt: str) -> bool:
    """Requests one agent can handle, so a planning round would only add delay."""
    words = prompt.split()
    files = set(re.findall(r"\b[\w/-]+\.(?:py|js|ts|go|rs|java|md|yml|yaml|json|toml|sh|c|cpp|h)\b", prompt))
    if len(words) <= 6:
        return True
    if "\n" in prompt.strip() or len(files) > 1:
        return False
    if (_QUESTION_RE.match(prompt) or prompt.rstrip().endswith("?")) and len(words) < 40:
        return True
    return len(words) < 20 and not re.search(r"\b(?:and|also|then|plus)\b|,|;", prompt)


def normalize_plan(data: Dict[str, Any], relative: Any) -> List[Task]:
    """Turn the planner's JSON into an acyclic task list with safe, non-racing files."""
    raw = data.get("tasks")
    if str(data.get("mode", "")).lower() == "solo" or not isinstance(raw, list):
        return []
    tasks: List[Task] = []
    renamed: Dict[str, str] = {}
    for item in raw[:MAX_TASKS]:
        if not isinstance(item, dict):
            continue
        title = str(item.get("title") or item.get("description") or "").strip()
        instructions = str(item.get("instructions") or item.get("description") or title).strip()
        if not instructions:
            continue
        task_id = f"t{len(tasks) + 1}"
        renamed[str(item.get("id") or item.get("task_id") or task_id)] = task_id
        role = str(item.get("role") or item.get("assigned_worker") or "").lower()
        files: List[str] = []
        entries = item.get("files") or item.get("owned_files") or []
        for entry in [entries] if isinstance(entries, str) else entries:
            try:
                rel = relative(str(entry))
            except (OSError, ValueError):
                continue
            if rel != "." and rel not in files:
                files.append(rel)
        depends = item.get("depends_on") or []
        tasks.append(
            Task(
                id=task_id,
                title=title[:100] or instructions[:100],
                instructions=instructions,
                role=role if role in TASK_ROLES else "developer",
                files=files,
                depends_on=[str(d) for d in ([depends] if isinstance(depends, str) else depends)],
                hard=item.get("hard") is True,
            )
        )
    order = {t.id: i for i, t in enumerate(tasks)}
    for task in tasks:
        task.depends_on = [renamed.get(d, d) for d in task.depends_on]
        task.depends_on = [d for d in task.depends_on if d in order and d != task.id]

    def _reaches(start: str, goal: str, seen: set) -> bool:
        if start == goal:
            return True
        seen.add(start)
        return any(_reaches(d, goal, seen) for d in tasks[order[start]].depends_on if d not in seen)

    for task in tasks:  # break cycles
        for dep in list(task.depends_on):
            if _reaches(dep, task.id, set()):
                task.depends_on.remove(dep)
    for i, later in enumerate(tasks):  # shared files force an order
        for earlier in tasks[:i]:
            if set(later.files) & set(earlier.files) and not (
                _reaches(later.id, earlier.id, set()) or _reaches(earlier.id, later.id, set())
            ):
                later.depends_on.append(earlier.id)
    return tasks


class Engine:
    def __init__(
        self,
        cfg: AgentConfig,
        pool: ModelPool,
        settings: Optional[EngineSettings] = None,
        ui: Optional[UI] = None,
        ask: Optional[AskFn] = None,
        session: Optional[Session] = None,
    ) -> None:
        self.cfg = cfg
        self.pool = pool
        self.settings = settings or pool.settings
        self.ui = ui or UI()
        self.cancel = threading.Event()
        pool.on_slow = self._report_slow
        self.permissions = Permissions(
            mode=self.settings.permission_mode,
            ask=ask,
            require_shell_approval=cfg.require_approval_for_shell,
            require_delete_approval=cfg.require_approval_for_delete,
            enforce_allowlist=cfg.enforce_allowlist,
            allowlist=cfg.command_allowlist,
        )
        self.store = SessionStore(cfg.project_root / ".agent")
        self.open_session(session or self.store.create())

    def open_session(self, session: Session) -> None:
        self.session = session
        self.journal = Journal(self.cfg.project_root, session.changes_path)
        self.workspace = Workspace(self.cfg, self.journal, self.permissions, self.cancel)
        self.bus = MessageBus(session.bus_path, self.ui.message)
        self.tasks: List[Task] = []

    def _report_slow(self, model_id: str, seconds: float, chars: int) -> None:
        if self.cancel.is_set():
            return
        waited = f"{seconds / 60:.0f} min" if seconds >= 60 else f"{seconds:.0f}s"
        state = f"{chars} characters so far" if chars else "no text yet"
        self.ui.info(f"Still waiting for {model_id} ({waited}, {state}). The team waits for its reply; Ctrl-C stops.")

    # -- context ------------------------------------------------------------

    def _window_chars(self) -> int:
        ready = self.pool.ready()
        window = min((m.context_length for m in ready), default=self.settings.context_length)
        return window * 3

    def project_brief(self, max_chars: int = 0) -> str:
        max_chars = max_chars or max(1500, self._window_chars() // 6)
        files = self.workspace.list_files()
        kind, _ = self.workspace.inspector.detect_project_type(files)
        parts = [f"PROJECT: {self.cfg.project_root.name} ({kind}, {len(files)} files)"]
        for name in ("AGENTS.md", "README.md"):
            path = self.cfg.project_root / name
            if name in files and path.is_file():
                limit = max_chars // 3 if name == "AGENTS.md" else max_chars // 6
                label = "PROJECT RULES (AGENTS.md)" if name == "AGENTS.md" else "README (start)"
                parts.append(f"{label}:\n{path.read_text(encoding='utf-8', errors='replace')[:limit]}")
        parts.append("FILES:\n" + clip("\n".join(files), max_chars // 2))
        return "\n\n".join(parts)

    def attachments(self, prompt: str) -> Tuple[str, Dict[str, str]]:
        """Inline the files the user referenced with ``@path``."""
        blocks: List[str] = []
        contents: Dict[str, str] = {}
        limit = max(2000, self._window_chars() // 4)
        for mention in _MENTION_RE.findall(prompt):
            try:
                rel = self.workspace.relative(mention.rstrip("."))
                content = self.workspace.read_text(rel)
            except (OSError, ValueError):
                continue
            if rel not in contents:
                contents[rel] = content
                blocks.append(f"ATTACHED {rel}:\n{clip(content, limit)}")
        return "\n\n".join(blocks), contents

    def _file_block(self, toolbox: Toolbox, files: List[str], budget: int) -> str:
        """Preload a task's files so the agent does not spend turns reading them."""
        blocks: List[str] = []
        used = 0
        for rel in files:
            try:
                content = self.workspace.read_text(rel)
            except (OSError, ValueError):
                continue
            if used + len(content) > budget:
                continue  # too big to inline; the agent reads it in parts
            used += len(content)
            toolbox.seen[rel] = toolbox._digest(content)
            blocks.append(f"CURRENT {rel}:\n{content}")
        return "\n\n".join(blocks)

    # -- agents ---------------------------------------------------------------

    def _announce_change(self, agent_id: str, task_id: str, rel: str, names: str) -> None:
        detail = f" (defines: {names})" if names and names not in {"deleted"} else ""
        if names == "deleted":
            detail = " (deleted)"
        elif names.startswith("moved from"):
            detail = f" ({names})"
        self.bus.post(agent_id, f"changed {rel}{detail}", "file", task=task_id)

    def _make_agent(
        self, model_id: str, task_id: str, brief_text: str, role: str = "", read_only: bool = False
    ) -> Agent:
        model = self.pool.models.get(model_id)
        window = model.context_length if model else self.settings.context_length
        toolbox = Toolbox(
            self.workspace,
            task_id=task_id,
            read_only=read_only,
            output_limit=max(2500, window),
        )
        agent = Agent(
            model_id,
            task_id,
            self.pool,
            toolbox,
            self.bus,
            self.settings,
            ui=self.ui,
            cancel=self.cancel,
            ask_help=lambda a, q: self._ask_help(a, brief_text, q),
            ask_team=lambda a, q: self._ask_team(a, brief_text, q),
            role=role or model_id,
            read_only=read_only,
            transcript=self.session.transcript_path(task_id),
        )
        toolbox.on_change = lambda rel, names: self._announce_change(agent.name, task_id, rel, names)
        return agent

    def _ask_help(self, agent: Agent, brief_text: str, question: str) -> str:
        """A teammate consults a larger model (or, failing that, a different one)."""
        large = self.pool.large_ids()
        others = [m for m in self.pool.ready() if m.id != agent.model_id]
        others.sort(key=lambda m: (m.id not in large, m.lock.locked(), m.consecutive_failures, m.calls))
        helper = others[0].id if others else agent.model_id
        self.bus.post(agent.name, question, "question", to=helper, task=agent.task_id)
        recent = "\n\n".join(m["content"] for m in agent.messages[-2:])
        request = [
            {"role": "system", "content": prompts.HELPER},
            {
                "role": "user",
                "content": f"TEAMMATE'S TASK:\n{clip(brief_text, 2500)}\n\nRECENT WORK:\n{clip(recent, 3000)}\n\n"
                f"QUESTION: {clip(question, 1500)}",
            },
        ]
        try:
            helper, reply = self.pool.generate_failover(helper, request, max_tokens=900, cancel=self.cancel)
        except LLMError as exc:
            return f"No teammate could answer ({exc}). Decide yourself."
        self.bus.post(helper, reply.text, "answer", to=agent.name, task=agent.task_id)
        return f"ADVICE from {helper}:\n{clip(reply.text, 2500)}"

    def _ask_team(self, agent: Agent, brief_text: str, question: str) -> str:
        members = [m.id for m in self.pool.ready() if m.id != agent.model_id]
        if not members:
            return "There is no one else to ask. Decide yourself."
        try:
            decision = self.council(question, clip(brief_text, 1500), members=members, sender=agent.name)
        except LLMError as exc:
            return f"The team could not decide ({exc}). Decide yourself."
        return f"TEAM DECISION (proposed by {decision.winner}):\n{clip(decision.answer, 2000)}"

    def council(
        self,
        question: str,
        context: str = "",
        members: Optional[List[str]] = None,
        sender: str = "user",
    ) -> council.Decision:
        """Every ready model proposes an answer, then they vote."""
        lead = self.pool.lead()
        members = members or [m.id for m in self.pool.ready()]
        if not members:
            raise LLMError("No model is ready.")
        members = sorted(members, key=lambda i: (lead is None or i != lead.id, -self.pool.weight(i)))
        self.bus.post(sender, question, "question")
        decision = council.debate(
            self.pool,
            members,
            question,
            context,
            self.cancel,
            on_proposal=lambda who, text: self.bus.post(who, text, "answer", to=sender),
        )
        score = ", ".join(f"{k}={v}" for k, v in sorted(decision.scores.items(), key=lambda kv: -kv[1]))
        self.bus.post(decision.winner, f"team decision ({score}): {clip(decision.answer, 600)}", "decision")
        return decision

    def ask_model(self, model_id: str, question: str) -> str:
        """Talk to one model directly, without tools."""
        history = self.session.history_text(1500)
        attached, _ = self.attachments(question)
        content = "\n\n".join(filter(None, [history, attached, question]))
        messages = [
            {"role": "system", "content": "You are a helpful coding assistant. Be concise and concrete."},
            {"role": "user", "content": content},
        ]
        reply = self.pool.generate(
            model_id,
            messages,
            cancel=self.cancel,
            on_progress=lambda n: self.ui.progress(model_id, n),
        )
        self.ui.idle(model_id)
        self.session.add("user", f"(to {model_id}) {question}")
        self.session.add("assistant", reply.text, model=model_id)
        return reply.text

    def compact(self) -> str:
        lead = self.pool.lead()
        if lead is None or not self.session.messages:
            raise LLMError("Nothing to compact, or no model is ready.")
        messages = [
            {"role": "system", "content": prompts.SUMMARIZER},
            {"role": "user", "content": self.session.history_text(self._window_chars() // 2)},
        ]
        _, reply = self.pool.generate_failover(lead.id, messages, max_tokens=600, cancel=self.cancel)
        self.session.replace_with_summary(reply.text.strip())
        return reply.text.strip()

    # -- planning ------------------------------------------------------------

    def make_plan(self, request: str, context: str) -> List[Task]:
        lead = self.pool.lead()
        if lead is None:
            return []
        messages = [
            {"role": "system", "content": prompts.PLANNER},
            {"role": "user", "content": f"{context}\n\nREQUEST:\n{request}"},
        ]
        self.ui.agent_started(lead.id, lead.model, "planning")
        lead_id, reply = self.pool.generate_failover(
            lead.id,
            messages,
            json_mode=True,
            max_tokens=min(self.settings.max_output, 1600),
            cancel=self.cancel,
            on_progress=lambda n: self.ui.progress(lead.id, n),
        )
        self.ui.idle(lead.id)
        tasks = normalize_plan(extract_json(reply.text) or {}, self.workspace.relative)
        self.ui.agent_finished(lead_id, True, f"{len(tasks)} tasks" if len(tasks) > 1 else "one agent is enough")
        if len(tasks) > 1 and self.settings.plan_vote:
            tasks = self._vote_on_plan(lead_id, request, messages, reply.text, tasks)
        return tasks

    def _vote_on_plan(
        self, lead_id: str, request: str, messages: List[Dict[str, str]], plan_text: str, tasks: List[Task]
    ) -> List[Task]:
        others = [m.id for m in self.pool.ready() if m.id != lead_id]
        large = self.pool.large_ids()
        others.sort(key=lambda i: (i not in large, i != "reviewer"))
        voters = others[:2]
        if len(voters) < 2:
            return tasks
        summary = "\n".join(
            f"{t.id} [{t.role}] {t.title}: {t.instructions} files={t.files} after={t.depends_on}" for t in tasks
        )
        verdict = council.review(
            self.pool,
            voters,
            f"REQUEST:\n{request}\n\nPROPOSED PLAN:\n{clip(summary, 4000)}\n\n"
            "Would this plan fully do the request without tasks conflicting?",
            self.cancel,
        )
        if not verdict.votes:
            return tasks
        self.bus.post("team", f"plan vote: {verdict.tally()}", "vote")
        if verdict.approved:
            return tasks
        feedback = "\n".join(f"- {i}" for i in verdict.issues[:6])
        retry = messages + [
            {"role": "assistant", "content": plan_text},
            {"role": "user", "content": f"Your teammates found problems:\n{feedback}\nReply with the corrected JSON."},
        ]
        try:
            _, reply = self.pool.generate_failover(
                lead_id, retry, json_mode=True, max_tokens=1600, cancel=self.cancel
            )
        except LLMError:
            return tasks
        revised = normalize_plan(extract_json(reply.text) or {}, self.workspace.relative)
        return revised or tasks

    # -- execution -------------------------------------------------------------

    def _task_brief(self, request: str, task: Task, tasks: List[Task], toolbox: Toolbox) -> str:
        plan = "\n".join(f"- {t.id} {t.title} [{', '.join(t.files)}] ({t.status})" for t in tasks)
        parts = [
            f"OVERALL REQUEST:\n{clip(request, 1500)}",
            f"TEAM PLAN:\n{plan}",
            f"YOUR TASK ({task.id}): {task.title}\n{task.instructions}",
        ]
        if task.files:
            parts.append(f"Your files: {', '.join(task.files)}. Do not edit teammates' files.")
        done = {t.id: t for t in tasks if t.status == "done"}
        for dep in task.depends_on:
            result = done[dep].result if dep in done else None
            if result:
                parts.append(f"RESULT OF {dep} (by {result.model}): {clip(result.summary, 600)}")
                for rel in result.changed:
                    try:
                        names = outline(rel, self.workspace.read_text(rel))
                    except (OSError, ValueError):
                        continue
                    if names:
                        parts.append(f"{rel} defines: {names}")
        if task.note:
            parts.append(f"A PREVIOUS ATTEMPT FAILED: {clip(task.note, 800)}")
        budget = self._window_chars() // 4
        preload = list(task.files)
        for dep in task.depends_on:
            if dep in done and done[dep].result:
                preload += [f for f in done[dep].result.changed if f not in preload]
        parts.append(self._file_block(toolbox, preload, budget))
        parts.append(self.project_brief(1500))
        return "\n\n".join(p for p in parts if p)

    def _run_task(self, request: str, task: Task, tasks: List[Task], model_id: str) -> AgentResult:
        agent = self._make_agent(model_id, task.id, f"{task.title}\n{task.instructions}", role=model_id)
        since = self.bus.mark()
        self.bus.start_reader(task.id, since)
        brief_text = self._task_brief(request, task, tasks, agent.toolbox)
        self.ui.agent_started(agent.name, self.pool.models[model_id].model, f"{task.id} {task.title}")
        result = agent.run(brief_text)
        self.ui.agent_finished(agent.name, result.ok, result.summary or result.error)
        return result

    def run_tasks(self, request: str, tasks: List[Task]) -> None:
        """Schedule the task graph; each free model takes the next ready task."""
        claims = self.workspace.claims
        by_id = {t.id: t for t in tasks}
        for task in tasks:
            claims.plan(task.id, task.files)
        running: Dict[Future, Tuple[Task, str]] = {}
        busy: set = set()
        limit = max(1, self.settings.max_agents)
        executor = ThreadPoolExecutor(max_workers=limit)
        try:
            while True:
                check_cancel(self.cancel)
                for task in tasks:
                    if task.status == "pending" and any(
                        by_id[d].status in {"failed", "blocked"} for d in task.depends_on
                    ):
                        task.status, task.note = "blocked", "a task it depends on failed"
                        claims.release(task.id)
                for task in tasks:
                    if len(running) >= limit:
                        break
                    if task.status != "pending" or any(by_id[d].status != "done" for d in task.depends_on):
                        continue
                    if claims.blocked(task.id, task.files, [t.id for t, _ in running.values()]):
                        continue
                    model = self.pool.pick(task.role, hard=task.hard, busy=busy)
                    if model is None:
                        continue
                    busy.add(model.id)
                    task.status = "running"
                    task.attempts += 1
                    running[executor.submit(self._run_task, request, task, tasks, model.id)] = (task, model.id)
                if not running:
                    break
                finished, _ = wait(running, timeout=0.2, return_when=FIRST_COMPLETED)
                for future in finished:
                    task, model_id = running.pop(future)
                    busy.discard(model_id)
                    try:
                        result = future.result()
                    except Cancelled:
                        raise
                    except Exception as exc:  # one broken task must not sink the team
                        result = AgentResult(False, "", model_id, error=str(exc))
                    task.result = result
                    if result.ok:
                        task.status = "done"
                        claims.release(task.id)
                        self.bus.post(
                            result.model, f"finished {task.id} {task.title}: {clip(result.summary, 300)}",
                            "result", task=task.id,
                        )
                    elif task.attempts < 2:
                        # Retry once, escalated to a large model, with the reason.
                        task.status, task.hard = "pending", True
                        task.role = "developer"
                        task.note = result.error or result.summary
                        self.ui.warn(f"{task.id} failed ({task.note}); retrying with a larger model.")
                    else:
                        task.status, task.note = "failed", result.error
                        claims.release(task.id)
            for task in tasks:
                if task.status == "pending":
                    task.status, task.note = "blocked", "no model was available to run it"
        finally:
            # On interrupt, agents notice the flag and stop at their next step.
            executor.shutdown(wait=True, cancel_futures=True)
            for task in tasks:
                claims.release(task.id)

    def _solo(self, request: str, context: str, model_id: str = "", read_only: bool = False) -> AgentResult:
        if not model_id:
            model = self.pool.pick("architect" if read_only else "developer", hard=True) or self.pool.pick()
            if model is None:
                return AgentResult(False, "", "", error="no model is ready")
            model_id = model.id
        agent = self._make_agent(model_id, f"turn{len(self.session.messages)}", request, role=model_id,
                                 read_only=read_only)
        self.bus.start_reader(agent.task_id, self.bus.mark())
        attached, contents = self.attachments(request)
        for rel, content in contents.items():
            agent.toolbox.seen[rel] = agent.toolbox._digest(content)
        brief_text = "\n\n".join(filter(None, [context, attached, f"REQUEST:\n{request}"]))
        self.ui.agent_started(agent.name, self.pool.models[model_id].model, "planning" if read_only else "working")
        try:
            result = agent.run(brief_text)
        finally:
            self.workspace.claims.release(agent.task_id)
        self.ui.agent_finished(agent.name, result.ok, "" if result.ok else result.error)
        return result

    # -- verification and review ----------------------------------------------

    def detect_test_command(self) -> str:
        if self.settings.verify_command:
            return self.settings.verify_command
        files = self.workspace.list_files()
        root = self.cfg.project_root
        python = "python" if shutil.which("python") else "python3"
        has_py_tests = any(
            f.endswith(".py") and (f.rsplit("/", 1)[-1].startswith("test_") or f.endswith("_test.py")) for f in files
        )
        if has_py_tests:
            return f"{python} -m pytest -q"
        if "package.json" in files:
            try:
                script = json.loads((root / "package.json").read_text(encoding="utf-8"))["scripts"]["test"]
            except (OSError, ValueError, KeyError, TypeError):
                script = ""
            if script and "no test specified" not in script:
                return "npm test --silent"
        if "go.mod" in files:
            return "go test ./..."
        if "Cargo.toml" in files:
            return "cargo test"
        return ""

    def verify(self) -> Optional[Tuple[bool, str, str]]:
        """Run the tests. ``None`` means there was nothing that could be run."""
        command = self.detect_test_command()
        if not command:
            return None
        allowed, reason = self.permissions.check("shell", command)
        if not allowed:
            self.ui.warn(f"Tests not run: {reason}")
            return None
        self.ui.info(f"Verifying: {command}")
        with self.workspace.shell_lock:
            code, output = run_shell(command, self.cfg.project_root, self.cfg.command_timeout_seconds, self.cancel)
        missing = code == 127 or "No module named pytest" in output
        if missing or (code == 5 and "pytest" in command):
            self.ui.warn(f"Tests could not be run ({'tool not installed' if missing else 'no tests collected'}).")
            return None
        self.ui.tool("verify", f"`{command}` -> exit {code}", code == 0)
        return code == 0, output, command

    def _fix(self, request: str, problem: str, role: str, label: str, hard: bool = True) -> None:
        model = self.pool.pick(role, hard=hard) or self.pool.pick()
        if model is None:
            return
        changed = self.journal.changed_now()
        agent = self._make_agent(model.id, label, f"Fix after: {request}\n{problem}", role=role)
        self.bus.start_reader(label, self.bus.mark())
        files = self._file_block(agent.toolbox, changed, self._window_chars() // 3)
        brief_text = "\n\n".join(filter(None, [
            f"ORIGINAL REQUEST:\n{clip(request, 1200)}",
            f"PROBLEM TO FIX:\n{clip(problem, 3000)}",
            f"Files the team changed: {', '.join(changed)}",
            files,
            "Fix the cause with small edits. If the problem is unrelated to the team's changes, say so in done.",
        ]))
        self.ui.agent_started(agent.name, model.model, f"fixing ({label})")
        try:
            result = agent.run(brief_text)
        finally:
            self.workspace.claims.release(label)
        self.ui.agent_finished(agent.name, result.ok, result.summary or result.error)

    def verify_and_review(self, request: str) -> Tuple[bool, List[str]]:
        """Test the changes, let the team vote on the diff, and fix what they find."""
        notes: List[str] = []
        changed = self.journal.changed_now()
        is_code = any(c.endswith(tuple(_CODE_SUFFIXES)) for c in changed)
        outcome = self.verify() if (self.settings.verify and is_code) else None
        rounds = 0
        while outcome is not None and not outcome[0] and rounds < self.settings.max_fix_rounds:
            rounds += 1
            # The debugging specialist tries first; a large model takes any second round.
            self._fix(
                request,
                f"`{outcome[2]}` failed:\n{clip(outcome[1], 2500)}",
                "debugger",
                f"fix{rounds}",
                hard=rounds > 1,
            )
            outcome = self.verify()

        # A vote costs several CPU generations, so it is reserved for code changes.
        is_code = any(c.endswith(tuple(_CODE_SUFFIXES)) for c in self.journal.changed_now())
        if self.settings.review_vote and is_code and len(self.pool.ready()) >= 2:
            large = self.pool.large_ids()
            voters = [m.id for m in self.pool.ready() if m.id in {"reviewer", "tester", "architect"}]
            if len(voters) < 2:
                voters = [m.id for m in self.pool.ready()]
            voters = sorted(voters, key=lambda i: (i not in large, i != "reviewer"))[:3]
            diff = clip(self.journal.diff(), max(3000, self._window_chars() // 3))
            tests = "not run" if outcome is None else ("PASSED" if outcome[0] else "FAILED")
            self.ui.info(f"Team review by {', '.join(voters)}")
            verdict = council.review(
                self.pool,
                voters,
                f"REQUEST:\n{clip(request, 1200)}\n\nTESTS: {tests}\n\nDIFF:\n{diff}",
                self.cancel,
            )
            if verdict.votes:
                self.bus.post("team", f"review vote: {verdict.tally()}", "vote")
                if verdict.approved:
                    notes.append(f"Review: approved ({verdict.tally()})")
                else:
                    issues = "\n".join(f"- {i}" for i in verdict.issues[:6])
                    self.bus.post("team", f"review found:\n{issues}", "decision")
                    self._fix(request, f"The reviewers found:\n{issues}", "developer", "review-fix")
                    if self.settings.verify:
                        outcome = self.verify()
                    notes.append(f"Review asked for changes ({verdict.tally()}); they were addressed once:\n{issues}")

        passed = True
        if outcome is not None:
            passed = outcome[0]
            notes.insert(0, f"Tests ({outcome[2]}): {'passed' if passed else 'FAILING'}")
        return passed, notes

    # -- one turn ---------------------------------------------------------------

    def ensure_ready(self) -> bool:
        if not self.pool.ready():
            self.pool.refresh()
        if not self.pool.ready():
            try:
                if self.pool.discover():
                    self.pool.refresh()
            except Exception as exc:  # discovery is best effort
                self.ui.warn(f"Discovery failed: {exc}")
        return bool(self.pool.ready())

    def run_turn(self, request: str, mode: str = "build", model_id: str = "") -> TurnResult:
        self.cancel.clear()
        self.tasks = []
        if not self.ensure_ready():
            return TurnResult(False, "No model is reachable. Use /models to check, or /discover owner/repo.")
        if model_id and not self.pool.models.get(model_id, None):
            return TurnResult(False, f"Unknown model '{model_id}'.")

        read_only = mode == "plan"
        history = self.session.history_text(max(1200, self._window_chars() // 10))
        self.session.add("user", request)
        self.journal.begin(request)
        answer, ok, cancelled = "", False, False
        try:
            context = self.project_brief()
            if history:
                context += f"\n\nCONVERSATION SO FAR:\n{history}"
            team = (
                not read_only
                and not model_id
                and len(self.pool.ready()) > 1
                and (self.settings.team_mode == "on" or (self.settings.team_mode == "auto" and not is_simple(request)))
            )
            if team:
                self.tasks = self.make_plan(request, context)
            if len(self.tasks) > 1:
                self.ui.plan(self.tasks)
                self.run_tasks(request, self.tasks)
                ok = all(t.status == "done" for t in self.tasks)
                lines = []
                for t in self.tasks:
                    who = t.result.model if t.result else "-"
                    detail = (t.result.summary if t.result and t.status == "done" else t.note) or ""
                    lines.append(f"- {t.title} [{t.status}, {who}]: {detail}")
                answer = "\n".join(lines)
            else:
                if self.tasks:
                    request_text = f"{request}\n\nSuggested approach: {self.tasks[0].instructions}"
                else:
                    request_text = request
                result = self._solo(request_text, context, model_id, read_only)
                ok = result.ok
                answer = result.summary or f"The agent could not finish: {result.error}"
            if not read_only and self.journal.changed_now():
                passed, notes = self.verify_and_review(request)
                ok = ok and passed
                if notes:
                    answer += "\n\n" + "\n".join(notes)
        except (Cancelled, KeyboardInterrupt):
            cancelled, ok = True, False
            answer = "Interrupted. Changes made so far are kept; /undo reverts them."
        except LLMError as exc:
            ok = False
            answer = f"Model error: {exc}"
        finally:
            changed = self.journal.commit()
        self.session.add("assistant", answer + (f"\n[changed: {', '.join(changed)}]" if changed else ""))
        return TurnResult(ok, answer, changed, list(self.tasks), cancelled)
