"""The interactive multi-agent shell (``agent`` / ``agent chat``)."""

from __future__ import annotations

import os
import shlex
import sys
from pathlib import Path
from typing import Callable, Dict, List, Optional

from client.config import load_config, save_config_value
from client.console import ApprovalBroker, Console, run_interruptible
from client.engine.coordinator import Engine, TurnResult
from client.engine.llm import Cancelled, LLMError
from client.engine.pool import ModelPool, model_size
from client.engine.session import Session
from client.engine.settings import PERMISSION_MODES, TEAM_MODES, EngineSettings, save_extra_models
from client.engine.tools import clip, run_shell
from client.release_discovery import scan_release_models

INIT_PROMPT = (
    "Explore this project (read the README, manifests and main source files) and write AGENTS.md: a short guide "
    "for coding agents covering purpose, layout, how to run and test it, and code conventions. Under 60 lines."
)

HELP = """Type a request and press Enter. The team works on it and shows every step.
  @path/to/file           attach a file          @developer fix this   send to one model
  !command                run a shell command    end a line with \\ to continue it

Sessions    /new  /sessions  /resume <n|id>  /rename <title>  /delete <n|id>  /history  /compact  /export [file]
Models      /models  /models add <id> <url> [model]  /models remove <id>  /discover [owner/repo]
Team        /ask <model> <question>  /council <question>  /team auto|on|off  /tasks  /bus  /stats
Project     /files [dir]  /tree  /read <file>  /diff  /undo  /redo  /verify  /init
Control     /plan  /build  /permissions ask|auto|yolo  /help  /exit"""


def discovery_fn(settings: EngineSettings) -> Callable[[], Dict[str, str]]:
    def _discover() -> Dict[str, str]:
        if not settings.discovery_repo:
            return {}
        token = os.environ.get("PAT_TOKEN") or os.environ.get("GITHUB_TOKEN") or None
        result = scan_release_models(repo=settings.discovery_repo, tag=settings.discovery_tag, token=token)
        return result.worker_url_map()

    return _discover


class Shell:
    def __init__(
        self,
        root: str = ".",
        repo: str = "",
        yolo: bool = False,
        resume: str = "",
        continue_last: bool = False,
        interactive: Optional[bool] = None,
        console: Optional[Console] = None,
        reader: Callable[[str], str] = input,
    ) -> None:
        self.cfg = load_config(project_root=Path(root))
        self.settings = EngineSettings.from_config(self.cfg)
        if repo:
            self.settings.discovery_repo = repo
            save_config_value("engine.discovery_repo", repo)
        if yolo:
            self.settings.permission_mode = "yolo"
        self.interactive = sys.stdin.isatty() if interactive is None else interactive
        self.console = console or Console()
        self.reader = reader
        self.broker = ApprovalBroker(self.console, self.interactive, reader)
        self.pool = ModelPool.from_config(self.cfg, self.settings, discover_fn=discovery_fn(self.settings))
        self.engine = Engine(self.cfg, self.pool, self.settings, self.console, self.broker.ask)
        self.mode = "build"
        if resume or continue_last:
            session = self.engine.store.load(resume) if resume else self.engine.store.latest()
            if session is None:
                raise ValueError(f"No session matches '{resume}'." if resume else "There is no session to continue.")
            self.engine.open_session(session)

    # -- helpers ------------------------------------------------------------

    def out(self, text: str = "") -> None:
        self.console.block(text)

    def background(self, work: Callable):
        return run_interruptible(work, self.console, self.broker, self.engine.cancel)

    def connect(self) -> int:
        """Check every model, picking up new tunnel URLs when some are stale."""

        def _connect() -> None:
            self.pool.refresh()
            if len(self.pool.ready()) < len(self.pool.models) and self.settings.discovery_repo:
                try:
                    if self.pool.discover():
                        self.pool.refresh()
                except Exception as exc:  # offline or rate limited: use what we have
                    self.console.warn(f"Discovery failed: {exc}")

        self.background(_connect)
        return len(self.pool.ready())

    def models_table(self) -> None:
        large = self.pool.large_ids()
        self.out(f"{'ID':12}{'STATUS':18}{'TIER':7}{'MODEL':38}{'CALLS':6}URL")
        for m in self.pool.models.values():
            tier = ("large" if m.id in large else "small") if m.ready else ""
            status = m.status + (" (old API)" if m.legacy and m.ready else "")
            self.out(f"{m.id:12}{status:18.17}{tier:7}{(m.model or '-'):38.37}{m.calls:<6}{m.url or '-'}")
            if not m.ready and m.url and m.detail:
                self.out(f"{'':12}{m.detail}")

    def banner(self) -> None:
        self.out(f"Multi-agent shell · {self.cfg.project_root}")
        ready = self.connect()
        total = len(self.pool.models)
        names = ", ".join(m.id for m in self.pool.ready()) or "none"
        self.out(f"Models ready: {ready}/{total} ({names})")
        if ready == 0:
            self.out("Start the 'Distributed Model Workers' workflow, then /discover <owner/repo>,")
            self.out("or add any Ollama server: /models add local http://127.0.0.1:11434 qwen2.5-coder:7b")
        self.out(f"Session {self.engine.session.id}: {self.engine.session.title} · permissions "
                 f"{self.engine.permissions.mode} · /help for commands")

    def show_result(self, result: TurnResult) -> None:
        self.console.reset()
        self.out("")
        self.out(result.answer)
        if result.changed:
            self.out(f"\nChanged: {', '.join(result.changed)}   (/diff to view, /undo to revert)")

    def submit(self, text: str, model_id: str = "") -> TurnResult:
        result = self.background(lambda: self.engine.run_turn(text, self.mode, model_id))
        self.show_result(result)
        return result

    def close(self) -> None:
        self.console.reset()

    # -- input ----------------------------------------------------------------

    def read_input(self) -> str:
        tag = "plan" if self.mode == "plan" else "agent"
        line = self.reader(f"{tag}> ")
        while line.endswith("\\"):
            line = line[:-1] + "\n" + self.reader("... ")
        return line.strip()

    def handle(self, line: str) -> bool:
        """Process one line of input. Returns ``False`` when the user quits."""
        if not line:
            return True
        try:
            if line.startswith("!"):
                self._shell(line[1:].strip())
            elif line.startswith("/"):
                return self._command(line[1:])
            elif line.startswith("@") and line.split()[0][1:].rstrip(":") in self.pool.models:
                head, _, rest = line.partition(" ")
                if rest.strip():
                    self.submit(rest.strip(), head[1:].rstrip(":"))
                else:
                    self.out(f"Say what {head[1:]} should do.")
            else:
                self.submit(line)
        except (LLMError, ValueError, OSError) as exc:
            self.console.warn(str(exc))
        except (Cancelled, KeyboardInterrupt):
            self.console.warn("Interrupted.")
        return True

    def _shell(self, command: str) -> None:
        if not command:
            return
        code, output = self.background(
            lambda: run_shell(command, self.cfg.project_root, self.cfg.command_timeout_seconds, self.engine.cancel)
        )
        self.out(output.rstrip() or "(no output)")
        if code:
            self.out(f"exit code {code}")

    # -- slash commands ---------------------------------------------------------

    def _command(self, text: str) -> bool:
        name, _, rest = text.partition(" ")
        name, rest = name.lower(), rest.strip()
        if name in {"exit", "quit", "q"}:
            return False
        handler = getattr(self, f"cmd_{name}", None)
        if handler is None:
            self.out(f"Unknown command /{name}. Try /help.")
        else:
            handler(rest)
        return True

    def cmd_help(self, _: str) -> None:
        self.out(HELP)

    def cmd_models(self, rest: str) -> None:
        parts = shlex.split(rest)
        if not parts:
            self.connect()
            self.models_table()
        elif parts[0] == "add" and len(parts) >= 3:
            model_id, url = parts[1], parts[2]
            if not url.startswith(("http://", "https://")):
                raise ValueError("The URL must start with http:// or https://")
            name = parts[3] if len(parts) > 3 else ""
            self.pool.set_url(model_id, url, name)
            self.background(lambda: self.pool.refresh([model_id]))
            extra = [m for m in self.settings.models if m.get("id") != model_id]
            if model_id in self.cfg.workers:
                save_config_value(f"{model_id}_url", url)
            else:
                extra.append({"id": model_id, "url": url, "model": name})
                self.settings.models = extra
                save_extra_models(extra)
            added = self.pool.models[model_id]
            self.out(f"{model_id}: {added.status} {added.detail}")
        elif parts[0] == "remove" and len(parts) == 2:
            if self.pool.models.pop(parts[1], None) is None:
                raise ValueError(f"Unknown model '{parts[1]}'.")
            self.settings.models = [m for m in self.settings.models if m.get("id") != parts[1]]
            save_extra_models(self.settings.models)
            self.out(f"Removed {parts[1]}.")
        else:
            self.out("Usage: /models [add <id> <url> [model] | remove <id>]")

    def cmd_discover(self, rest: str) -> None:
        if rest:
            self.settings.discovery_repo = rest
            save_config_value("engine.discovery_repo", rest)
        if not self.settings.discovery_repo:
            raise ValueError("Usage: /discover owner/repo")
        changed = self.background(self.pool.discover)
        self.out(f"{changed} URL(s) updated from {self.settings.discovery_repo}.")
        self.connect()
        self.models_table()

    def cmd_new(self, _: str) -> None:
        self.engine.open_session(self.engine.store.create())
        self.out(f"New session {self.engine.session.id}.")

    def cmd_sessions(self, _: str) -> None:
        metas = self.engine.store.list()
        if not metas:
            self.out("No saved sessions yet.")
        for number, meta in enumerate(metas[:20], start=1):
            marker = "*" if meta["id"] == self.engine.session.id else " "
            self.out(f"{marker}{number:3}  {meta['id']}  {meta.get('title') or '(empty)'}")

    def _require_session(self, ref: str) -> Session:
        session = self.engine.store.load(ref) if ref else None
        if session is None:
            raise ValueError(f"No single session matches '{ref}'. See /sessions.")
        return session

    def cmd_resume(self, rest: str) -> None:
        session = self._require_session(rest)
        self.engine.open_session(session)
        self.out(f"Resumed {session.id}: {session.title}")
        if session.messages:
            self.out(clip(session.history_text(1500), 1500))

    def cmd_rename(self, rest: str) -> None:
        if not rest:
            raise ValueError("Usage: /rename <title>")
        self.engine.session.meta["title"] = rest[:80]
        self.engine.session.save()
        self.out("Renamed.")

    def cmd_delete(self, rest: str) -> None:
        target = self._require_session(rest)
        self.engine.store.delete(target.id)
        if target.id == self.engine.session.id:
            self.engine.open_session(self.engine.store.create())
        self.out(f"Deleted {target.id}. Project files were not touched.")

    def cmd_history(self, _: str) -> None:
        self.out(self.engine.session.history_text(8000) or "Nothing yet.")

    def cmd_export(self, rest: str) -> None:
        target = Path(rest or f"session-{self.engine.session.id}.md")
        if not target.is_absolute():
            target = self.cfg.project_root / target
        if target.exists():
            raise ValueError(f"{target} already exists.")
        target.write_text(self.engine.session.export_markdown(), encoding="utf-8")
        self.out(f"Saved {target}")

    def cmd_compact(self, _: str) -> None:
        self.out(self.background(self.engine.compact))

    def cmd_files(self, rest: str) -> None:
        prefix = rest.strip("/")
        files = [f for f in self.engine.workspace.list_files() if not prefix or f.startswith(f"{prefix}/")]
        self.out("\n".join(files) or "No files.")
        self.out(f"({len(files)} files)")

    def cmd_tree(self, _: str) -> None:
        workspace = self.engine.workspace
        self.out(workspace.inspector.build_tree(workspace.list_files(), max_lines=300))

    def cmd_read(self, rest: str) -> None:
        self.out(self.engine.workspace.read_text(self.engine.workspace.relative(rest)))

    def cmd_diff(self, _: str) -> None:
        self.out(self.engine.journal.diff() or "No changes to show.")

    def _restore(self, action: str, rest: str) -> None:
        done, conflicts = getattr(self.engine.journal, action)(force=rest == "force")
        if conflicts:
            self.out(f"You edited these since: {', '.join(conflicts)}. Use /{action} force to overwrite.")
        elif done:
            self.out(f"{action.title()} restored: {', '.join(done)}")
        else:
            self.out(f"Nothing to {action}.")

    def cmd_undo(self, rest: str) -> None:
        self._restore("undo", rest)

    def cmd_redo(self, rest: str) -> None:
        self._restore("redo", rest)

    def cmd_verify(self, _: str) -> None:
        outcome = self.background(self.engine.verify)
        if outcome is None:
            self.out("No test command found. Set engine.verify_command to choose one.")
        else:
            self.out(clip(outcome[1].rstrip(), 4000))

    def cmd_init(self, _: str) -> None:
        self.submit(INIT_PROMPT)

    def cmd_plan(self, rest: str) -> None:
        self.mode = "plan"
        self.out("Plan mode: agents read and propose but change nothing. /build to switch back.")
        if rest:
            self.submit(rest)

    def cmd_build(self, rest: str) -> None:
        self.mode = "build"
        self.out("Build mode.")
        if rest:
            self.submit(rest)

    def cmd_mode(self, rest: str) -> None:
        if rest not in {"plan", "build"}:
            raise ValueError("Usage: /mode plan|build")
        self.mode = rest
        self.out(f"{rest.title()} mode.")

    def cmd_team(self, rest: str) -> None:
        if rest:
            if rest not in TEAM_MODES:
                raise ValueError("Usage: /team auto|on|off")
            self.settings.team_mode = rest
        self.out(f"Team mode: {self.settings.team_mode}")

    def cmd_permissions(self, rest: str) -> None:
        if rest:
            if rest not in PERMISSION_MODES:
                raise ValueError("Usage: /permissions ask|auto|yolo")
            self.engine.permissions.mode = rest
            self.engine.permissions.always.clear()
        self.out(f"Permissions: {self.engine.permissions.mode}")

    def cmd_ask(self, rest: str) -> None:
        model_id, _, question = rest.partition(" ")
        if model_id not in self.pool.models or not question.strip():
            raise ValueError(f"Usage: /ask <{'|'.join(self.pool.models)}> <question>")
        reply = self.background(lambda: self.engine.ask_model(model_id, question.strip()))
        self.console.reset()
        self.out(reply)

    def cmd_council(self, rest: str) -> None:
        if not rest:
            raise ValueError("Usage: /council <question>")

        def _work():
            self.engine.ensure_ready()
            context = self.engine.project_brief(2000)
            attached, _ = self.engine.attachments(rest)
            return self.engine.council(rest, f"{context}\n\n{attached}".strip())

        decision = self.background(_work)
        self.console.reset()
        score = ", ".join(f"{k} {v}" for k, v in decision.scores.items())
        self.out(f"\nTeam decision (from {decision.winner}; votes: {score}):\n{decision.answer}")
        self.engine.session.add("user", f"(council) {rest}")
        self.engine.session.add("assistant", decision.answer, model=decision.winner)

    def cmd_tasks(self, _: str) -> None:
        if not self.engine.tasks:
            self.out("The last request ran without a task plan.")
        for t in self.engine.tasks:
            who = t.result.model if t.result else t.role
            self.out(f"{t.id} [{t.status:7}] {who:10} {t.title}")

    def cmd_bus(self, _: str) -> None:
        messages = self.engine.bus.messages[-30:]
        if not messages:
            self.out("No team messages in this run.")
        for m in messages:
            target = "" if m.to == "all" else f" -> {m.to}"
            self.out(f"[{m.kind}] {m.sender}{target}: {clip(m.text, 400)}")

    def cmd_stats(self, _: str) -> None:
        self.out(f"{'MODEL':12}{'SIZE':7}{'CALLS':7}{'FAILED':8}{'IN chars':11}{'OUT chars':11}SECONDS")
        for m in self.pool.models.values():
            size = f"{model_size(m.model):g}b" if model_size(m.model) else "-"
            self.out(f"{m.id:12}{size:7}{m.calls:<7}{m.failures:<8}{m.chars_in:<11}{m.chars_out:<11}{m.seconds:.0f}")


def _setup_readline(shell: Shell) -> Callable[[], None]:
    """History and tab completion where the platform provides readline."""
    try:
        import readline
    except ImportError:  # e.g. Windows
        return lambda: None
    history = shell.cfg.project_root / ".agent" / "history"
    try:
        readline.read_history_file(history)
    except OSError:
        pass
    readline.set_history_length(1000)
    commands = [f"/{n[4:]}" for n in dir(shell) if n.startswith("cmd_")] + ["/exit"]

    def _complete(text: str, state: int) -> Optional[str]:
        if text.startswith("/") and readline.get_begidx() == 0:
            options: List[str] = [c for c in commands if c.startswith(text)]
        elif text.startswith("@"):
            names = list(shell.pool.models) + shell.engine.workspace.list_files()
            options = [f"@{n}" for n in names if f"@{n}".startswith(text)]
        else:
            options = [f for f in shell.engine.workspace.list_files() if f.startswith(text)]
        return options[state] if state < len(options) else None

    readline.set_completer(_complete)
    readline.set_completer_delims(" \t\n")
    readline.parse_and_bind("tab: complete")

    def _save() -> None:
        try:
            history.parent.mkdir(parents=True, exist_ok=True)
            ignore = history.parent / ".gitignore"
            if not ignore.exists():
                ignore.write_text("*\n", encoding="utf-8")
            readline.write_history_file(history)
        except OSError:
            pass

    return _save


def run_repl(shell: Shell) -> None:
    save_history = _setup_readline(shell) if shell.reader is input else (lambda: None)
    try:
        shell.banner()
        while True:
            try:
                line = shell.read_input()
            except EOFError:
                break
            except KeyboardInterrupt:
                shell.out("\n(type /exit to quit)")
                continue
            if not shell.handle(line):
                break
    finally:
        shell.close()
        save_history()
        if shell.engine.session.messages:
            shell.out(f"Resume later with: agent chat --session {shell.engine.session.id}")
