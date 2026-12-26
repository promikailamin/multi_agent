"""Terminal rendering, approvals, the interactive shell and its CLI commands."""

from __future__ import annotations

import io
import threading
import time
from unittest.mock import patch

from click.testing import CliRunner
from engine_support import ProjectCase, scripted_team

from client.cli import main
from client.console import ApprovalBroker, Console, run_interruptible
from client.engine.bus import TeamMessage
from client.engine.coordinator import Task
from client.engine.llm import Cancelled, LLMError
from client.engine.pool import ModelPool
from client.repl import Shell, discovery_fn, run_repl


class Terminal(io.StringIO):
    def isatty(self):
        return True


def test_console_renders_events(monkeypatch):
    monkeypatch.setenv("TERM", "xterm")
    monkeypatch.delenv("NO_COLOR", raising=False)
    stream = Terminal()
    console = Console(stream)
    console.render_status()
    console.agent_started("worker", "m", "title")
    console.progress("worker", 0)
    console.render_status()
    console.progress("worker", 12)
    console.render_status()
    assert "12 chars" in stream.getvalue()
    console.idle("worker")
    console.idle("nobody")
    console.info("info \x1b]0;evil\x07")
    console.warn("careful")
    console.thought("worker", "x" * 400)
    console.tool("worker", "read a", True)
    console.tool("worker", "write b", False)
    console.plan([Task("t1", "title", "i", files=["f"], depends_on=["t0"])])
    for kind, to in (
        ("question", "all"), ("answer", "dev"), ("answer", "all"), ("vote", "all"), ("decision", "all"),
        ("note", "all"), ("file", "all"),
    ):
        console.message(TeamMessage("architect", f"{kind} text", kind=kind, to=to))
    console.agent_finished("worker", False, "bad")
    console.render_status()
    console.reset()
    output = stream.getvalue()
    assert "\x1b]0;" not in output and "..." in output
    for text in ("careful", "asks", "replies to", "proposes", "decides", "shares", "after", "t0"):
        assert text in output
    assert "file text" not in output


def test_console_without_a_terminal_is_plain():
    stream = io.StringIO()
    console = Console(stream)
    console.agent_started("worker", "m", "t")
    console.render_status()
    console.tool("worker", "ok", True)
    assert "\x1b" not in stream.getvalue()


def test_broker_answers_on_the_main_thread():
    stream = io.StringIO()
    asked = []
    broker = ApprovalBroker(Console(stream), True, lambda prompt: asked.append(prompt) or "y")
    assert broker.ask("Allow?", "\n".join(str(i) for i in range(70))) == "y"
    assert "10 more lines" in stream.getvalue()

    answers = []
    thread = threading.Thread(target=lambda: answers.append(broker.ask("From worker?")))
    thread.start()
    while not answers:
        broker.pump()
        time.sleep(0.01)
    thread.join()
    assert answers == ["y"]

    def eof(_):
        raise EOFError

    assert ApprovalBroker(Console(stream), True, eof).ask("?") == "n"
    assert ApprovalBroker(Console(stream), False).ask("?") == "n"

    waiting = threading.Thread(target=lambda: answers.append(broker.ask("Never shown")))
    waiting.start()
    while broker._requests.empty():
        time.sleep(0.01)
    broker.deny_all()
    waiting.join(2)
    assert answers[-1] == "n"


def test_interruptible_work():
    console = Console(io.StringIO())
    broker = ApprovalBroker(console, False)
    assert run_interruptible(lambda: 5, console, broker, threading.Event()) == 5

    def fail():
        raise LLMError("x")

    try:
        run_interruptible(fail, console, broker, threading.Event())
    except LLMError:
        pass
    else:
        raise AssertionError("error was swallowed")

    cancel = threading.Event()
    interrupts = [KeyboardInterrupt()]

    def pump():
        if interrupts:
            raise interrupts.pop()

    broker.pump = pump
    assert run_interruptible(lambda: cancel.wait(5), console, broker, cancel) is True

    def always():
        raise KeyboardInterrupt

    broker.pump = always
    try:
        run_interruptible(lambda: time.sleep(0.5), console, broker, threading.Event())
    except KeyboardInterrupt:
        pass
    else:
        raise AssertionError("second Ctrl-C must give up")


def fake_probe(model, context):
    model.status = "ready" if model.url else "unconfigured"


class ShellCase(ProjectCase):
    brain = staticmethod(scripted_team())

    def setUp(self):
        super().setUp()
        from engine_support import Scripted

        for patcher in (
            patch("client.engine.pool.probe", fake_probe),
            patch.object(ModelPool, "_backend_for", lambda pool, m: Scripted(m.id, self.brain)),
        ):
            patcher.start()
            self.addCleanup(patcher.stop)
        import os

        for name in ("ARCHITECT", "DEVELOPER", "WORKER"):
            os.environ[f"{name}_URL"] = f"http://{name.lower()}.test"
        self.answers = []

    def shell(self, **kwargs):
        self.stream = io.StringIO()
        kwargs.setdefault("interactive", True)
        shell = Shell(root=str(self.root), console=Console(self.stream), reader=self.reader, **kwargs)
        shell.connect()
        return shell

    def reader(self, prompt):
        value = self.answers.pop(0) if self.answers else EOFError()
        if isinstance(value, BaseException):
            raise value
        return value

    def say(self, shell, line):
        start = len(self.stream.getvalue())
        self.assertTrue(shell.handle(line))
        return self.stream.getvalue()[start:]


class ShellTests(ShellCase):
    def test_project_commands(self):
        self.write("src/a.py", "x = 1\n")
        shell = self.shell()
        self.assertEqual("", self.say(shell, ""))
        self.assertIn("/council", self.say(shell, "/help"))
        self.assertIn("src/a.py", self.say(shell, "/files src"))
        self.assertIn("a.py", self.say(shell, "/tree"))
        self.assertIn("x = 1", self.say(shell, "/read src/a.py"))
        self.assertIn("inside the project", self.say(shell, "/read /etc/passwd"))
        self.assertIn("No changes", self.say(shell, "/diff"))
        self.assertIn("Nothing to undo", self.say(shell, "/undo"))
        self.assertIn("Nothing to redo", self.say(shell, "/redo"))
        self.assertIn("hi", self.say(shell, "!echo hi"))
        self.assertIn("exit code 2", self.say(shell, "!exit 2"))
        self.assertEqual("", self.say(shell, "!"))
        self.assertIn("No test command", self.say(shell, "/verify"))
        self.write("src/test_a.py", "def test_a():\n    pass\n")
        shell.settings.verify_command = "echo verified"
        self.assertIn("verified", self.say(shell, "/verify"))
        self.assertIn("Unknown command", self.say(shell, "/nope"))
        self.assertFalse(shell.handle("/quit"))

    def test_modes_and_permissions(self):
        shell = self.shell()
        self.assertIn("Plan mode", self.say(shell, "/plan"))
        self.assertIn("Build mode", self.say(shell, "/build"))
        self.say(shell, "/plan look around")
        self.say(shell, "/build say hello")
        self.assertIn("Plan mode", self.say(shell, "/mode plan"))
        self.assertIn("Usage", self.say(shell, "/mode x"))
        self.assertIn("on", self.say(shell, "/team on"))
        self.assertIn("Usage", self.say(shell, "/team x"))
        self.assertIn("ask", self.say(shell, "/permissions ask"))
        self.assertIn("Usage", self.say(shell, "/permissions x"))
        self.assertIn("ask", self.say(shell, "/permissions"))

    def test_requests_sessions_and_team_commands(self):
        shell = self.shell()
        self.assertIn("No saved sessions", self.say(shell, "/sessions"))
        self.assertIn("No team messages", self.say(shell, "/bus"))
        self.assertIn("without a task plan", self.say(shell, "/tasks"))
        self.assertIn("Nothing yet", self.say(shell, "/history"))
        self.assertIn("Nothing to do", self.say(shell, "build it"))
        self.assertIn("Nothing to do", self.say(shell, "@worker hello"))
        self.assertIn("Say what", self.say(shell, "@worker"))
        self.say(shell, "@unknown.txt describe")
        self.say(shell, "/init")
        self.assertIn("Usage", self.say(shell, "/ask nobody q"))
        self.assertIn("Nothing to do", self.say(shell, "/ask worker what now"))
        self.assertIn("Usage", self.say(shell, "/council"))
        self.assertIn("Team decision", self.say(shell, "/council which database?"))
        self.assertIn("[decision]", self.say(shell, "/bus"))
        self.assertIn("architect", self.say(shell, "/stats"))
        shell.engine.tasks = [Task("t1", "title", "i")]
        self.assertIn("t1", self.say(shell, "/tasks"))
        self.assertIn("Summary: built the thing.", self.say(shell, "/compact"))

        first = shell.engine.session.id
        self.assertIn("Renamed", self.say(shell, "/rename My work"))
        self.assertIn("Usage", self.say(shell, "/rename"))
        self.assertIn("New session", self.say(shell, "/new"))
        self.assertIn("My work", self.say(shell, "/sessions"))
        self.assertIn("Resumed", self.say(shell, f"/resume {first}"))
        self.assertIn("No single session", self.say(shell, "/resume zzz"))
        self.assertIn("Saved", self.say(shell, "/export out.md"))
        self.assertIn("already exists", self.say(shell, "/export out.md"))
        self.assertIn("Deleted", self.say(shell, f"/delete {first}"))
        self.assertNotEqual(first, shell.engine.session.id)

    def test_resume_on_start(self):
        with self.assertRaises(ValueError):
            self.shell(continue_last=True)
        with self.assertRaises(ValueError):
            self.shell(resume="zzz")
        shell = self.shell()
        shell.handle("remember me")
        again = self.shell(continue_last=True)
        self.assertEqual(shell.engine.session.id, again.engine.session.id)

    def test_changes_are_shown_and_can_be_undone(self):
        self.brain = scripted_team(
            scripts={"REQUEST:": ['<write_file path="n.txt">\nn\n</write_file>', "<done>made</done>"]}
        )
        shell = self.shell()
        self.assertIn("Changed: n.txt", self.say(shell, "make n"))
        self.assertIn("+n", self.say(shell, "/diff"))
        self.write("n.txt", "mine\n")
        self.assertIn("/undo force", self.say(shell, "/undo"))
        self.assertIn("Undo restored", self.say(shell, "/undo force"))
        self.assertIn("Redo restored", self.say(shell, "/redo"))

    def test_model_management(self):
        shell = self.shell(repo="me/repo", yolo=True)
        self.assertEqual("yolo", shell.engine.permissions.mode)
        with patch.object(ModelPool, "discover", return_value=0):
            table = self.say(shell, "/models")
        self.assertIn("unconfigured", table)
        self.assertIn("ready", self.say(shell, "/models add local http://l.test m:3b"))
        self.assertIn("local", self.config_path.read_text())
        self.say(shell, "/models add worker http://w2.test")
        self.assertIn("w2.test", self.config_path.read_text())
        self.assertIn("http://", self.say(shell, "/models add x ftp://no"))
        self.assertIn("Removed", self.say(shell, "/models remove local"))
        self.assertIn("Unknown model", self.say(shell, "/models remove local"))
        self.assertIn("Usage", self.say(shell, "/models bogus"))
        with patch.object(ModelPool, "discover", return_value=2):
            self.assertIn("2 URL(s)", self.say(shell, "/discover other/repo"))
        shell.settings.discovery_repo = ""
        self.assertIn("Usage", self.say(shell, "/discover"))

    def test_discovery_failure_is_only_a_warning(self):
        shell = self.shell(repo="me/repo")
        with patch.object(ModelPool, "discover", side_effect=OSError("offline")):
            shell.connect()
        self.assertIn("Discovery failed", self.stream.getvalue())

    def test_errors_and_interrupts_do_not_end_the_shell(self):
        shell = self.shell()
        with patch.object(Shell, "submit", side_effect=Cancelled()):
            self.assertIn("Interrupted", self.say(shell, "go"))
        self.assertIn("No closing quotation", self.say(shell, '/models add "x'))

    def test_repl_loop(self):
        self.answers = ["first line \\", "second line", KeyboardInterrupt(), "/exit"]
        shell = self.shell()
        run_repl(shell)
        output = self.stream.getvalue()
        self.assertIn("Models ready: 3/6", output)
        self.assertIn("type /exit", output)
        self.assertIn("Resume later", output)
        self.assertEqual("first line \nsecond line", shell.engine.session.messages[0]["content"])

    def test_banner_without_models(self):
        import os

        for name in ("ARCHITECT", "DEVELOPER", "WORKER"):
            del os.environ[f"{name}_URL"]
        shell = self.shell()
        run_repl(shell)
        self.assertIn("/models add local", self.stream.getvalue())

    def test_readline_completion(self):
        import sys
        import types

        from client import repl

        self.write("a.py", "")
        fake = types.SimpleNamespace(begidx=0, completer=None)
        fake.read_history_file = lambda p: (_ for _ in ()).throw(OSError())
        fake.set_history_length = lambda n: None
        fake.set_completer = lambda fn: setattr(fake, "completer", fn)
        fake.set_completer_delims = lambda s: None
        fake.parse_and_bind = lambda s: None
        fake.get_begidx = lambda: fake.begidx
        fake.write_history_file = lambda p: None
        with patch.dict(sys.modules, {"readline": fake}):
            save = repl._setup_readline(self.shell())
        self.assertEqual("/exit", fake.completer("/exi", 0))
        self.assertEqual("@architect", fake.completer("@arch", 0))
        self.assertEqual("a.py", fake.completer("a", 0))
        self.assertIsNone(fake.completer("zzz", 0))
        save()
        self.assertEqual("*\n", self.read(".agent/.gitignore"))
        with patch.dict(sys.modules, {"readline": None}):
            repl._setup_readline(self.shell())()


class CliTests(ShellCase):
    def invoke(self, *args, **kwargs):
        return CliRunner().invoke(main, [*args], **kwargs)

    def test_exec_models_sessions_and_chat(self):
        root = ["--root", str(self.root)]
        done = self.invoke("exec", "say hello", *root)
        self.assertEqual(0, done.exit_code, done.output)
        self.assertIn("Nothing to do", done.output)
        self.assertEqual(0, self.invoke("exec", "plan", "--plan", "-c", *root).exit_code)
        self.assertIn("architect", self.invoke("models", *root).output)
        self.assertIn("say hello", self.invoke("sessions", *root).output)
        chat = self.invoke("chat", *root, input="/exit\n")
        self.assertEqual(0, chat.exit_code, chat.output)
        missing = self.invoke("chat", "--session", "zzz", *root)
        self.assertIn("No session matches", missing.output)

    def test_bare_command_opens_chat(self):
        with patch("client.repl.run_repl") as repl_loop, patch("client.repl.Shell") as shell:
            self.assertEqual(0, self.invoke().exit_code)
        repl_loop.assert_called_once_with(shell.return_value)

    def test_exec_reports_failure(self):
        self.brain = lambda *a: LLMError("dead")
        result = self.invoke("exec", "hi", "--root", str(self.root))
        self.assertEqual(1, result.exit_code)


class DiscoveryTests(ProjectCase):
    def test_discovery_uses_the_release(self):
        from client.engine.settings import EngineSettings

        self.assertEqual({}, discovery_fn(EngineSettings())())
        with patch("client.repl.scan_release_models") as scan:
            scan.return_value.worker_url_map.return_value = {"architect": "http://a"}
            found = discovery_fn(EngineSettings(discovery_repo="o/r"))()
        self.assertEqual({"architect": "http://a"}, found)
