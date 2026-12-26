"""The agent loop, group decisions and the coordinator, driven by scripted models."""

from __future__ import annotations

import json
import sys
import time
from unittest.mock import patch

from engine_support import ProjectCase, Recorder, make_pool, scripted_team

from client.engine import council
from client.engine.agent import Agent, fit_context, token_total
from client.engine.bus import MessageBus
from client.engine.coordinator import Engine, Task, is_simple, normalize_plan
from client.engine.journal import Journal
from client.engine.llm import Cancelled, LLMError
from client.engine.permissions import Permissions
from client.engine.settings import EngineSettings
from client.engine.tools import Toolbox, Workspace

REQUEST = "Please build the calculator module and also write its documentation and tests."
CALC = '<write_file path="calc.py">\ndef add(a, b):\n    return a + b\n</write_file>'
PLAN = {
    "mode": "team",
    "tasks": [
        {"id": "a", "title": "code", "role": "developer", "files": ["calc.py"], "instructions": "write calc"},
        {"id": "b", "title": "docs", "role": "worker", "files": ["README.md"], "instructions": "docs"},
        {"id": "c", "title": "notes", "role": "tester", "files": "notes.txt", "depends_on": "a", "instructions": "n"},
    ],
}
SCRIPTS = {
    "YOUR TASK (t1)": [CALC, "<share>calc has add</share>\n<done>made calc</done>"],
    "YOUR TASK (t2)": ['<write_file path="README.md">\n# Calc\n</write_file>', "<done>documented</done>"],
    "YOUR TASK (t3)": ['<write_file path="notes.txt">\nok\n</write_file>', "<done>noted</done>"],
}


class AgentTests(ProjectCase):
    def make_agent(self, replies, settings=None, **kwargs):
        settings = settings or EngineSettings()
        queue = list(replies)
        pool = make_pool(lambda *a: queue.pop(0) if len(queue) > 1 else queue[0], settings=settings)
        journal = Journal(self.root, self.root / ".agent" / "c.json")
        box = Toolbox(Workspace(self.config(), journal, Permissions("yolo")))
        return Agent("worker", "t1", pool, box, MessageBus(), settings, **kwargs)

    def test_plain_answer_and_nudge_for_unused_code(self):
        self.assertEqual("Just text.", self.make_agent(["Just text."]).run("q").summary)
        agent = self.make_agent(["```py\nx\n```", "```py\nx\n```"])
        self.assertTrue(agent.run("q").ok)
        self.assertIn("called no tool", agent.messages[-2]["content"])

    def test_empty_replies_fail(self):
        result = self.make_agent(["  "]).run("q")
        self.assertFalse(result.ok)
        self.assertIn("nothing", result.error)

    def test_done_waits_for_results_and_logs_transcript(self):
        self.write("a.txt", "hello\n")
        log = self.root / "log.jsonl"
        agent = self.make_agent(
            ['<read_file path="a.txt"/>\n<done>guess</done>', "<done>real</done>"], transcript=log
        )
        result = agent.run("q")
        self.assertEqual(("real", 2), (result.summary, result.steps))
        self.assertEqual(2, len(log.read_text().splitlines()))

    def test_teammate_updates_reach_the_agent(self):
        agent = self.make_agent(['<run>echo 1</run>', "<done>ok</done>"])
        agent.bus.start_reader("t1", 0)
        agent.bus.post("other", "use port 80", "note", task="t2")
        agent.run("brief")
        self.assertIn("TEAM UPDATES", agent.messages[1]["content"])

    def test_repeating_agent_gets_help_then_gives_up(self):
        asked = []
        agent = self.make_agent(['<run>echo same</run>'], ask_help=lambda a, q: asked.append(q) or "ADVICE: stop")
        result = agent.run("q")
        self.assertFalse(result.ok)
        self.assertIn("repeating", result.error)
        self.assertTrue(asked)

    def test_step_limit(self):
        count = iter(range(100))
        agent = self.make_agent([""], settings=EngineSettings(max_steps=2))
        agent.pool.models["worker"].backend.brain = lambda *a: f"<run>echo {next(count)}</run>"
        self.assertIn("step limit", agent.run("q").error)

    def test_help_and_team_requests_are_limited(self):
        ask = "<ask_help>how?</ask_help><ask_team>which?</ask_team>"
        agent = self.make_agent(
            [ask, ask + "<share>n</share>", "<done>ok</done>"],
            settings=EngineSettings(max_help_requests=1),
            ask_help=lambda a, q: "advice",
            ask_team=lambda a, q: "decision",
        )
        agent.run("q")
        history = "\n".join(m["content"] for m in agent.messages)
        for text in ("advice", "decision", "No more help", "already voted"):
            self.assertIn(text, history)
        alone = self.make_agent(["<ask_help>x</ask_help>", "<done>ok</done>"])
        alone.run("q")
        self.assertIn("not available", alone.messages[-2]["content"])


def test_fit_context_shrinks_history():
    block = '<write_file path="a">' + "x" * 3000 + "</write_file>"
    messages = [{"role": "system", "content": "s"}, {"role": "user", "content": "brief"}]
    for _ in range(4):
        messages += [{"role": "assistant", "content": block}, {"role": "user", "content": "r" * 3000}]
    fit_context(messages, 100_000)
    assert len(messages) == 10
    fit_context(messages, 2500)
    assert token_total(messages) <= 2500
    assert "content omitted" in messages[2]["content"]
    fit_context(messages, 400)
    assert len(messages) == 4
    assert "removed to save space" in messages[1]["content"]


def test_review_weighs_large_models_and_ignores_empty_objections():
    votes = {
        "architect": '{"verdict": "revise", "issues": ["bug"]}',
        "reviewer": '{"verdict": "approve"}',
        "tester": '{"verdict": "revise"}',
        "worker": "no idea",
    }
    pool = make_pool(lambda model_id, *a: votes.get(model_id, LLMError("down")))
    verdict = council.review(pool, ["architect", "reviewer", "tester", "worker", "debugger"], "diff")
    assert not verdict.approved and verdict.issues == ["bug"] and len(verdict.votes) == 2
    assert "architect x2: revise" in verdict.tally()
    assert council.review(pool, ["worker"], "x").approved
    assert council.review(pool, [], "x").approved
    assert council.parse_vote('{"vote": "no", "reason": "because"}') == (False, ["because"])


def test_debate_picks_the_most_voted_proposal():
    heard = []

    def brain(model_id, messages, json_mode):
        if json_mode:
            return json.dumps({"best": "B" if model_id != "developer" else "A"})
        return f"{model_id} idea"

    pool = make_pool(brain)
    decision = council.debate(
        pool, ["architect", "developer", "worker"], "q", on_proposal=lambda who, text: heard.append(who)
    )
    assert decision.winner == "developer" and len(heard) == 3
    silent = make_pool(lambda *a: LLMError("x"))
    try:
        council.debate(silent, ["worker"], "q")
    except LLMError:
        pass
    else:
        raise AssertionError("expected an error")


def test_simple_requests_skip_planning():
    assert is_simple("fix the typo")
    assert is_simple("what does the orchestrator do when a worker fails?")
    assert is_simple("rename the helper function inside the main module to something clearer")
    assert not is_simple("edit a.py and b.py so that they both use the new logger")
    assert not is_simple("add logging to the server and then write tests for every endpoint")
    assert not is_simple("do this thing for me please\nand that other one too")


def test_plans_are_made_safe():
    def relative(path):
        if path.startswith("/"):
            raise ValueError("outside")
        return path

    tasks = normalize_plan(
        {
            "tasks": [
                {"id": "x", "instructions": "1", "files": ["f", "/etc", "."], "depends_on": ["y", "x"], "role": "boss"},
                {"id": "y", "title": "2", "files": "f", "depends_on": "x", "hard": True},
                {"id": "z", "title": "3", "files": ["f"]},
                "junk",
                {"id": "empty"},
            ]
        },
        relative,
    )
    assert [t.id for t in tasks] == ["t1", "t2", "t3"]
    assert tasks[0].files == ["f"] and tasks[0].role == "developer"
    assert not (("t2" in tasks[0].depends_on) and ("t1" in tasks[1].depends_on))
    assert tasks[2].depends_on
    assert normalize_plan({"mode": "solo", "tasks": [{}]}, relative) == []
    assert normalize_plan({}, relative) == []


class EngineTests(ProjectCase):
    def engine(self, brain, settings=None, ask=None, **pool_kwargs):
        settings = settings or EngineSettings(permission_mode="yolo")
        self.ui = Recorder()
        pool = make_pool(brain, settings=settings, **pool_kwargs)
        return Engine(self.config(), pool, settings, self.ui, ask)

    def test_team_request_end_to_end(self):
        engine = self.engine(scripted_team(PLAN, SCRIPTS))
        result = engine.run_turn(REQUEST)
        self.assertTrue(result.ok, result.answer)
        self.assertEqual(["README.md", "calc.py", "notes.txt"], result.changed)
        self.assertEqual(["done"] * 3, [t.status for t in result.tasks])
        kinds = {m.kind for m in engine.bus.messages}
        self.assertLessEqual({"file", "result", "vote", "note"}, kinds)
        self.assertIn("Review: approved", result.answer)
        self.assertEqual((["README.md", "calc.py", "notes.txt"], []), engine.journal.undo())

    def test_team_waits_for_a_slow_member(self):
        """The dependent task starts only after the slow one replies, and the slow vote counts."""
        events = []

        def extra(model_id, messages, json_mode):
            first = messages[1]["content"]
            if "YOUR TASK (t1)" in first and len(messages) == 2:
                time.sleep(0.3)
                events.append("t1 replied")
            if "YOUR TASK (t3)" in first and len(messages) == 2:
                events.append("t3 started")
            if model_id == "reviewer" and messages[0]["content"].startswith("You review work"):
                time.sleep(0.2)
            return None

        settings = EngineSettings(permission_mode="yolo", slow_notice=0.05)
        engine = self.engine(scripted_team(PLAN, SCRIPTS, extra=extra), settings)
        result = engine.run_turn(REQUEST)
        self.assertTrue(result.ok, result.answer)
        self.assertEqual(["t1 replied", "t3 started"], events)
        self.assertIn("reviewer: approve", result.answer)
        self.assertIn("Still waiting for", self.ui.text())

    def test_slow_notice_wording_and_silence_after_cancel(self):
        engine = self.engine(scripted_team())
        engine._report_slow("worker", 180, 40)
        engine._report_slow("worker", 5, 0)
        self.assertIn("3 min, 40 characters so far", self.ui.text())
        self.assertIn("5s, no text yet", self.ui.text())
        engine.cancel.set()
        engine._report_slow("tester", 1, 0)
        self.assertNotIn("tester", self.ui.text())

    def test_plan_is_revised_when_voters_object(self):
        plans = [json.dumps(PLAN), json.dumps({"tasks": PLAN["tasks"][:2]})]

        def extra(model_id, messages, json_mode):
            system = messages[0]["content"]
            if system.startswith("You lead a team"):
                return plans.pop(0)
            if system.startswith("You review work") and "PROPOSED PLAN" in messages[1]["content"]:
                return '{"verdict": "revise", "issues": ["drop notes"]}'
            return None

        engine = self.engine(scripted_team(scripts=SCRIPTS, extra=extra))
        self.assertEqual(2, len(engine.run_turn(REQUEST).tasks))

    def test_failed_task_is_retried_then_blocks_dependants(self):
        scripts = {**SCRIPTS, "YOUR TASK (t1)": [""]}
        engine = self.engine(scripted_team(PLAN, scripts))
        result = engine.run_turn(REQUEST)
        self.assertFalse(result.ok)
        self.assertEqual(["failed", "done", "blocked"], [t.status for t in result.tasks])
        self.assertEqual(2, result.tasks[0].attempts)
        self.assertIn("retrying", self.ui.text())

    def test_crashing_task_and_missing_models(self):
        engine = self.engine(scripted_team(PLAN, SCRIPTS))
        with patch.object(Engine, "_run_task", side_effect=RuntimeError("kaboom")):
            result = engine.run_turn(REQUEST)
        self.assertIn("kaboom", result.answer)
        tasks = [Task("t1", "x", "x")]
        for model in engine.pool.models.values():
            model.status = "offline"
        engine.run_tasks("r", tasks)
        self.assertEqual("blocked", tasks[0].status)
        self.assertFalse(engine._solo("r", "").ok)
        self.assertEqual([], engine.make_plan("r", ""))
        engine._fix("r", "p", "debugger", "fix1")
        self.assertIn("No model is reachable", engine.run_turn("hi").answer)

    def test_failing_tests_are_fixed_by_the_team(self):
        self.write("test_calc.py", "from calc import add\n\n\ndef test_add():\n    assert add(1, 1) == 2\n")
        scripts = {
            "PROBLEM TO FIX": [
                '<edit_file path="calc.py">\n<search>\nreturn a - b\n</search>\n<replace>\nreturn a + b\n'
                "</replace>\n</edit_file>",
                "<done>fixed</done>",
            ],
            "REQUEST:": [CALC.replace("a + b", "a - b"), "<done>wrote calc</done>"],
        }
        settings = EngineSettings(
            permission_mode="yolo", verify_command=f'"{sys.executable}" -B -m pytest -q -p no:cacheprovider'
        )
        engine = self.engine(scripted_team(scripts=scripts), settings)
        result = engine.run_turn("add calc.py")
        self.assertTrue(result.ok, result.answer)
        self.assertIn("passed", result.answer)
        self.assertIn("return a + b", self.read("calc.py"))

    def test_review_objections_are_addressed(self):
        verdict = {"verdict": "revise", "issues": ["handle None"]}
        scripts = {
            "PROBLEM TO FIX": ["<done>checked</done>"],
            "REQUEST:": [CALC, "<done>wrote calc</done>"],
        }
        engine = self.engine(scripted_team(scripts=scripts, verdict=verdict))
        with patch.object(Engine, "detect_test_command", return_value=""):
            result = engine.run_turn("add calc.py")
        self.assertIn("handle None", result.answer)

    def test_plan_mode_model_choice_and_attachments(self):
        self.write("spec.txt", "the spec\n")
        self.write("AGENTS.md", "Use tabs.\n")
        engine = self.engine(scripted_team(scripts={"REQUEST:": [CALC, "<done>plan</done>"]}))
        result = engine.run_turn("plan it using @spec.txt and @missing", mode="plan")
        self.assertEqual([], result.changed)
        brief = engine.pool.models["architect"].backend.requests[0][1]["content"]
        self.assertIn("ATTACHED spec.txt", brief)
        self.assertIn("Use tabs.", brief)
        engine.run_turn("second", model_id="tester")
        self.assertIn("CONVERSATION SO FAR", engine.pool.models["tester"].backend.requests[0][1]["content"])
        self.assertIn("Unknown model", engine.run_turn("x", model_id="ghost").answer)

    def test_single_task_plan_is_used_as_a_hint(self):
        plan = {"tasks": [{"instructions": "only step"}]}
        engine = self.engine(scripted_team(plan))
        engine.run_turn(REQUEST)
        brief = engine.pool.models["developer"].backend.requests[-1][1]["content"]
        self.assertIn("Suggested approach: only step", brief)

    def test_interrupt_and_model_errors(self):
        engine = self.engine(lambda *a: Cancelled())
        result = engine.run_turn("hi")
        self.assertTrue(result.cancelled)
        self.assertIn("Interrupted", result.answer)
        engine = self.engine(lambda *a: LLMError("dead"))
        self.assertIn("Model error", engine.run_turn("hi").answer)

    def test_help_and_team_vote_during_a_task(self):
        scripts = {"REQUEST:": ["<ask_help>how?</ask_help>\n<ask_team>which db?</ask_team>", "<done>ok</done>"]}
        engine = self.engine(scripted_team(scripts=scripts))
        engine.run_turn("pick a database")
        kinds = [m.kind for m in engine.bus.messages]
        for kind in ("question", "answer", "decision"):
            self.assertIn(kind, kinds)

    def test_help_and_votes_cope_with_silent_teammates(self):
        engine = self.engine(scripted_team())
        agent = engine._make_agent("worker", "t1", "task")
        agent.messages = [{"role": "user", "content": "x"}]
        with patch.object(engine.pool, "generate_failover", side_effect=LLMError("gone")):
            self.assertIn("Decide yourself", engine._ask_help(agent, "b", "q"))
        with patch.object(engine, "council", side_effect=LLMError("gone")):
            self.assertIn("could not decide", engine._ask_team(agent, "b", "q"))
        for model_id, model in engine.pool.models.items():
            model.status = "ready" if model_id == "worker" else "offline"
        self.assertIn("no one else", engine._ask_team(agent, "b", "q"))
        engine.pool.models["worker"].status = "offline"
        with self.assertRaises(LLMError):
            engine.council("q")

    def test_direct_question_and_compaction(self):
        engine = self.engine(scripted_team(extra=lambda m, msgs, j: "direct" if "coding assistant" in msgs[0]["content"] else None))
        with self.assertRaises(LLMError):
            engine.compact()
        self.assertEqual("direct", engine.ask_model("worker", "why?"))
        self.assertEqual("Summary: built the thing.", engine.compact())
        self.assertEqual(1, len(engine.session.messages))

    def test_test_command_detection(self):
        engine = self.engine(scripted_team())
        self.assertEqual("", engine.detect_test_command())
        self.assertIsNone(engine.verify())
        self.write("Cargo.toml", "")
        self.assertEqual("cargo test", engine.detect_test_command())
        self.write("go.mod", "")
        self.assertEqual("go test ./...", engine.detect_test_command())
        self.write("package.json", '{"scripts": {"test": "jest"}}')
        self.assertEqual("npm test --silent", engine.detect_test_command())
        self.write("package.json", "{}")
        self.assertEqual("go test ./...", engine.detect_test_command())
        self.write("tests/test_x.py", "def test_x():\n    pass\n")
        self.assertIn("pytest", engine.detect_test_command())

    def test_unrunnable_and_refused_verification(self):
        engine = self.engine(scripted_team(), EngineSettings(verify_command="definitely-not-a-command-xyz"))
        self.assertIsNone(engine.verify())
        self.assertIn("not installed", self.ui.text())
        engine.settings.verify_command = "git push"
        self.assertIsNone(engine.verify())
        self.assertIn("Tests not run", self.ui.text())

    def test_discovery_when_nothing_is_reachable(self):
        def probe(model, context):
            model.status = "ready" if "new" in model.url else "offline"

        engine = self.engine(scripted_team(), probe_fn=probe, discover_fn=lambda: {"architect": "http://new"})
        for model in engine.pool.models.values():
            model.status = "unknown"
        self.assertTrue(engine.ensure_ready())

        def broken():
            raise OSError("offline")

        engine = self.engine(scripted_team(), probe_fn=probe, discover_fn=broken)
        for model in engine.pool.models.values():
            model.status = "unknown"
        self.assertFalse(engine.ensure_ready())
        self.assertIn("Discovery failed", self.ui.text())
