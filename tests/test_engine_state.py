"""Undo history, file claims, sessions, settings and the team message bus."""

from __future__ import annotations

import json

import yaml
from engine_support import ProjectCase

from client.engine.bus import MessageBus
from client.engine.journal import Claims, Journal, unified_diff
from client.engine.session import SessionStore
from client.engine.settings import EngineSettings, save_extra_models


class JournalTests(ProjectCase):
    def setUp(self):
        super().setUp()
        self.store = self.root / ".agent" / "changes.json"
        self.journal = Journal(self.root, self.store)

    def change(self, rel, content, label="turn"):
        self.journal.begin(label)
        self.journal.record_before(rel)
        if content is None:
            (self.root / rel).unlink()
        else:
            self.write(rel, content)
        return self.journal.commit()

    def test_undo_redo_and_persistence(self):
        self.write("a.txt", "one\n")
        self.assertEqual(["a.txt"], self.change("a.txt", "two\n"))
        self.assertIn("+two", self.journal.diff())
        self.assertEqual((["a.txt"], []), self.journal.undo())
        self.assertEqual("one\n", self.read("a.txt"))
        self.assertEqual("", self.journal.diff())
        reopened = Journal(self.root, self.store)
        self.assertEqual((["a.txt"], []), reopened.redo())
        self.assertEqual("two\n", self.read("a.txt"))
        self.assertEqual(([], []), reopened.redo())

    def test_created_and_deleted_files_round_trip(self):
        self.change("new/n.txt", "n\n")
        self.journal.undo()
        self.assertFalse((self.root / "new" / "n.txt").exists())
        self.journal.redo()
        self.change("new/n.txt", None)
        self.journal.undo()
        self.assertEqual("n\n", self.read("new/n.txt"))

    def test_later_edits_are_not_overwritten_silently(self):
        self.write("a.txt", "one\n")
        self.change("a.txt", "two\n")
        self.write("a.txt", "mine\n")
        self.assertEqual(([], ["a.txt"]), self.journal.undo())
        self.assertEqual("mine\n", self.read("a.txt"))
        self.assertEqual((["a.txt"], []), self.journal.undo(force=True))
        self.assertEqual("one\n", self.read("a.txt"))

    def test_identical_turns_are_both_recorded(self):
        for _ in range(2):
            self.write("a.txt", "x\n")
            self.change("a.txt", None, label="delete a")
        self.assertEqual(2, len(self.journal.turns))

    def test_no_op_turns_and_live_diff(self):
        self.write("a.txt", "one\n")
        self.assertEqual([], self.change("a.txt", "one\n"))
        self.assertEqual([], self.journal.turns)
        self.assertEqual([], self.journal.commit())
        self.assertEqual([], self.journal.changed_now())
        self.journal.record_before("a.txt")  # outside a turn
        self.write("a.txt", "two\n")
        self.journal.record_before("a.txt")
        self.assertEqual(["a.txt"], self.journal.changed_now())
        self.assertIn("-one", self.journal.diff())
        self.assertEqual(([], []), Journal(self.root, self.root / "none.json").undo())

    def test_corrupt_history_and_binary_diffs(self):
        self.write("bad.json", "{")
        self.assertEqual([], Journal(self.root, self.root / "bad.json").turns)
        self.assertIn("binary", unified_diff("b", None, b"\x00\x01"))


def test_claims():
    claims = Claims()
    claims.plan("t1", ["a"])
    claims.plan("t2", ["b"])
    assert claims.acquire("t1", "a") is None
    assert "right now" in claims.acquire("t2", "a")
    assert "belongs" in claims.acquire("t1", "b")
    assert claims.blocked("t3", ["a"], ["t1"])
    assert claims.blocked("t2", ["a"], [])
    claims.release("t1")
    assert not claims.blocked("t2", ["a"], [])


class SessionTests(ProjectCase):
    def test_lifecycle(self):
        store = SessionStore(self.root / ".agent")
        self.assertEqual([], store.list())
        self.assertIsNone(store.latest())
        first = store.create()
        first.add("user", "build a   thing please")
        first.add("assistant", "done " + "x" * 500)
        self.assertEqual("build a thing please", first.title)
        self.assertEqual("*\n", self.read(".agent/.gitignore"))
        second = store.create("named")
        second.add("user", "other")
        self.assertEqual(2, len(store.list()))
        self.assertEqual(second.id, store.latest().id)
        self.assertEqual(first.id, store.load(first.id).id)
        self.assertEqual(first.id, store.load("2").id)
        self.assertIsNone(store.load("nope"))
        self.assertIn("User: build", first.history_text(2000))
        self.assertIn("...", first.history_text(100))
        self.assertIn("## You", first.export_markdown())
        first.replace_with_summary("short")
        self.assertEqual("Earlier summary: short", store.load(first.id).history_text())
        self.assertEqual(second.id, store.delete(second.id))
        self.assertIsNone(store.delete("nope"))
        self.assertEqual(1, len(store.list()))


class SettingsTests(ProjectCase):
    def test_values_are_coerced_and_bad_ones_ignored(self):
        cfg = self.config(
            engine={
                "max_steps": "5",
                "temperature": "0.5",
                "plan_vote": "no",
                "verify_command": 7,
                "models": "nope",
                "max_agents": "many",
                "team_mode": "sometimes",
                "permission_mode": "whatever",
                "verify": None,
            }
        )
        settings = EngineSettings.from_config(cfg)
        self.assertEqual((5, 0.5, False, "7", []), (
            settings.max_steps, settings.temperature, settings.plan_vote, settings.verify_command, settings.models,
        ))
        self.assertEqual(("auto", "ask", 6), (settings.team_mode, settings.permission_mode, settings.max_agents))

    def test_discovery_repo_comes_from_environment(self):
        import os

        os.environ["GITHUB_REPOSITORY"] = "me/repo"
        self.assertEqual("me/repo", EngineSettings.from_config(self.config()).discovery_repo)
        os.environ["GITHUB_REPOSITORY"] = "owner/repo"
        self.assertEqual("", EngineSettings.from_config(self.config()).discovery_repo)

    def test_extra_models_are_saved(self):
        save_extra_models([{"id": "local", "url": "http://x"}])
        saved = yaml.safe_load(self.config_path.read_text())
        self.assertEqual("local", saved["engine"]["models"][0]["id"])
        self.assertEqual("local", EngineSettings.from_config(self.config()).models[0]["id"])


def test_bus_delivers_shared_messages_once(tmp_path):
    seen = []
    bus = MessageBus(tmp_path / "log" / "bus.jsonl", seen.append)
    bus.start_reader("t1", bus.mark())
    bus.post("a", " note ", "note", task="t2")
    bus.post("a", "mine", "note", task="t1")
    bus.post("a", "q", "question", task="t2")
    bus.post("a", "private", "note", to="t9", task="t2")
    assert [m.text for m in bus.new_for("t1")] == ["note"]
    assert bus.new_for("t1") == []
    assert len(seen) == 4
    lines = (tmp_path / "log" / "bus.jsonl").read_text().splitlines()
    assert json.loads(lines[0])["sender"] == "a"
