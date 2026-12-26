"""Tool-call parsing must survive the formatting mistakes small models make."""

from __future__ import annotations

from client.engine.protocol import clean_content, extract_json, parse_actions


def test_write_edit_and_self_closing_tags():
    prose, actions = parse_actions(
        'I will do it.\n<read_file path="a.py"/>\n<write_file path=b.py>\nx = 1\n</write_file>\n'
        "<edit_file path='a.py'><search>\nold\n</search><replace>\nnew\n</replace></edit_file>\n<done>ok</done>"
    )
    assert prose == "I will do it."
    assert [a.name for a in actions] == ["read_file", "write_file", "edit_file", "done"]
    assert actions[0].path == "a.py"
    assert actions[1].path == "b.py"
    assert actions[2].edits == [("\nold\n", "\nnew\n")]
    assert actions[3].text("summary") == "ok"


def test_conflict_marker_edits_and_aliases():
    _, actions = parse_actions(
        '<str_replace path="a">\n<<<<<<< SEARCH\nold\n=======\nnew\n>>>>>>> REPLACE\n</str_replace><bash>ls</bash>'
    )
    assert actions[0].name == "edit_file"
    assert actions[0].edits == [("old\n", "new\n")]
    assert actions[1].name == "run"


def test_edit_without_blocks_is_an_error():
    _, actions = parse_actions('<edit_file path="a">just text</edit_file>')
    assert "search" in actions[0].error


def test_truncated_write_is_never_executed():
    _, actions = parse_actions('<write_file path="a.py">\nx =', truncated=True)
    assert "length limit" in actions[0].error
    _, actions = parse_actions('<write_file path="a.py">\nx = 1\n<run>ls</run>')
    assert "not closed" in actions[0].error
    assert actions[1].name == "run"


def test_unclosed_tag_that_is_harmless_is_accepted():
    _, actions = parse_actions("<run>ls -la")
    assert actions[0].text() == "ls -la" and not actions[0].error


def test_argument_from_attribute():
    _, actions = parse_actions('<run command="ls"/>')
    assert actions[0].text("command") == "ls"
    assert actions[0].text("missing") == ""


def test_json_tool_calls_are_a_fallback():
    _, actions = parse_actions('<tool_call>{"name": "write_file", "arguments": {"path": "a", "content": "x"}}</tool_call>')
    assert (actions[0].name, actions[0].path, actions[0].body) == ("write_file", "a", "x")
    _, actions = parse_actions('```json\n{"tool": "bash", "command": "ls"}\n```')
    assert (actions[0].name, actions[0].body) == ("run", "ls")
    _, actions = parse_actions('{"name": "edit_file", "arguments": {"path": "a", "old_string": "1", "new_string": "2"}}')
    assert actions[0].edits == [("1", "2")]
    _, actions = parse_actions('{"name": "edit_file", "arguments": {"path": "a"}}')
    assert actions[0].error
    _, actions = parse_actions('{"action": "done", "args": {"summary": "fine", "count": 2}}')
    assert actions[0].body == "fine" and actions[0].attrs["count"] == "2"


def test_unrelated_json_and_plain_text_are_not_actions():
    assert parse_actions('{"name": "unknown_thing"}')[1] == []
    assert parse_actions('{"name": 3}')[1] == []
    assert parse_actions("Just an answer.") == ("Just an answer.", [])


def test_clean_content_strips_fences_except_in_markdown():
    assert clean_content("\n```python\nx = 1\n```\n", "a.py") == "x = 1\n"
    assert clean_content("\r\n```\ny\n```", "a.md") == "```\ny\n```\n"
    assert clean_content("\nplain  ", "a.py") == "plain\n"
    assert clean_content("", "a.py") == ""


def test_extract_json():
    assert extract_json('Sure! {"a": 1} {"b": 2}') == {"a": 1}
    assert extract_json("{broken [1]") is None
    assert extract_json(None) is None
