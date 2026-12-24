"""The setup window's checks and what it tells the voice call."""
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).parent))
sys.path.insert(0, str(Path(__file__).parent.parent / "general-call"))
import army
import setup_window as sw


def _claude_says(monkeypatch, answer: str) -> sw.Result:
    monkeypatch.setattr(sw, "claude_program", lambda: "claude.exe")
    monkeypatch.setattr(sw, "_hidden", lambda _command: type("Done", (), {"stdout": answer}))
    return sw.check_claude()


@pytest.mark.parametrize(("answer", "state"), [
    ('{"loggedIn": true, "authMethod": "claude.ai", "subscriptionType": "pro"}', "ok"),
    ('{"loggedIn": true, "authMethod": "api_key"}', "warn"),
    ('{"loggedIn": false}', "bad"),
    ("something else", "warn"),
])
def test_signed_in(monkeypatch, answer, state):
    assert _claude_says(monkeypatch, answer).state == state


def test_no_claude_code(monkeypatch):
    monkeypatch.setattr(sw, "claude_program", lambda: None)
    assert sw.check_claude().state == "bad"


def test_names_reach_the_general(monkeypatch, tmp_path):
    monkeypatch.setattr(sw, "PLAYERS", tmp_path / "players.json")
    monkeypatch.setattr(army, "CONFIG", tmp_path / "players.json")
    assert sw.load_players() == {}
    sw.save_players({"alex": 2, "josé": 3})
    assert sw.load_players() == {"alex": 2, "josé": 3}
    assert army.with_colours("attack Alex") == "attack red (Alex)"
    assert "red" in sw.check_players().text


def test_the_call_and_the_window_agree_on_colours():
    assert sw.COLOURS == tuple(army.COLOURS[n] for n in range(1, 9))


def test_a_check_that_breaks_is_only_a_warning():
    assert sw.run_check(lambda: 1 / 0).state == "warn"
