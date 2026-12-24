"""The `claude -p` conversation, against a fake CLI that echoes what it was sent."""

from __future__ import annotations

import asyncio
import sys
from typing import TYPE_CHECKING

import pytest
from gameplay_agent.providers import wire_claude_cli as cli
from gameplay_agent.providers.base import AssistantTurn, ChatRequest, SystemBlock, UserTurn
from gameplay_agent.providers.strategist import StrategistResponse

if TYPE_CHECKING:
    from pathlib import Path

_FAKE = """
import json, os, sys
for line in sys.stdin:
    text = json.loads(line)["message"]["content"]
    if "DIE" in text:
        print("boom", flush=True); sys.exit(1)
    size = 50000 if "BIG" in text else 10
    print(json.dumps({"type": "system"}), flush=True)
    print(json.dumps({"type": "result", "usage": {"input_tokens": size},
        "structured_output": {"reasoning": f"{os.getpid()}|{text}", "goals": []}}), flush=True)
"""


@pytest.fixture
def wire(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> cli.ClaudeCliWire:
    script = tmp_path / "fake.py"
    script.write_text(_FAKE, encoding="utf-8")
    monkeypatch.setattr(cli, "_CWD", tmp_path / "cwd")
    monkeypatch.setattr(cli, "_LOG", tmp_path / "calls.jsonl")
    made = cli.ClaudeCliWire("m")
    monkeypatch.setattr(made, "_args", lambda _system, _schema: [sys.executable, str(script)])
    return made


async def _ask(wire: cli.ClaudeCliWire, *turns: UserTurn | AssistantTurn | str) -> tuple[str, str]:
    given = tuple(UserTurn(text=t) if isinstance(t, str) else t for t in turns)
    request = ChatRequest(system=(SystemBlock(text="s"),), turns=given, max_tokens=1, temperature=None)
    reply, _usage = await wire.parse_structured(request, StrategistResponse)
    pid, _, text = reply.reasoning.partition("|")
    return pid, text


def test_calls_share_one_session_and_skip_unchanged_sections(wire: cli.ClaudeCliWire) -> None:
    async def play() -> None:
        first = await _ask(wire, "Turn 1\n## Rules\nlong\n## Bank\nfood 1\n")
        second = await _ask(wire, "Turn 2\n## Rules\nlong\n## Bank\nfood 2\n")
        await wire.aclose()
        assert first[0] == second[0]
        assert "long" in first[1]
        assert "long" not in second[1]
        assert "## Rules\n(unchanged" in second[1]
        assert "food 2" in second[1]

    asyncio.run(play())


def test_a_tool_loop_sends_only_the_new_turns(wire: cli.ClaudeCliWire) -> None:
    async def play() -> None:
        await _ask(wire, "situation")
        _pid, text = await _ask(
            wire, "situation", AssistantTurn(text="mine", tool_calls=()), "what happened"
        )
        await wire.aclose()
        assert text == "what happened"

    asyncio.run(play())


@pytest.mark.parametrize("cause", ["BIG", "chapter"])
def test_a_new_session_repeats_everything_and_carries_reasons(
    wire: cli.ClaudeCliWire, cause: str
) -> None:
    async def play() -> None:
        first = await _ask(wire, f"{cause}\n## Rules\nlong\n")
        if cause == "chapter":
            wire.new_chapter()
        second = await _ask(wire, "next\n## Rules\nlong\n")
        await wire.aclose()
        assert first[0] != second[0]
        assert second[1].startswith("[Your own reasoning earlier")
        assert second[1].endswith("next\n## Rules\nlong\n")

    asyncio.run(play())


def test_a_dead_session_fails_the_call_and_the_next_one_recovers(wire: cli.ClaudeCliWire) -> None:
    async def play() -> None:
        with pytest.raises(cli.ClaudeCliError, match="boom"):
            await _ask(wire, "DIE")
        _pid, text = await _ask(wire, "again")
        await wire.aclose()
        assert text == "again"

    asyncio.run(play())
