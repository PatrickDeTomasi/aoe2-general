"""The army window's side doors: stop with it, feel the player's hand, join a running match."""

from __future__ import annotations

import asyncio
import json
import os
import time
import urllib.request
from dataclasses import replace

import pytest
from gameplay_agent import game_clock, hud_layout, orders, resume, window, window_link
from gameplay_agent.control import Control
from gameplay_agent.game_clock import GameClock
from gameplay_agent.loops.snapshot import Perception

from tests.test_control import ctx  # noqa: F401  # The same loop context.


def _post(port, path, body):
    data = json.dumps(body).encode()
    with urllib.request.urlopen(f"http://127.0.0.1:{port}{path}", data=data, timeout=3) as reply:
        return json.loads(reply.read())


@pytest.fixture
def server():
    control = Control()
    found = orders.start_server(_free_port(), control=control)
    yield found.server_address[1], control
    found.shutdown()
    found.server_close()
    hud_layout.cover(None)


def _free_port():
    import socket

    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def test_the_window_going_away_stops_all_input(ctx, monkeypatch):  # noqa: F811
    monkeypatch.setattr(window_link, "_closed", type(window_link._closed)())
    read, write = os.pipe()
    with os.fdopen(read, "rb", buffering=0) as pipe:
        window_link.hold_on(pipe)

        async def run():
            stopping = asyncio.create_task(window_link.stop_with_window(ctx))
            await asyncio.sleep(0.15)
            assert not ctx.stopping
            os.close(write)
            await asyncio.wait_for(stopping, 2)

        asyncio.run(run())
    assert ctx.ledger.player_plays
    assert ctx.memory.game_end_reason == "window_closed"


def test_a_touch_holds_the_agent_for_a_moment(server, ctx):  # noqa: F811
    port, control = server
    ctx = replace(ctx, control=control)
    assert not ctx.hands_off
    assert _post(port, "/touch", {})["ok"]
    assert ctx.hands_off and control.ai_plays
    control.touched_at = time.monotonic() - 2
    assert not ctx.hands_off


def test_no_click_lands_on_the_army_window(server, monkeypatch):
    monkeypatch.setattr(window, "get_game_window_rect", lambda: (100, 50, 1920, 1080))
    assert hud_layout.hud_layout_for(1920, 1080).on_map((1500, 250))
    assert _post(server[0], "/cover", {"area": [1500, 200, 1800, 500]})["ok"]
    layout = hud_layout.hud_layout_for(1920, 1080)
    assert not layout.on_map((1500, 250))
    assert layout.on_map((1390, 250))
    assert not _post(server[0], "/cover", {"area": None})["ok"]
    assert hud_layout.hud_layout_for(1920, 1080).on_map((1500, 250))


def test_orders_survive_a_restart_of_the_same_match_only():
    status = {"orders": ["attack red"], "clock_seconds": 1500, "updated": 1000.0}
    keep = resume.orders_to_keep
    assert keep(status, 1520, now=1060) == ["attack red"]
    assert keep(status, 1200, now=1060) == ["attack red"]  # Restored from a save.
    assert keep(status, 300, now=1060) == []  # Another match.
    assert keep(status, 1520, now=9000) == []
    assert keep(status | {"stopped": "victory"}, 1520, now=1060) == []
    assert keep({}, 1520) == []


@pytest.mark.parametrize("clock", [30, 1500])
def test_only_a_match_under_way_is_joined(ctx, monkeypatch, clock):  # noqa: F811
    monkeypatch.setattr(game_clock, "_seconds", None)
    game_clock.note(GameClock(clock, 2.0))
    held, sent = [], []

    async def view(c):
        held.append(c.hands_off)

    async def buildings(_c):
        return ["barracks"]

    monkeypatch.setattr(resume, "reset_view", view)
    monkeypatch.setattr(resume, "find_buildings", buildings)
    monkeypatch.setattr(resume, "submit", sent.append)
    monkeypatch.setattr(type(ctx.frames), "latest", lambda _self: Perception)
    before = {"orders": ["attack red"], "clock_seconds": 1490, "updated": time.time()}
    asyncio.run(resume.join_match(ctx, before))
    assert ctx.control.ai_plays
    assert (held, sent) == (([True], ["attack red"]) if clock > 120 else ([], []))
    assert ("25 minutes in" in ctx.control.news) == (clock > 120)
