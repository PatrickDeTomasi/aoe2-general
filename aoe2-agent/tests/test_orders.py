"""The voice-order inbox: file + HTTP in, standing orders out to the strategist."""

from __future__ import annotations

import json
import urllib.request
from pathlib import Path

from gameplay_agent import orders
from gameplay_agent.orders import OrderInbox, submit


def test_orders_written_before_the_game_are_ignored(tmp_path: Path) -> None:
    inbox_file = tmp_path / "orders.jsonl"
    submit("old order from last game", inbox_file)
    inbox = OrderInbox(inbox_file)
    assert inbox.poll() is False
    assert inbox.standing == []


def test_new_orders_stand_newest_first_and_mark_pending(tmp_path: Path) -> None:
    inbox_file = tmp_path / "orders.jsonl"
    inbox = OrderInbox(inbox_file)
    submit("build lots of knights", inbox_file)
    inbox_file.open("a", encoding="utf-8").write("attack red\n")  # plain text works too
    assert inbox.poll(now=1000.0) is True
    assert inbox.pending is True
    section = inbox.prompt_section(now=1010.0)
    assert section.index("attack red") < section.index("build lots of knights")
    assert "Commander's orders" in section


def test_half_written_line_waits_for_its_newline(tmp_path: Path) -> None:
    inbox_file = tmp_path / "orders.jsonl"
    inbox = OrderInbox(inbox_file)
    inbox_file.write_text('{"text": "build a cas', encoding="utf-8")
    assert inbox.poll() is False
    with inbox_file.open("a", encoding="utf-8") as fh:
        fh.write('tle"}\n')
    assert inbox.poll() is True
    assert [o.text for o in inbox.standing] == ["build a castle"]


def test_orders_expire_and_cancel_clears_them(tmp_path: Path) -> None:
    inbox_file = tmp_path / "orders.jsonl"
    inbox = OrderInbox(inbox_file, keep_seconds=60)
    submit("make archers", inbox_file)
    inbox.poll(now=0.0)
    submit("cancel those orders, your call", inbox_file)
    inbox.poll(now=10.0)
    assert [o.text for o in inbox.standing] == ["cancel those orders, your call"]
    inbox.poll(now=100.0)
    assert inbox.standing == []
    assert inbox.prompt_section(now=100.0) == ""


def test_http_order_lands_in_the_inbox_and_status_reads_back(
    tmp_path: Path, monkeypatch: object
) -> None:
    inbox_file = tmp_path / "orders.jsonl"
    monkeypatch.setattr(orders, "INBOX_PATH", inbox_file)  # type: ignore[attr-defined]
    real_submit = orders.submit
    monkeypatch.setattr(orders, "submit", lambda text: real_submit(text, inbox_file))  # type: ignore[attr-defined]
    server = orders.start_server(port=18765)
    assert server is not None
    port = server.server_address[1]
    try:
        inbox = OrderInbox(inbox_file)
        req = urllib.request.Request(
            f"http://127.0.0.1:{port}/order", data=b'{"text": "attack blue now"}', method="POST"
        )
        with urllib.request.urlopen(req, timeout=5) as resp:
            assert json.loads(resp.read())["ok"] is True
        assert inbox.poll() is True
        assert inbox.standing[-1].text == "attack blue now"
        orders.publish_status({"hud": {"food": 100}}, tmp_path / "status.json")
        with urllib.request.urlopen(f"http://127.0.0.1:{port}/status", timeout=5) as resp:
            assert json.loads(resp.read())["hud"] == {"food": 100}
    finally:
        server.shutdown()
