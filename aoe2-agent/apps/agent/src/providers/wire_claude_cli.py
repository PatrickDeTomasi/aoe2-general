"""`ChatWire` over the Claude Code CLI (`claude -p`): runs on the user's Claude
subscription, never an API key.

Why a CLI and not the SDK: the user's rule is "no API credits, subscription only",
and the subscription is reachable from code only through Claude Code. Every
credential variable that would switch Claude Code onto pay-per-use billing is
removed from the child's environment.

One session per game: each prompt shape (system prompt + schema) keeps one CLI process
open and sends every call as the next message of the same conversation. The model
remembers its earlier plans, the instructions are cached instead of re-sent, and a call
skips the ~4.5 s startup. Prompt sections (`## ...`) that have not changed since the last
message are named, not repeated. A session is replaced when it grows past
`_MAX_CONTEXT`, when the caller starts a new chapter (a new age) or after any failure;
the new one opens with the model's own last few reasons, so the plan carries over.

Tools: `claude -p` cannot be given custom tools, so `tool_turn` asks for JSON
`{"text", "tool_calls": [{"name", "arguments"}]}` instead and the tool list goes in
the system prompt. The executor validates arguments itself, as with any wire.

Every call is appended to logs/claude_calls.jsonl (role key, model, latency, tokens,
prompt, reply) so `scripts/bench_models.py` can replay real requests against other
models and pick the cheapest one that decides as well.
"""

from __future__ import annotations

import asyncio
import contextlib
import functools
import hashlib
import json
import os
import re
import shutil
import time
import uuid
from pathlib import Path
from typing import TYPE_CHECKING

from .base import (
    AssistantTurn,
    ChatRequest,
    ModelRefusedError,
    TokenUsage,
    ToolCall,
    ToolResultsTurn,
    ToolTurnResult,
    UserTurn,
    tool_outcome_json,
)

if TYPE_CHECKING:
    from .base import ModelT, Turn

_STRIP_ENV = ("ANTHROPIC_API_KEY", "ANTHROPIC_AUTH_TOKEN", "ANTHROPIC_BASE_URL", "CLAUDE_CODE_USE_BEDROCK",
              "CLAUDE_CODE_USE_VERTEX")
# An empty directory, so no CLAUDE.md or project settings leak into the prompt.
_CWD = Path(os.environ.get("AOE2_CLAUDE_CWD", Path(__file__).resolve().parents[4] / "logs" / "claude-cwd"))
_LOG = Path(os.environ.get("AOE2_CLAUDE_LOG", Path(__file__).resolve().parents[4] / "logs" / "claude_calls.jsonl"))
_TIMEOUT = float(os.environ.get("AOE2_CLAUDE_TIMEOUT", "90"))
# Windows caps a command line at 32,767 characters; longer system prompts go in the message.
_MAX_ARG = 24_000


# PIDs of `claude` processes this wire started and has not seen finish. A session
# waits on stdin; if the agent exits it would otherwise linger (Windows does not end
# children with their parent) or answer an empty prompt. Killed at exit, by PID only.
_LIVE: set[int] = set()


def _kill_live() -> None:
    import subprocess

    for pid in list(_LIVE):
        subprocess.run(["taskkill", "/PID", str(pid), "/T", "/F"], stdin=subprocess.DEVNULL, capture_output=True, check=False)
    _LIVE.clear()


import atexit  # noqa: E402

atexit.register(_kill_live)


class ClaudeCliError(RuntimeError):
    """The CLI failed, timed out, or returned something unusable."""


def _env() -> dict[str, str]:
    return {k: v for k, v in os.environ.items() if k not in _STRIP_ENV}


def _version(exe: str) -> tuple[int, ...]:
    """The CLI's version from its install path (VS Code bundles name it), else (0,)."""
    found = re.search(r"claude-code-(\d+)\.(\d+)\.(\d+)", exe.replace("\\", "/"))
    return tuple(int(n) for n in found.groups()) if found else (0,)


@functools.cache
def _claude() -> str:
    """The newest `claude` CLI on this machine, or AOE2_CLAUDE_BIN.

    An old CLI maps the model aliases to old models (2.1.19: "sonnet" is a retired
    Sonnet 4.5 that 404s, and with --json-schema the call then hangs) and rejects
    current model IDs. The VS Code extension keeps a current CLI, so prefer it.
    """
    if pinned := os.environ.get("AOE2_CLAUDE_BIN"):
        return pinned
    candidates = [str(p) for p in Path.home().glob(
        ".vscode/extensions/anthropic.claude-code-*/resources/native-binary/claude.exe")]
    candidates.sort(key=_version, reverse=True)
    # A fresh install is not on the PATH of programs that were already running.
    own = Path.home() / ".local" / "bin" / "claude.exe"
    exe = candidates[0] if candidates else shutil.which("claude") or (str(own) if own.exists() else None)
    if not exe:
        raise ClaudeCliError("claude CLI not found (set AOE2_CLAUDE_BIN)")
    return exe


@functools.cache
def _supports_effort() -> bool:
    import subprocess

    try:
        out = subprocess.run([_claude(), "--help"], stdin=subprocess.DEVNULL, capture_output=True, timeout=60, check=False)
    except (OSError, subprocess.TimeoutExpired):
        return False
    return b"--effort" in out.stdout


# Reasoning effort per call ("" leaves the CLI default). Low keeps a planning call
# short; raise it if a benchmark shows better goals at higher effort.
_EFFORT = os.environ.get("AOE2_CLAUDE_EFFORT", "low").strip().lower()


def _effort_args() -> list[str]:
    return ["--effort", _EFFORT] if _EFFORT and _supports_effort() else []


# Tokens of conversation before a session is replaced: longer ones answer slower and
# keep old game states around that can mislead the model.
_MAX_CONTEXT = int(os.environ.get("AOE2_CLAUDE_MAX_CONTEXT", "40000"))
_KEEP_REASONS = 5
_MAX_SESSIONS = 3
_SECTION = re.compile(r"(?m)^(?=## )")


class _Session:
    """One open `claude -p` conversation."""

    def __init__(self, args: list[str]) -> None:
        self.args = args
        self.proc: asyncio.subprocess.Process | None = None
        self.context_tokens = 0
        # Set by `close`: `returncode` stays None until asyncio reaps the process, and a
        # dead session was handed to the next call in that gap.
        self.closed = False
        self._sections: dict[str, str] = {}
        self._turns: tuple[Turn, ...] = ()

    async def start(self) -> _Session:
        _CWD.mkdir(parents=True, exist_ok=True)
        self.proc = await asyncio.create_subprocess_exec(
            *self.args,
            stdin=asyncio.subprocess.PIPE,
            stdout=asyncio.subprocess.PIPE,
            # Merged, not piped apart: an unread stderr pipe can fill and block the CLI.
            stderr=asyncio.subprocess.STDOUT,
            cwd=str(_CWD),
            env=_env(),
            limit=2**24,
        )
        _LIVE.add(self.proc.pid)
        return self

    def message(self, turns: tuple[Turn, ...]) -> str:
        """What the model has not been told yet."""
        known = len(self._turns)
        if (
            known
            and len(turns) > known + 1
            and turns[:known] == self._turns
            and isinstance(turns[known], AssistantTurn)  # its own last reply
        ):
            text = _render_turns(turns[known + 1:])
        elif len(turns) == 1 and isinstance(turns[0], UserTurn):
            text = self._changed_sections(turns[0].text)
        else:
            text = _render_turns(turns)
        self._turns = turns
        return text

    def _changed_sections(self, text: str) -> str:
        parts = []
        present = set()
        for part in _SECTION.split(text):
            heading, newline, _body = part.partition("\n")
            if newline and heading.startswith("## "):
                present.add(heading)
                if self._sections.get(heading) == part:
                    parts.append(f"{heading}\n(unchanged since your last message)\n\n")
                    continue
                self._sections[heading] = part
            parts.append(part)
        # The session remembers what it was told, so an expired order has to be taken back.
        for heading in [known for known in self._sections if known not in present]:
            del self._sections[heading]
            parts.append(f"\n{heading}\n(no longer applies: ignore what it said before)\n")
        return "".join(parts)

    async def ask(self, text: str) -> dict[str, object]:
        """Send one message and return its result event. Any failure ends the session."""
        assert self.proc is not None and self.proc.stdin is not None
        message = json.dumps({"type": "user", "message": {"role": "user", "content": text}})
        try:
            async with asyncio.timeout(_TIMEOUT):
                self.proc.stdin.write((message + "\n").encode("utf-8"))
                await self.proc.stdin.drain()
                result = await self._result()
        except TimeoutError as exc:
            self.close()
            raise ClaudeCliError(f"claude -p timed out after {_TIMEOUT}s") from exc
        except OSError as exc:
            self.close()
            raise ClaudeCliError(f"claude -p closed its input: {exc}") from exc
        except BaseException:  # cancelled mid-answer: the late answer would go to the next call
            self.close()
            raise
        usage = result.get("usage")
        if isinstance(usage, dict):
            self.context_tokens = sum(
                int(usage.get(key) or 0)
                for key in ("input_tokens", "cache_read_input_tokens",
                            "cache_creation_input_tokens", "output_tokens")
            )
        return result

    async def _result(self) -> dict[str, object]:
        assert self.proc is not None and self.proc.stdout is not None
        noise: list[str] = []
        while line := await self.proc.stdout.readline():
            decoded = line.decode("utf-8", errors="replace").strip()
            try:
                event = json.loads(decoded)
            except json.JSONDecodeError:
                noise.append(decoded)
                continue
            if isinstance(event, dict) and event.get("type") == "result":
                return event
        raise ClaudeCliError(f"claude -p ended without a result: {' '.join(noise)[:500]}")

    def close(self) -> None:
        self.closed = True
        if self.proc is not None:
            if self.proc.returncode is None:
                with contextlib.suppress(ProcessLookupError):  # it just ended by itself
                    self.proc.kill()
            _LIVE.discard(self.proc.pid)

    async def wait_closed(self) -> None:
        """Let a closed process finish, so asyncio frees its pipes with the loop running."""
        self.close()
        if self.proc is not None:
            if self.proc.stdin is not None:
                self.proc.stdin.close()
            with contextlib.suppress(TimeoutError):
                await asyncio.wait_for(self.proc.communicate(), 5)

    @property
    def alive(self) -> bool:
        return not self.closed and self.proc is not None and self.proc.returncode is None


class ClaudeCliWire:
    """`ChatWire` that keeps one `claude -p` conversation per prompt shape."""

    def __init__(self, model: str, role: str = "") -> None:
        self.model = model
        self.role = role
        self.endpoint = "claude-cli"
        self._sessions: dict[tuple[str, str], _Session] = {}
        self._reasons: list[str] = []
        self._lock = asyncio.Lock()

    # -- sessions -----------------------------------------------------------

    def _args(self, system: str, schema: str) -> list[str]:
        if len(system) > _MAX_ARG:  # too long for a Windows command line
            digest = hashlib.sha256(system.encode("utf-8")).hexdigest()[:16]
            path = _CWD.parent / "claude-prompts" / f"{digest}.md"
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(system, encoding="utf-8")
            prompt_args = ["--system-prompt-file", str(path)]
        else:
            prompt_args = ["--system-prompt", system]
        return [
            _claude(), "-p", "--model", self.model,
            "--tools", "", "--no-session-persistence", "--strict-mcp-config",
            "--setting-sources", "", "--input-format", "stream-json",
            "--output-format", "stream-json", "--verbose",
            *_effort_args(), *prompt_args, "--json-schema", schema,
        ]

    def new_chapter(self) -> None:
        """Replace every session at its next call, carrying the recent reasons over."""
        for session in self._sessions.values():
            session.close()
        self._sessions.clear()

    async def _session(self, system: str, schema: str) -> tuple[_Session, bool]:
        """The open conversation for this prompt shape, and whether it is new."""
        key = (system, schema)
        session = self._sessions.pop(key, None)
        if session is not None and session.alive and session.context_tokens < _MAX_CONTEXT:
            self._sessions[key] = session  # most recently used last
            return session, False
        if session is not None:
            session.close()
        while len(self._sessions) >= _MAX_SESSIONS:
            self._sessions.pop(next(iter(self._sessions))).close()
        session = await _Session(self._args(system, schema)).start()
        self._sessions[key] = session
        return session, True

    def _carry_over(self) -> str:
        if not self._reasons:
            return ""
        lines = "\n".join(f"- {reason}" for reason in self._reasons)
        return f"[Your own reasoning earlier in this game, oldest first]\n{lines}\n\n"

    async def _call(self, request: ChatRequest, schema: dict[str, object], kind: str,
                    extra_system: str = "") -> tuple[dict[str, object], TokenUsage]:
        system = "\n\n".join(b.text for b in request.system)
        if extra_system:
            system = f"{system}\n\n{extra_system}"
        schema_text = json.dumps(schema, separators=(",", ":"))
        t0 = time.time()
        async with self._lock:
            session, new = await self._session(system, schema_text)
            sent = session.message(request.turns)
            if new:
                sent = self._carry_over() + sent
            result = await session.ask(sent)
            if result.get("is_error"):
                session.close()
        latency = time.time() - t0
        usage_raw = result.get("usage")
        usage_raw = usage_raw if isinstance(usage_raw, dict) else {}
        usage = TokenUsage(
            input_tokens=int(usage_raw.get("input_tokens", 0) or 0),
            output_tokens=int(usage_raw.get("output_tokens", 0) or 0),
            cache_read_tokens=int(usage_raw.get("cache_read_input_tokens", 0) or 0),
            cache_write_tokens=int(usage_raw.get("cache_creation_input_tokens", 0) or 0),
        )
        if result.get("is_error"):
            raise ClaudeCliError(f"claude -p error: {str(result.get('result'))[:300]}")
        data = result.get("structured_output")
        if data is None:
            data = _json_from_text(str(result.get("result", "")))
        # The full prompt, not only what was sent: bench_models.py replays it on its own.
        _log({
            "id": uuid.uuid4().hex, "ts": t0, "role": self.role, "kind": kind, "model": self.model,
            "latency_s": round(latency, 2), "new_session": new,
            "context_tokens": session.context_tokens, "sent_chars": len(sent),
            "usage": usage_raw, "system": system, "schema": schema,
            "prompt": _render_turns(request.turns), "reply": data,
        })
        if not isinstance(data, dict):
            raise ModelRefusedError(f"no JSON object in reply: {str(result.get('result'))[:200]}")
        if reason := str(data.get("reasoning") or data.get("text") or "").strip():
            self._reasons = [*self._reasons, reason[:400]][-_KEEP_REASONS:]
        return data, usage

    # -- ChatWire -------------------------------------------------------------

    async def parse_structured(self, request: ChatRequest, schema: type[ModelT]) -> tuple[ModelT, TokenUsage]:
        data, usage = await self._call(request, schema.model_json_schema(), "structured")
        return schema.model_validate(data), usage

    async def tool_turn(self, request: ChatRequest, tools: list[dict[str, object]]) -> ToolTurnResult:
        names = [str(t["name"]) for t in tools]
        schema: dict[str, object] = {
            "type": "object",
            "properties": {
                "text": {"type": "string", "description": "Short reasoning or reply."},
                "tool_calls": {
                    "type": "array",
                    "items": {
                        "type": "object",
                        "properties": {
                            "name": {"type": "string", "enum": names},
                            "arguments": {"type": "object"},
                        },
                        "required": ["name", "arguments"],
                    },
                },
            },
            "required": ["text", "tool_calls"],
        }
        catalog = "\n".join(
            f"- {t['name']}: {t.get('description', '')}\n  arguments schema: "
            f"{json.dumps(t.get('input_schema', {}), separators=(',', ':'))}"
            for t in tools
        )
        extra = ("You act through tools. Reply with JSON: `text` (brief) and `tool_calls`, the tools to "
                 "run now in order (empty when you are done). Available tools:\n" + catalog)
        data, usage = await self._call(request, schema, "tool_turn", extra)
        calls = tuple(
            ToolCall(id=f"call_{uuid.uuid4().hex[:12]}", name=str(c.get("name")),
                     arguments=dict(c.get("arguments") or {}))
            for c in data.get("tool_calls") or [] if isinstance(c, dict) and c.get("name") in names
        )
        return ToolTurnResult(text=str(data.get("text", "")), tool_calls=calls, usage=usage)

    def warm_up(self) -> None:
        _claude()  # fail fast if the CLI is missing
        _effort_args()  # probe the CLI once now, not inside the game loop

    def is_api_error(self, exc: Exception) -> bool:
        return isinstance(exc, ClaudeCliError)

    def is_schema_too_large(self, exc: Exception) -> bool:
        return False

    async def aclose(self) -> None:
        sessions = list(self._sessions.values())
        self.new_chapter()
        await asyncio.gather(*(s.wait_closed() for s in sessions), return_exceptions=True)


class ClaudeCliTextCompleter:
    """`TextCompleter` (blocking prose in/out) over `claude -p`, for memory extraction."""

    def __init__(self, model: str) -> None:
        self.model = model

    def complete(self, system: str, user: str, max_tokens: int) -> str:
        import subprocess
        _CWD.mkdir(parents=True, exist_ok=True)
        args = [_claude(), "-p", "--model", self.model, "--tools", "", "--no-session-persistence",
                "--strict-mcp-config", "--setting-sources", "", "--output-format", "json",
                *_effort_args(), "--system-prompt", system[:_MAX_ARG]]
        out = subprocess.run(args, input=user.encode("utf-8"), capture_output=True, cwd=str(_CWD),
                             env=_env(), timeout=_TIMEOUT, check=False).stdout
        try:
            return str(json.loads(out).get("result", ""))
        except json.JSONDecodeError as exc:
            raise ClaudeCliError(f"unparseable claude output: {out[:300]!r}") from exc


def _render_turns(turns: tuple[Turn, ...]) -> str:
    """The conversation as one message (the CLI takes a single prompt)."""
    if len(turns) == 1 and isinstance(turns[0], UserTurn):
        return turns[0].text
    parts = []
    for turn in turns:
        if isinstance(turn, UserTurn):
            parts.append(f"[user]\n{turn.text}")
        elif isinstance(turn, AssistantTurn):
            calls = [{"name": c.name, "arguments": c.arguments} for c in turn.tool_calls]
            parts.append(f"[you, earlier]\n{turn.text}" + (f"\ntool_calls: {json.dumps(calls)}" if calls else ""))
        elif isinstance(turn, ToolResultsTurn):
            parts.append("[tool results]\n" + "\n".join(tool_outcome_json(o) for o in turn.outcomes))
    parts.append("[now] Continue from here.")
    return "\n\n".join(parts)


def _json_from_text(text: str) -> object:
    start, end = text.find("{"), text.rfind("}")
    if start < 0 or end <= start:
        return None
    try:
        return json.loads(text[start:end + 1])
    except json.JSONDecodeError:
        return None


def _log(entry: dict[str, object]) -> None:
    try:
        _LOG.parent.mkdir(parents=True, exist_ok=True)
        with _LOG.open("a", encoding="utf-8") as f:
            f.write(json.dumps(entry, ensure_ascii=False, default=str) + "\n")
    except OSError:
        pass


__all__ = ["ClaudeCliError", "ClaudeCliTextCompleter", "ClaudeCliWire"]
