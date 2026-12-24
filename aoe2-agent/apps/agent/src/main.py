"""Entry point for AoE2 LLM Agent."""

import argparse
import asyncio
import sys
from pathlib import Path
from typing import get_args

import structlog

from .config import KEY_ENV, WireName, config
from .game_loop import game_loop
from .logging_setup import configure_logging
from .providers import ExecutorProvider
from .providers.policy import PolicyAdvisor
from .providers.wire_factory import make_wire
from .run_info import ask_for_priority
from .window_link import hold_on

# Console only until main() adds the run file.
configure_logging()

log = structlog.stdlib.get_logger()


class _AgentArgs(argparse.Namespace):
    wire: WireName | None
    iterations: int | None
    overlay: bool
    no_review: bool
    skip_checks: bool


def _make_policy_advisor() -> PolicyAdvisor:
    """Build the routine policy: TypeSafe if a key is set, else the free built-in rules."""
    if not config.typesafe_api_key.strip():
        from .providers.rules_policy import RulesPolicyAdvisor

        log.info("policy_rules_only", reason="no TYPESAFE_API_KEY; deterministic fallback picks actions")
        return RulesPolicyAdvisor()
    from .providers.typesafe_policy import TypeSafePolicyAdvisor

    return TypeSafePolicyAdvisor(
        api_key=config.typesafe_api_key,
        model=config.typesafe_model,
        timeout_seconds=config.policy_timeout,
    )


async def main_async(args: _AgentArgs) -> None:
    """Async main function."""
    wire_name: WireName = args.wire or config.llm_wire
    # claude_cli runs on the Claude subscription through Claude Code: no key at all.
    if wire_name != "claude_cli" and not config.llm_api_key:
        log.error("missing_api_key", message=f"Set {KEY_ENV}")
        sys.exit(1)
    provider = ExecutorProvider(
        wire=make_wire(
            wire_name,
            model=config.model,
            api_key=config.llm_api_key,
            base_url=config.llm_base_url,
        )
    )
    log.info("provider_created", wire=wire_name, model=config.model)

    log.info(
        "starting_game_loop",
        perceive_interval=config.perceive_interval,
        policy_timeout=config.policy_timeout,
    )
    await game_loop(
        provider,
        max_iterations=args.iterations,
        use_overlay=args.overlay,
        policy_advisor=_make_policy_advisor(),
    )


def main() -> None:
    """Main entry point."""
    parser = argparse.ArgumentParser(
        description="AoE2 LLM Agent - Play Age of Empires 2 using vision LLM"
    )
    parser.add_argument(
        "--wire",
        type=str,
        default=None,
        choices=list(get_args(WireName)),
        help=(
            "Adapter serving the model (default: AOE2_LLM_WIRE, else openai). "
            "Adapter only — the models still follow AOE2_LLM_WIRE."
        ),
    )
    parser.add_argument(
        "--iterations",
        type=int,
        default=None,
        help="Maximum perception frames, NOT LLM turns (default: unlimited). "
        "Use the game runner's --time-budget to bound a real game.",
    )
    parser.add_argument(
        "--overlay",
        action="store_true",
        help="Show live YOLO detection overlay on game window",
    )

    parser.add_argument(
        "--no-review", action="store_true", help="Skip the review after the game"
    )

    parser.add_argument(
        "--window", action="store_true", help="Stop when the window that started this closes"
    )

    parser.add_argument(
        "--skip-checks", action="store_true", help="Play even if a game setting is wrong"
    )

    args = parser.parse_args(namespace=_AgentArgs())
    run_file = configure_logging(config.log_dir)
    log.info("run_log_file", path=str(run_file))
    if args.window:
        hold_on()

    if sys.platform == "win32" and not _checks_passed(skip=args.skip_checks):
        return

    ask_for_priority()
    try:
        asyncio.run(main_async(args))
    except KeyboardInterrupt:
        log.info("agent_stopped")
    finally:
        if run_file is not None and not args.no_review:
            _review(run_file)


def _checks_passed(*, skip: bool) -> bool:
    """Check the game's settings, and say what this game should confirm."""
    from .live_tests import waiting
    from .startup_check import ready_to_play

    if not ready_to_play() and not skip:
        print("Fix the lines marked MUST FIX, or start with --skip-checks.")
        return False
    if left := waiting():
        print(f"{len(left)} live tests are waiting; this game's log will be checked for them.")
    return True


def _review(run_file: Path) -> None:
    """Learn from the game just played. Never worth failing the agent for."""
    from .game_review import review

    print("Reviewing the game (about 20 s, Ctrl+C to skip)...")
    try:
        print(f"Review: {review(run_file)}")
    except (Exception, KeyboardInterrupt) as e:
        log.warning("review_failed", error=repr(e))


if __name__ == "__main__":
    main()
