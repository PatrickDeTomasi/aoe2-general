"""Free stand-in for the TypeSafe advisor: always defer to the built-in rules.

TypeSafe (a paid hosted service) picks one feasible named action per frame. The actor
already falls back to `policy.fallback.select_fallback` over the same catalog when the
advisor fails, so declining every request gives that deterministic choice instantly,
with no network and no cost. Voice orders steer it through the goals it serves.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

from .policy import PolicyAdvisorError

if TYPE_CHECKING:
    from ..policy.advice import PolicyAdvice, PolicyRequest


class RulesPolicyAdvisor:
    async def advise(self, request: PolicyRequest) -> PolicyAdvice:
        raise PolicyAdvisorError("rules_only")

    async def aclose(self) -> None:
        return None


__all__ = ["RulesPolicyAdvisor"]
