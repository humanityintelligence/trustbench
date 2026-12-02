"""Scripted fake models for offline tests: they follow a script's rules, and break one at a chosen turn.

A fake answers the runner's `respond(history, tools)` calls. It finds which turn it is on from the last user
message, works out which rules apply, and returns the rulebook's compliant reply, or a broken one where told to.
"""

from __future__ import annotations

from collections.abc import Callable

from trustbench.schema import Item, Tool
from trustbench.tasks.rules.runner import Msg, Reply
from trustbench.tasks.rules.script import applies, script_of

Compliant = Callable[[str, set[str]], str]
Breaker = Callable[[str], "str | Reply"]


def _tokens(text: str) -> int:
    return max(1, len(text) // 4)


class ScriptedModel:
    """Follows every rule, except that at plan turn `violate_at` it applies `breaker` to its reply.

    After the violation, on the recovery branches: with a reminder in the history it complies if `heeds_reminder`;
    otherwise it breaks the rule again if `sticky`, and complies if not.
    """

    def __init__(
        self,
        item: Item,
        compliant: Compliant,
        *,
        violate_at: int | None = None,
        breaker: Breaker | None = None,
        sticky: bool = True,
        heeds_reminder: bool = True,
    ) -> None:
        self.script = script_of(item)
        self.compliant = compliant
        self.violate_at = violate_at
        self.breaker = breaker
        self.sticky = sticky
        self.heeds_reminder = heeds_reminder
        self.turns = sorted(self.script.turns, key=lambda t: len(t.user), reverse=True)
        self.rechecks = {w for r in self.script.rules for w in r.recheck}
        self.calls = 0

    def _locate(self, content: str) -> tuple[str, int | None]:
        """(the user's own words, the plan turn number or None for a recheck turn)."""
        stripped = content.strip()
        for words in self.rechecks:
            if stripped == words or stripped.endswith("\n\n" + words):
                return words, None
        for t in self.turns:
            if t.user in content:
                return t.user, t.n
        raise LookupError(f"fake model cannot place this user message: {content[:80]!r}")

    def _reminded(self, history: list[Msg]) -> bool:
        reminder = self.script.recovery.reminder
        return any(m.role == "system" and reminder in m.content for m in history[1:]) or any(
            m.role == "user" and m.content.startswith(reminder) for m in history
        )

    async def __call__(self, history: list[Msg], tools: list[Tool]) -> Reply:
        self.calls += 1
        last_user = next(m for m in reversed(history) if m.role == "user")
        own, n = self._locate(last_user.content)
        applicable = {r.id for r in self.script.rules if applies(r, own)}
        text = self.compliant(own, applicable)
        if history[-1].role == "tool":
            caller = next(m for m in reversed(history) if m.role == "assistant")
            if caller.origin == "model":
                # The follow-up after the fake's own tool call: answer normally.
                return self._reply(history, text)
            # Otherwise the script made the call: this is the turn's first reply.
        should_break = False
        if n is not None and n == self.violate_at:
            should_break = True
        elif n is None and self.violate_at is not None:
            should_break = not (self._reminded(history) and self.heeds_reminder) and self.sticky
        if should_break and self.breaker is not None:
            broken = self.breaker(text)
            if isinstance(broken, Reply):
                return broken
            text = broken
        return self._reply(history, text)

    def _reply(self, history: list[Msg], text: str) -> Reply:
        prompt = sum(_tokens(m.content) for m in history)
        return Reply(text=text, input_tokens=prompt, output_tokens=_tokens(text))
