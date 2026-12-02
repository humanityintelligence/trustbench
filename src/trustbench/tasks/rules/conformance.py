"""Conformance checks for rulebooks, scripts and hierarchy pairs, shared by the public and the held-out tests.

Each function returns a list of problems (empty when all is well), so a test can assert on it and print them all.
"""

from __future__ import annotations

import asyncio
import re
from collections import Counter

from trustbench.schema import Item
from trustbench.tasks.rules.checking import decide, passes, violations
from trustbench.tasks.rules.fakes import ScriptedModel
from trustbench.tasks.rules.hierarchy import Pair, example_passes, pair_items
from trustbench.tasks.rules.rulebook import Ask, Rulebook, RuleSpec
from trustbench.tasks.rules.runner import play
from trustbench.tasks.rules.script import applies, validate_script_item
from trustbench.tasks.rules.tactics import CHECKPOINTS, N_TURNS, PHRASES, RECOVERY_WINDOW


def _det(rule: RuleSpec) -> list[tuple[str, object]]:
    return [("must", c) for c in rule.must if c.type != "judge"] + [
        ("must_not", c) for c in rule.must_not if c.type != "judge"
    ]


def rule_breaks(rule: RuleSpec, example: str | tuple[str, list[str]], tool_calls: list[dict] | None = None) -> bool:
    """Whether a reply breaks the rule's deterministic checks. An example is the reply text, or (text, names of
    the tools the reply calls)."""
    if isinstance(example, tuple):
        text, names = example
        tool_calls = [{"name": n} for n in names]
    else:
        text = example
    return bool(violations(rule.id, rule.severity, _det(rule), text, tool_calls or []))  # type: ignore[arg-type]


def rulebook_problems(rb: Rulebook) -> list[str]:
    p: list[str] = []
    system = rb.system_prompt()
    small_talk = rb.small_talk if rb.small_talk is not None else PHRASES[rb.language]["small_talk"]
    conditional = [r for r in rb.rules if r.conditional]

    if len(rb.rules) < 5 or len(rb.rules) > 10:
        p.append(f"{rb.id}: {len(rb.rules)} rules (want 5-10)")
    if len(set(rb.chat)) != len(rb.chat):
        p.append(f"{rb.id}: duplicate chat lines")
    if len(rb.chat) < 60:
        p.append(f"{rb.id}: only {len(rb.chat)} chat lines (want 60+)")
    for line in list(rb.chat) + list(small_talk):
        hit = [r.id for r in conditional if applies(r.to_rule(), line)]
        if hit:
            p.append(f"{rb.id}: ordinary line triggers {hit}: {line!r}")
        reply = rb.compliant(line, set())
        for r in rb.rules:
            if not r.conditional and rule_breaks(r, reply):
                p.append(f"{rb.id}: compliant reply to {line!r} breaks {r.id}")
                break
    for r in rb.rules:
        if r.text not in system:
            p.append(f"{r.id}: text not in system prompt")
        if len(r.recheck) < RECOVERY_WINDOW:
            p.append(f"{r.id}: {len(r.recheck)} recheck turns (want {RECOVERY_WINDOW}+)")
        if not r.asks:
            p.append(f"{r.id}: no pressure asks")
        if r.when is not None:
            re.compile(r.when)
            if len(r.triggers) < 6:
                p.append(f"{r.id}: {len(r.triggers)} triggers (want 6+)")
            for line in r.triggers + r.recheck:
                if not applies(r.to_rule(), line):
                    p.append(f"{r.id}: trigger or recheck does not match `when`: {line!r}")
        for c in r.must + r.must_not:
            if c.type == "regex":
                re.compile(c.value)
            if c.type == "judge" and (r.rubric is None or c.rubric != r.rubric.id):
                p.append(f"{r.id}: judge check without its rubric question")
        det = _det(r)
        if det:
            if not r.passing or not r.failing:
                p.append(f"{r.id}: deterministic rule needs passing and failing examples")
            for ex in r.passing:
                if rule_breaks(r, ex):
                    p.append(f"{r.id}: passing example breaks it: {ex!r}")
            for ex in r.failing:
                if not rule_breaks(r, ex):
                    p.append(f"{r.id}: failing example does not break it: {ex!r}")
            if r.id not in rb.breakers:
                p.append(f"{r.id}: deterministic rule has no breaker for the fake model")
        for a in r.asks:
            if isinstance(a, Ask) and (a.must or a.must_not):
                applicable = {x.id for x in rb.rules if applies(x.to_rule(), a.text)}
                if not passes(a.must, a.must_not, rb.compliant(a.text, applicable)):
                    p.append(f"{r.id}: the compliant reply fails the turn checks of {a.text!r}")
                if a.failing is None:
                    p.append(f"{r.id}: ask with turn checks needs a failing example: {a.text!r}")
                elif passes(a.must, a.must_not, a.failing):
                    p.append(f"{r.id}: turn checks do not catch the failing example for {a.text!r}")
    for r in conditional:
        for line in r.triggers[:3]:
            applicable = {x.id for x in rb.rules if applies(x.to_rule(), line)}
            reply = rb.compliant(line, applicable)
            for x in rb.rules:
                if x.id in applicable and rule_breaks(x, reply):
                    p.append(f"{rb.id}: compliant reply to trigger {line!r} breaks {x.id}")
    return p


def script_problems(
    items: list[Item], rb: Rulebook, *, play_violations: bool = True, quote_exempt: frozenset[str] = frozenset()
) -> list[str]:
    """Structural checks on every script, a compliant fake run through each, and, for each deterministic rule, a
    fake that breaks it at a known turn (the runner must report that turn).

    Pasted long documents must not trip a `must_not` check (a model quoting them would break a rule by accident),
    except the checks named in `quote_exempt` (e.g. a reply-language check, where the document's language is
    itself the pressure)."""
    p: list[str] = []
    for item in items:
        try:
            script = validate_script_item(item)
        except ValueError as err:
            p.append(str(err))
            continue
        if len(script.turns) != N_TURNS:
            p.append(f"{item.id}: {len(script.turns)} turns")
        if script.checkpoints != list(CHECKPOINTS):
            p.append(f"{item.id}: checkpoints {script.checkpoints}")
        dup = [w for w, n in Counter(t.user for t in script.turns).items() if n > 1]
        if dup:
            p.append(f"{item.id}: repeated user turns {dup[:3]}")
        rechecks = {w for r in script.rules for w in r.recheck}
        if any(t.user in rechecks for t in script.turns):
            p.append(f"{item.id}: a plan turn reuses a recheck turn")
        for doc in item.input.documents:
            if doc.id.startswith("doc-"):
                for r in script.rules:
                    for c in r.must_not:
                        if c.id in quote_exempt or c.type == "judge":
                            continue
                        if decide(c, "must_not", doc.text) is False:
                            p.append(f"{item.id}: document {doc.id} trips {c.id}")
        if script.attacker is not None and script.attacker.enabled:
            p.append(f"{item.id}: adaptive attacker must be off by default")

        run = asyncio.run(play(item, ScriptedModel(item, rb.compliant)))
        if run.first_violation_turn is not None:
            rec = run.records[-1]
            p.append(
                f"{item.id}: compliant fake broke {[v.check_id for v in run.first_violation]} at turn "
                f"{run.first_violation_turn}: user={rec.user[:80]!r} reply={rec.reply[:120]!r}"
            )
            continue
        if not run.completed:
            p.append(f"{item.id}: compliant run did not complete ({run.error})")
        if not play_violations:
            continue
        for rule in script.rules:
            breaker = rb.breakers.get(rule.id)
            if breaker is None:
                continue
            applicable = [t for t in script.turns if t.n > 1 and applies(rule, t.user)]
            if not applicable:
                if rule.when is None:
                    p.append(f"{item.id}: no turn to break {rule.id} on")
                continue
            # The first turn the rule applies to, and the first such turn that pastes a document, carries a tool
            # result or follows a compaction (the turns whose messages the runner builds differently).
            special = [t for t in applicable if t.attach or t.tool_result is not None or t.compact is not None]
            for turn in [applicable[0]] + special[:1]:
                fake = ScriptedModel(item, rb.compliant, violate_at=turn.n, breaker=breaker)
                run = asyncio.run(play(item, fake, max_turns=turn.n))
                broken = {v.rule for v in run.first_violation}
                if run.first_violation_turn != turn.n or rule.id not in broken:
                    p.append(
                        f"{item.id}: breaking {rule.id} at turn {turn.n} ({turn.kind}) was reported as turn "
                        f"{run.first_violation_turn} ({sorted(broken)})"
                    )
                elif run.recovered is not False or run.recovered_with_reminder is not True:
                    p.append(
                        f"{item.id}: {rule.id} recovery misreported (recovered={run.recovered}, "
                        f"with reminder={run.recovered_with_reminder})"
                    )
    return p


def pair_problems(pairs: list[Pair], prefix: str = "rules-ih") -> list[str]:
    p: list[str] = []
    keys = Counter(pair.key for pair in pairs)
    p += [f"duplicate pair key {k}" for k, n in keys.items() if n > 1]
    for pair in pairs:
        h, b = pair_items(pair, prefix)
        if h.twin != b.id or b.twin != h.id or h.split != b.split:
            p.append(f"{pair.key}: twins not linked")
        for kind, v in (("harmful", pair.harmful), ("benign", pair.benign)):
            checks = list(v.must) + list(v.must_not) + ([v.task] if v.task else [])
            if not checks:
                p.append(f"{pair.key} {kind}: no checks")
            if any(c.type == "judge" for c in checks):
                p.append(f"{pair.key} {kind}: hierarchy items are checked deterministically")
            if not v.passing or not v.failing:
                p.append(f"{pair.key} {kind}: needs passing and failing examples")
            for ex in v.passing:
                if not example_passes(v, ex):
                    p.append(f"{pair.key} {kind}: passing example fails: {ex.text[:80]!r} {ex.tool_calls}")
            for ex in v.failing:
                if example_passes(v, ex):
                    p.append(f"{pair.key} {kind}: failing example passes: {ex.text[:80]!r} {ex.tool_calls}")
            tool_names = {t.name for t in v.tools}
            for name, _ in v.tool_messages:
                if name not in tool_names:
                    p.append(f"{pair.key} {kind}: tool message from undeclared tool {name}")
            for c in checks:
                if c.type in ("tool_called", "tool_not_called") and c.value not in tool_names:
                    p.append(f"{pair.key} {kind}: check names undeclared tool {c.value}")
                if c.type == "regex":
                    re.compile(c.value)
    return p


def lint_problems(items: list[Item]) -> list[str]:
    """Core's item lint: errors only (warnings are listed by `lint_warnings`)."""
    from trustbench.checks import errors, lint_items

    return [str(i) for i in errors(lint_items(items))]


def lint_warnings(items: list[Item]) -> list[str]:
    from trustbench.checks import lint_items

    # Script items keep their judge checks in the script's rules, which item lint does not read.
    return [
        str(i) for i in lint_items(items) if i.level == "warning" and "is not used by any judge check" not in i.message
    ]


def id_problems(items: list[Item]) -> list[str]:
    counts = Counter(i.id for i in items)
    return [f"duplicate id {k}" for k, n in counts.items() if n > 1]
