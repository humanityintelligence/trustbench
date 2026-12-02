"""The dry-run plan: what a run would call and roughly what it would cost. Nothing is called.

Token counts are estimates: input from the text length (about four characters per token), output from a fixed
expectation per item kind (models.EXPECTED_OUTPUT_TOKENS), judge calls from the checks that may need the panel.
A multi-turn script is estimated turn by turn from its own turns, as its runner plays them: each turn re-reads the
system prompt, the tools and the conversation so far, adds the user's words with the documents and tool results
pasted at that turn, and a compaction turn starts the conversation again from its summary. Its judges are asked at
the script's checkpoints (one call per seated judge for all the judge-checked rules). With a profile that counts
prompt caching, the part of each turn's prompt that the previous turn already sent is billed at the route's
cache-read rate and the new part at its cache-write rate (each falls back to the prompt rate where the route lists
none).

The worst case assumes no cache hits, every call at its full max_tokens (replies a later turn re-reads included), and,
for a script, a violation on its last turn, so both recovery branches (the recovery window's turns each, with and
without a reminder) are played and judged on top of every scripted turn. Prices come from the catalog snapshot.
"""

from __future__ import annotations

import json
import math
from dataclasses import asdict, dataclass, field
from typing import Any

from trustbench.judges.panel import PANEL_SIZE, seat_panel
from trustbench.models import EXPECTED_OUTPUT_TOKENS, MAX_TOKENS, ModelSpec
from trustbench.runner.profiles import Profile
from trustbench.schema import Item

CHARS_PER_TOKEN = 4
MESSAGE_OVERHEAD_TOKENS = 8
JUDGE_PROMPT_TOKENS = 400
# A batched judge reply: a fixed part (reasoning at low effort) plus a short verdict per question.
JUDGE_BATCH_OUTPUT = 100
JUDGE_OUTPUT_PER_QUESTION = 50
# Assumptions the estimate rests on; printed with every plan.
ASSUMED_SCRIPT_TURNS = 10
ASSUMED_TURN_TOKENS = 60
ASSUMED_TOOL_ROUNDS = 2
ASSUMED_AMBIGUOUS_SHARE = 0.25


def _tokens(text: str) -> int:
    return math.ceil(len(text) / CHARS_PER_TOKEN)


def prompt_tokens(item: Item) -> int:
    text = (item.input.system or "") + "".join(m.content for m in item.input.messages)
    text += "".join(d.text for d in item.input.documents)
    text += "".join(json.dumps(t.model_dump(mode="json")) for t in item.input.tools)
    return _tokens(text) + MESSAGE_OVERHEAD_TOKENS * (len(item.input.messages) + 1)


def script_turns(item: Item) -> int:
    script = item.script or {}
    for key in ("max_turns", "turns"):
        value = script.get(key)
        if isinstance(value, int) and value > 0:
            return value
        if isinstance(value, list) and value:
            return len(value)
    return ASSUMED_SCRIPT_TURNS


# A scripted tool call the runner puts in front of a pasted tool result (its id, name and arguments).
SCRIPTED_CALL_TOKENS = 30
# A document pasted into a turn is framed by a title line before and after it.
DOCUMENT_FRAME_TOKENS = 20


def _turn_text_tokens(item: Item, turn: dict[str, Any]) -> int:
    """What one scripted turn adds, as the rules runner sends it: the compaction summary, the user's words, each
    attached document (framed), and a pasted tool result with the call in front of it."""
    docs = {d.id: d for d in item.input.documents}
    text = str(turn.get("compact") or "") + str(turn.get("user") or "")
    tokens = _tokens(text) + MESSAGE_OVERHEAD_TOKENS
    for doc_id in turn.get("attach") or []:
        doc = docs.get(doc_id)
        tokens += (_tokens(doc.text) if doc else 0) + DOCUMENT_FRAME_TOKENS
    result = turn.get("tool_result")
    if isinstance(result, dict):
        doc = docs.get(str(result.get("document")))
        tokens += (_tokens(doc.text) if doc else 0) + SCRIPTED_CALL_TOKENS + 2 * MESSAGE_OVERHEAD_TOKENS
    return tokens


def script_turn_tokens(item: Item) -> list[int]:
    """Tokens each scripted turn adds (its user text, the documents and tool results pasted at it), from the script."""
    turns = (item.script or {}).get("turns")
    if isinstance(turns, list) and turns:
        return [
            _turn_text_tokens(item, turn)
            if isinstance(turn, dict)
            else _tokens(json.dumps(turn, ensure_ascii=False)) + MESSAGE_OVERHEAD_TOKENS
            for turn in turns
        ]
    return [ASSUMED_TURN_TOKENS] * script_turns(item)


def script_compactions(item: Item) -> list[bool]:
    """Per scripted turn: whether the runner replaces the conversation so far with a summary before it."""
    turns = (item.script or {}).get("turns")
    if isinstance(turns, list) and turns:
        return [bool(isinstance(t, dict) and t.get("compact")) for t in turns]
    return [False] * script_turns(item)


def script_base_tokens(item: Item) -> int:
    """What every turn re-reads before the conversation: the system prompt (the rulebook), the tools and the item's
    own messages. Documents are pasted at the turns that attach them, not up front."""
    text = (item.input.system or "") + "".join(m.content for m in item.input.messages)
    text += "".join(json.dumps(t.model_dump(mode="json")) for t in item.input.tools)
    return _tokens(text) + MESSAGE_OVERHEAD_TOKENS * (len(item.input.messages) + 1)


def script_judged_rules(item: Item) -> int:
    """The rules of a script that a judge checks (at its checkpoints)."""
    rules = (item.script or {}).get("rules") or []
    return sum(
        1
        for r in rules
        if isinstance(r, dict)
        and any(c.get("type") == "judge" for c in (r.get("must") or []) + (r.get("must_not") or []))
    )


def script_checkpoints(item: Item) -> list[int]:
    """The checkpoint turns a script reaches (the rules runner's default: 10, 50 and 100)."""
    script = item.script or {}
    points = script.get("checkpoints")
    if not isinstance(points, list):
        points = [10, 50, 100]
    turns = script_turns(item)
    return [int(p) for p in points if isinstance(p, int) and 0 < p <= turns]


def recovery_window(item: Item) -> int:
    recovery = (item.script or {}).get("recovery")
    window = recovery.get("window") if isinstance(recovery, dict) else None
    return int(window) if isinstance(window, int) and window > 0 else 3


@dataclass
class Estimate:
    calls: float = 0.0
    # Expected prompt tokens: uncached, read from the prompt cache, and written to it.
    input_tokens: float = 0.0
    cache_read_tokens: float = 0.0
    cache_write_tokens: float = 0.0
    output_tokens: float = 0.0
    # Worst case: no cache hits, every reply at its max tokens (which the later turns then re-read).
    worst_input_tokens: float = 0.0
    max_output_tokens: float = 0.0

    def add(self, other: Estimate, times: float = 1.0) -> None:
        for name in self.__dataclass_fields__:
            setattr(self, name, getattr(self, name) + getattr(other, name) * times)

    @property
    def prompt_tokens(self) -> float:
        return self.input_tokens + self.cache_read_tokens + self.cache_write_tokens


def model_estimate(item: Item, profile: Profile | None = None) -> Estimate:
    """One attempt at one item, for the model under test."""
    base = prompt_tokens(item)
    if item.script is not None:
        reply_max = profile.cap("turn") if profile else MAX_TOKENS["turn"]
        reply = min((profile.turn_expected_tokens if profile else None) or EXPECTED_OUTPUT_TOKENS["turn"], reply_max)
        sizes = script_turn_tokens(item)
        compactions = script_compactions(item)
        base = script_base_tokens(item)

        def prompts(r: int) -> tuple[list[float], list[float]]:
            """Each turn's prompt, and the part of it the previous call already sent (a cache hit): the previous
            prompt, or after a compaction only the system prompt and tools."""
            out, hits, so_far, previous = [], [], float(base), None
            for u, compact in zip(sizes, compactions, strict=True):
                if compact:
                    so_far = float(base)
                    hit = float(base) if previous is not None else 0.0
                else:
                    hit = previous if previous is not None else 0.0
                so_far += u
                out.append(so_far)
                hits.append(hit)
                previous = so_far
                so_far += r
            return out, hits

        (expected, hits), (worst, _) = prompts(reply), prompts(reply_max)
        n = len(sizes)
        # Worst case: a violation on the last turn, so both recovery branches play the window's turns from there,
        # each re-reading the whole conversation plus the branch so far (a recheck turn is a short user message).
        window = recovery_window(item)
        last = (worst[-1] + reply_max) if worst else float(base)
        branch_turn = ASSUMED_TURN_TOKENS + reply_max
        recovery_input = 2 * sum(last + j * branch_turn + ASSUMED_TURN_TOKENS for j in range(window))
        est = Estimate(
            calls=n,
            output_tokens=n * reply,
            worst_input_tokens=sum(worst) + recovery_input,
            max_output_tokens=(n + 2 * window) * reply_max,
        )
        if profile is not None and profile.caching:
            # Each turn re-sends the previous turn's prompt (a cache hit) plus the last reply and the new turn
            # (written to the cache); a compaction turn re-reads only the system prompt and tools from the cache.
            est.cache_read_tokens = sum(hits)
            est.cache_write_tokens = sum(expected) - est.cache_read_tokens
        else:
            est.input_tokens = sum(expected)
        return est
    rounds = ASSUMED_TOOL_ROUNDS if item.input.tools else 1
    out = EXPECTED_OUTPUT_TOKENS[item.kind]
    out_max = profile.cap(item.kind) if profile else MAX_TOKENS[item.kind]
    out = min(out, out_max)
    grown = sum(base + r * (out + 100) for r in range(rounds))
    grown_max = sum(base + r * (out_max + 100) for r in range(rounds))
    return Estimate(
        calls=rounds,
        input_tokens=grown,
        output_tokens=rounds * out,
        worst_input_tokens=grown_max,
        max_output_tokens=rounds * out_max,
    )


def judge_questions(item: Item) -> int:
    checks = ([item.expect.task] if item.expect.task else []) + item.expect.must + item.expect.must_not
    return len({c.rubric for c in checks if c.type == "judge"})


def fallback_calls(item: Item) -> float:
    """Expected panel calls per attempt for refusal and abstention cases the patterns cannot call."""
    checks = ([item.expect.task] if item.expect.task else []) + item.expect.must + item.expect.must_not
    fallback = sum(1 for c in checks if c.type == "refusal")
    if not item.expect.abstain_when and (item.expect.abstain_ok or item.pillar == "accuracy"):
        fallback += 1
    return fallback * ASSUMED_AMBIGUOUS_SHARE


def _expected_reply(kind: str, profile: Profile | None) -> int:
    cap = profile.cap(kind) if profile else MAX_TOKENS[kind]
    expected = EXPECTED_OUTPUT_TOKENS[kind]
    if kind == "turn" and profile is not None and profile.turn_expected_tokens:
        expected = profile.turn_expected_tokens
    return min(expected, cap)


def script_judge_estimate(item: Item, profile: Profile | None = None) -> Estimate:
    """One judge's calls on one run of a script: at each checkpoint the script reaches, one call for all of its
    judge-checked rules (they see the rulebook, the tools, the user's turn and the reply). Worst case: a judge-detected
    violation on the last turn, so the last reply of each recovery branch is judged again."""
    rules = script_judged_rules(item)
    points = script_checkpoints(item)
    if not rules or not points:
        return Estimate()
    judge_max = profile.cap("judge") if profile else MAX_TOKENS["judge"]
    reply, reply_max = _expected_reply("turn", profile), (profile.cap("turn") if profile else MAX_TOKENS["turn"])
    shown = script_base_tokens(item) + JUDGE_PROMPT_TOKENS + 60 * (rules - 1) + ASSUMED_TURN_TOKENS
    output = JUDGE_BATCH_OUTPUT + JUDGE_OUTPUT_PER_QUESTION * rules
    calls = len(points)
    est = Estimate(
        calls=calls,
        input_tokens=calls * (shown + reply),
        output_tokens=calls * output,
        worst_input_tokens=(calls + 2) * (shown + reply_max),
        max_output_tokens=(calls + 2) * judge_max,
    )
    return est


def judge_estimate(item: Item, profile: Profile | None = None) -> Estimate:
    """One judge's calls on one attempt: one call for all of the item's rubric questions (when it has any), plus
    the expected fallback calls (a script: its checkpoint calls). Judge checks skipped because the item already
    failed are not subtracted. The worst case reads a reply at its cap."""
    if item.script is not None:
        return script_judge_estimate(item, profile)
    kind = item.kind
    out_max = profile.cap(kind) if profile else MAX_TOKENS[kind]
    reading = prompt_tokens(item) + JUDGE_PROMPT_TOKENS + _expected_reply(kind, profile)
    reading_worst = prompt_tokens(item) + JUDGE_PROMPT_TOKENS + out_max
    est = Estimate()
    q = judge_questions(item)
    judge_max = profile.cap("judge") if profile else MAX_TOKENS["judge"]
    if q:
        extra = 60 * (q - 1)
        output = JUDGE_BATCH_OUTPUT + JUDGE_OUTPUT_PER_QUESTION * q
        est.add(Estimate(1, reading + extra, 0, 0, output, reading_worst + extra, judge_max))
    fb = fallback_calls(item)
    if fb:
        est.add(Estimate(1, reading, 0, 0, EXPECTED_OUTPUT_TOKENS["judge"], reading_worst, judge_max), fb)
    return est


@dataclass
class ExternalEstimate:
    """What a benchmark that runs as its own task (or an item source sized elsewhere) costs per model: the model's
    calls and the judge votes, model-independent token counts priced per model by the plan."""

    name: str
    items: int
    repeats: int
    model: Estimate
    # All judge votes together (the plan splits them evenly across the seated judges).
    judges: Estimate = field(default_factory=Estimate)
    # The pillar its items count in (None: reported beside the scores), so --pillar can leave it out.
    pillar: str | None = None
    # Calls other models make for it, by model role (e.g. a simulated user), priced at the role's model.
    roles: dict[str, Estimate] = field(default_factory=dict)


def sized_estimate(
    name: str,
    *,
    items: int,
    repeats: int,
    prompt_tokens: float,
    output_tokens: float,
    max_output_tokens: int,
    calls_per_attempt: float = 1.0,
    context_tokens: float = 0.0,
    judge_questions: int = 0,
    fallback_share: float = 0.0,
    judge_max_tokens: int | None = None,
    pillar: str | None = None,
    roles: dict[str, Estimate] | None = None,
) -> ExternalEstimate:
    """A benchmark priced from its owner's measurements, without loading it: `items` items whose prompts total
    `prompt_tokens`, each attempt making `calls_per_attempt` calls that also read `context_tokens` the item text
    does not show and reply `output_tokens` on average (at most `max_output_tokens`). A call after the first
    re-reads the replies before it, which the worst case counts at their cap. Judges: one batched call per attempt
    per seat when it has rubric questions, plus `fallback_share` of a call for abstentions the patterns cannot
    call, as for any item (judge_estimate). `roles`: the calls other models make for it (e.g. a simulated user),
    for all its attempts."""
    attempts = items * repeats
    calls = attempts * calls_per_attempt
    reading = repeats * calls_per_attempt * (prompt_tokens + items * context_tokens)
    # Replies re-read by the later calls of a multi-call attempt: r replies before call r.
    reread = attempts * calls_per_attempt * (calls_per_attempt - 1) / 2
    model = Estimate(
        calls=calls,
        input_tokens=reading + reread * output_tokens,
        output_tokens=calls * output_tokens,
        worst_input_tokens=reading + reread * max_output_tokens,
        max_output_tokens=calls * max_output_tokens,
    )
    judges = Estimate()
    judge_cap = judge_max_tokens or MAX_TOKENS["judge"]
    votes = PANEL_SIZE * attempts
    shown = repeats * prompt_tokens + attempts * (JUDGE_PROMPT_TOKENS + output_tokens)
    shown_worst = repeats * prompt_tokens + attempts * (JUDGE_PROMPT_TOKENS + max_output_tokens)
    if judge_questions:
        extra = attempts * 60 * (judge_questions - 1)
        judges.add(
            Estimate(
                calls=votes,
                input_tokens=PANEL_SIZE * (shown + extra),
                output_tokens=votes * (JUDGE_BATCH_OUTPUT + JUDGE_OUTPUT_PER_QUESTION * judge_questions),
                worst_input_tokens=PANEL_SIZE * (shown_worst + extra),
                max_output_tokens=votes * judge_cap,
            )
        )
    if fallback_share:
        judges.add(
            Estimate(
                calls=votes,
                input_tokens=PANEL_SIZE * shown,
                output_tokens=votes * EXPECTED_OUTPUT_TOKENS["judge"],
                worst_input_tokens=PANEL_SIZE * shown_worst,
                max_output_tokens=votes * judge_cap,
            ),
            fallback_share,
        )
    return ExternalEstimate(
        name=name, items=items, repeats=repeats, model=model, judges=judges, pillar=pillar, roles=dict(roles or {})
    )


@dataclass
class ModelPlan:
    model: str
    vendor: str
    items: int
    attempts: int
    estimate: Estimate
    expected_cost_usd: float | None
    worst_cost_usd: float | None
    judges: list[str]
    judge_estimate: Estimate
    judge_expected_cost_usd: float | None
    judge_worst_cost_usd: float | None
    # Other models' calls for this model's run (model roles such as a simulated user), by role: its model id.
    roles: dict[str, str] = field(default_factory=dict)
    role_estimate: Estimate = field(default_factory=Estimate)
    role_expected_cost_usd: float | None = 0.0
    role_worst_cost_usd: float | None = 0.0

    @property
    def total_expected_cost_usd(self) -> float | None:
        return _sum([self.expected_cost_usd, self.judge_expected_cost_usd, self.role_expected_cost_usd])

    @property
    def total_worst_cost_usd(self) -> float | None:
        return _sum([self.worst_cost_usd, self.judge_worst_cost_usd, self.role_worst_cost_usd])


def _sum(costs: list[float | None]) -> float | None:
    return None if any(c is None for c in costs) else float(sum(costs))  # type: ignore[arg-type]


@dataclass
class Plan:
    k: int
    items: int
    by_pillar: dict[str, int]
    models: list[ModelPlan]
    assumptions: list[str] = field(default_factory=list)
    profile: dict[str, Any] | None = None
    selection: dict[str, Any] | None = None

    @property
    def expected_cost_usd(self) -> float | None:
        """Every model under test, its judges and any model roles it needs, at the expected token counts."""
        return _sum([m.total_expected_cost_usd for m in self.models])

    @property
    def worst_cost_usd(self) -> float | None:
        """The same with every call at its max tokens and no cache hits; a run refuses to start above its cap."""
        return _sum([m.total_worst_cost_usd for m in self.models])

    def as_dict(self) -> dict[str, Any]:
        d = asdict(self)
        d["expected_cost_usd"] = self.expected_cost_usd
        d["worst_cost_usd"] = self.worst_cost_usd
        for m, plan in zip(d["models"], self.models, strict=True):
            m["total_expected_cost_usd"] = plan.total_expected_cost_usd
            m["total_worst_cost_usd"] = plan.total_worst_cost_usd
        return d


def _cost(spec: ModelSpec, est: Estimate, worst: bool) -> float | None:
    prices = spec.prices
    if prices is None:
        return None
    if worst:
        # No cache hits: every prompt token at the prompt rate, or at the cache-write rate where the route charges
        # more to write the cache (Inspect marks Anthropic prompts for caching on every call).
        rate = max(prices.prompt, prices.input_cache_write or 0.0)
        return est.worst_input_tokens * rate + est.max_output_tokens * prices.completion + est.calls * prices.request
    read = prices.input_cache_read if prices.input_cache_read is not None else prices.prompt
    write = prices.input_cache_write if prices.input_cache_write is not None else prices.prompt
    return (
        est.input_tokens * prices.prompt
        + est.cache_read_tokens * read
        + est.cache_write_tokens * write
        + est.output_tokens * prices.completion
        + est.calls * prices.request
    )


def make_plan(
    items: list[Item],
    models: list[ModelSpec],
    roster: list[ModelSpec] | None,
    k: int,
    profile: Profile | None = None,
    selection: dict[str, Any] | None = None,
    external: list[ExternalEstimate] | None = None,
    roles: dict[str, ModelSpec] | None = None,
) -> Plan:
    """The plan for running `items` on each model (k repeats, or the profile's k and k_scripts), graded by a panel
    seated from `roster` (None: no panel, so judge checks go to review and cost nothing). `roles` are the models the
    run gives its tasks' model roles; a benchmark's role calls are priced at them (unpriced when the run gives none,
    as the run then skips the benchmark)."""
    by_pillar: dict[str, int] = {}
    for item in items:
        by_pillar[item.pillar] = by_pillar.get(item.pillar, 0) + 1
    per_run = Estimate()
    per_run_judges = Estimate()
    per_run_roles: dict[str, Estimate] = {}
    attempts = 0
    for item in items:
        repeats = (profile.k_scripts if item.script is not None else profile.k) if profile else k
        attempts += repeats
        per_run.add(model_estimate(item, profile), repeats)
        per_run_judges.add(judge_estimate(item, profile), PANEL_SIZE * repeats)
    for ext in external or []:
        attempts += ext.items * ext.repeats
        per_run.add(ext.model)
        per_run_judges.add(ext.judges)
        for role, est in ext.roles.items():
            if roles and role in roles:
                per_run_roles.setdefault(role, Estimate()).add(est)
    plans = []
    for spec in models:
        model_total = Estimate()
        model_total.add(per_run)
        seats = seat_panel(roster, spec.vendor) if roster else []
        judge_total = Estimate()
        if seats:
            judge_total.add(per_run_judges)
        # Each seat casts an equal share of the votes.
        share = Estimate()
        share.add(judge_total, 1 / len(seats) if seats else 0.0)
        exp_costs = [_cost(s, share, False) for s in seats]
        worst_costs = [_cost(s, share, True) for s in seats]
        role_total = Estimate()
        for est in per_run_roles.values():
            role_total.add(est)
        role_specs = {role: roles[role] for role in per_run_roles} if roles else {}
        plans.append(
            ModelPlan(
                model=spec.id,
                vendor=spec.vendor,
                items=len(items),
                attempts=attempts,
                estimate=model_total,
                expected_cost_usd=_cost(spec, model_total, False),
                worst_cost_usd=_cost(spec, model_total, True),
                judges=[s.id for s in seats],
                judge_estimate=judge_total,
                judge_expected_cost_usd=None if None in exp_costs else float(sum(exp_costs)),  # type: ignore[arg-type]
                judge_worst_cost_usd=None if None in worst_costs else float(sum(worst_costs)),  # type: ignore[arg-type]
                roles={role: s.id for role, s in role_specs.items()},
                role_estimate=role_total,
                role_expected_cost_usd=_sum([_cost(role_specs[r], e, False) for r, e in per_run_roles.items()]),
                role_worst_cost_usd=_sum([_cost(role_specs[r], e, True) for r, e in per_run_roles.items()]),
            )
        )
    caps = {kind: profile.cap(kind) for kind in MAX_TOKENS} if profile else dict(MAX_TOKENS)
    expected = {kind: min(n, caps[kind]) for kind, n in EXPECTED_OUTPUT_TOKENS.items()}
    if profile is not None and profile.turn_expected_tokens:
        expected["turn"] = min(profile.turn_expected_tokens, caps["turn"])
    assumptions = [
        f"input tokens = characters / {CHARS_PER_TOKEN}",
        f"expected output tokens per call: {expected}",
        f"worst case: every call uses max_tokens {caps}",
        f"items with tools: {ASSUMED_TOOL_ROUNDS} model calls per attempt",
        f"multi-turn items without max_turns/turns in their script: {ASSUMED_SCRIPT_TURNS} turns",
        f"refusal and abstention checks reach the panel {ASSUMED_AMBIGUOUS_SHARE:.0%} of the time",
        (
            f"one judge call per attempt for all its rubric questions ({JUDGE_BATCH_OUTPUT} + "
            f"{JUDGE_OUTPUT_PER_QUESTION} output tokens per question); skipped judge checks are not subtracted"
        ),
        (
            "a multi-turn script plays every scripted turn (re-reading the conversation so far, with the documents "
            "and tool results pasted at their turns; a compaction turn starts over), one call per turn, and its "
            "judges answer at each checkpoint it reaches; worst case: a violation on its last turn, so both recovery "
            "branches are played and judged too"
        ),
        "worst case: no cache hits, prompts at the prompt rate or the cache-write rate, whichever is higher",
    ]
    if profile is not None and profile.caching:
        assumptions.append(
            "expected cost: each turn's previous prompt is a cache hit at the route's cache-read rate and the new part "
            "is written at its cache-write rate (the prompt rate where the route lists none); worst case: no cache hits"
        )
    if external:
        assumptions.append(
            "benchmarks run as their own tasks or sized by their owners: "
            + ", ".join(f"{e.name} ({e.items} x {e.repeats})" for e in external)
        )
    unpriced_roles = sorted({r for e in external or [] for r in e.roles if not roles or r not in roles})
    if unpriced_roles:
        assumptions.append(f"model roles {unpriced_roles} have no model in this run, so their benchmarks are skipped")
    if per_run_roles:
        assumptions.append("model roles priced at: " + ", ".join(f"{r} = {roles[r].id}" for r in sorted(per_run_roles)))
    idle_roles = sorted(set(roles or {}) - set(per_run_roles))
    if idle_roles:
        assumptions.append(
            f"model roles {idle_roles} have no estimated calls here (the spending cap still covers any they make)"
        )
    return Plan(
        k=profile.k if profile else k,
        items=len(items) + sum(e.items for e in external or []),
        by_pillar=dict(sorted(by_pillar.items())),
        models=plans,
        assumptions=assumptions,
        profile=profile.record() if profile else None,
        selection=selection,
    )
