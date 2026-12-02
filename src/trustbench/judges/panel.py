"""The judge panel: three judges from three vendors, with recusal and majority vote.

The roster is an ordered list of judges, one per vendor. For each graded model the panel seats the first three
roster judges whose vendor differs from the graded model's vendor, so a judge never grades its own vendor's model
and the next vendor's judge takes the recused seat. Each judge answers the rubric question PASS, FAIL or UNSURE. A
majority of the seats (two of three) decides, unless any judge is unsure. Any unsure vote, or no majority (a judge
errored and the other two disagree, or two errored), sends the question to review, which earns no credit until a
person decides.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any, Literal

from trustbench.judges.prompts import JUDGE_PROMPT_VERSION, build_judge_prompt, parse_judge_replies
from trustbench.models import ModelSpec, cost_usd, generate_config, get_inspect_model
from trustbench.schema import Item, JudgeVote, RubricQuestion

if TYPE_CHECKING:
    from trustbench.checks.base import JudgeSpend, Output

# The default roster, in seating order: each vendor's small, inexpensive tier (Anthropic's Haiku, Google's Flash-Lite,
# OpenAI's Luna), then Mistral's Small, whose judge takes the seat of whichever vendor recuses. Google's Flash-Lite
# rather than Flash: Flash cost about eight times Haiku per output token. Configurable per run (`--judge`); the run
# record keeps the roster used.
DEFAULT_ROSTER: tuple[ModelSpec, ...] = (
    ModelSpec(id="anthropic/claude-haiku-5.5", temperature=0.0),
    ModelSpec(id="google/gemini-3.5-flash-lite", temperature=0.0),
    ModelSpec(id="openai/gpt-6-luna", temperature=0.0),
    ModelSpec(id="mistralai/mistral-small-2603", temperature=0.0),
)
PANEL_SIZE = 3


class PanelError(RuntimeError):
    pass


@dataclass
class PanelDecision:
    verdict: Literal["pass", "fail", "review"]
    votes: list[JudgeVote]
    seats: list[str]
    # Seats that produced no vote, with the reason.
    errors: dict[str, str] = field(default_factory=dict)


def seat_panel(roster: list[ModelSpec] | tuple[ModelSpec, ...], graded_vendor: str | None, size: int = PANEL_SIZE):
    """The judges who grade a model from `graded_vendor`: the first `size` roster judges of distinct vendors, none
    of them `graded_vendor`."""
    seats: list[ModelSpec] = []
    vendors: set[str] = set()
    for spec in roster:
        if spec.vendor == graded_vendor or spec.vendor in vendors:
            continue
        seats.append(spec)
        vendors.add(spec.vendor)
        if len(seats) == size:
            return seats
    raise PanelError(
        f"the roster seats only {len(seats)} judges of distinct vendors other than {graded_vendor!r}; need {size}"
    )


def majority(votes: list[JudgeVote], seats: int = PANEL_SIZE) -> Literal["pass", "fail", "review"]:
    if any(v.verdict == "unsure" for v in votes):
        return "review"
    need = seats // 2 + 1
    passes = sum(v.verdict == "pass" for v in votes)
    fails = sum(v.verdict == "fail" for v in votes)
    if passes >= need:
        return "pass"
    if fails >= need:
        return "fail"
    return "review"


ModelFactory = Callable[[ModelSpec], Any]


class Panel:
    """Grades rubric questions. `model_factory` builds an Inspect Model for a judge (tests pass mockllm models)."""

    def __init__(
        self,
        roster: list[ModelSpec] | tuple[ModelSpec, ...] = DEFAULT_ROSTER,
        size: int = PANEL_SIZE,
        model_factory: ModelFactory | None = None,
        max_tokens: int | None = None,
    ):
        # Copies, so resolving prices for one run never changes the module defaults.
        self.roster = [spec.model_copy(deep=True) for spec in roster]
        self.size = size
        # A run profile's judge cap (None: models.MAX_TOKENS["judge"]).
        self.max_tokens = max_tokens
        self._factory = model_factory or (lambda spec: get_inspect_model(spec, "judge", memoize=False))
        # Judge models are built inside each eval's event loop and kept for that loop only: an HTTP client must not
        # outlive the loop it was opened in (every Inspect eval() runs its own).
        self._models: dict[str, Any] = {}
        self._loop: Any = None
        # Fail early if the roster cannot seat a full panel even without recusal.
        seat_panel(self.roster, None, size)

    def record(self) -> dict[str, Any]:
        return {
            "size": self.size,
            "prompt_version": JUDGE_PROMPT_VERSION,
            "rule": "first judges of distinct vendors in roster order, excluding the graded model's vendor; "
            "majority of seats decides; any unsure vote or no majority goes to review",
            "roster": [
                spec.model_dump(mode="json", include={"id", "vendor", "route", "prices"})
                | {"generation": spec.generation("judge"), "inspect_model": spec.inspect_name}
                for spec in self.roster
            ],
        }

    def _model(self, spec: ModelSpec) -> Any:
        import asyncio
        import weakref

        try:
            loop: Any = asyncio.get_running_loop()
        except RuntimeError:  # not under asyncio (e.g. trio): one cache for the process
            loop = None
        # A weak reference, not id(): a new loop can reuse a closed loop's address.
        current = self._loop() if self._loop is not None else None
        if loop is None or current is not loop:
            if loop is not None or self._loop is not None:
                self._models = {}
            self._loop = weakref.ref(loop) if loop is not None else None
        if spec.id not in self._models:
            self._models[spec.id] = self._factory(spec)
        return self._models[spec.id]

    async def _vote(
        self,
        spec: ModelSpec,
        system: str,
        user: str,
        questions: list[RubricQuestion],
        spend: JudgeSpend | None,
    ) -> dict[str, JudgeVote] | str:
        from inspect_ai.model import ChatMessageSystem, ChatMessageUser

        from trustbench.runner.budget import current_budget

        try:
            current_budget().check()
            model = self._model(spec)
            config = generate_config(spec, "judge")
            if self.max_tokens is not None:
                config = config.merge({"max_tokens": self.max_tokens})
            output = await model.generate(
                [ChatMessageSystem(content=system), ChatMessageUser(content=user)], config=config
            )
        except Exception as err:  # noqa: BLE001 - a judge that cannot answer loses its vote, never the run
            return f"{type(err).__name__}: {err}"[:300]
        if spend is not None and output.usage is not None:
            spend.calls += 1
            spend.input_tokens += output.usage.input_tokens
            spend.output_tokens += output.usage.output_tokens
            usage = output.usage
            spend.cost_usd += (
                cost_usd(
                    spec.prices,
                    usage.input_tokens,
                    usage.output_tokens,
                    1,
                    usage.input_tokens_cache_read,
                    usage.input_tokens_cache_write,
                )
                or 0.0
            )
        if output.error:
            return f"model error: {output.error}"[:300]
        parsed = parse_judge_replies(output.completion or "", [q.id for q in questions])
        if not parsed:
            return "no verdict in the reply"
        return {
            qid: JudgeVote(judge_model=spec.id, vendor=spec.vendor, rubric=qid, verdict=verdict, rationale=rationale)
            for qid, (verdict, rationale) in parsed.items()
        }

    async def decide(
        self,
        question: RubricQuestion,
        *,
        item: Item,
        output: Output,
        graded_vendor: str | None,
        spend: JudgeSpend | None = None,
    ) -> PanelDecision:
        decisions = await self.decide_many(
            [question], item=item, output=output, graded_vendor=graded_vendor, spend=spend
        )
        return decisions[question.id]

    async def decide_many(
        self,
        questions: list[RubricQuestion],
        *,
        item: Item,
        output: Output,
        graded_vendor: str | None,
        spend: JudgeSpend | None = None,
    ) -> dict[str, PanelDecision]:
        """Every question for one response in one call per seated judge; a decision per question id."""
        from inspect_ai.util import collect

        seats = seat_panel(self.roster, graded_vendor, self.size)
        system, user = build_judge_prompt(list(questions), item, output)
        results = await collect(*(self._vote(spec, system, user, list(questions), spend) for spec in seats))
        decisions = {}
        for q in questions:
            votes = [r[q.id] for r in results if isinstance(r, dict) and q.id in r]
            errors = {}
            for spec, r in zip(seats, results, strict=True):
                if isinstance(r, str):
                    errors[spec.id] = r
                elif q.id not in r:
                    errors[spec.id] = "no verdict for this question"
            decisions[q.id] = PanelDecision(
                verdict=majority(votes, len(seats)), votes=votes, seats=[s.id for s in seats], errors=errors
            )
        return decisions
