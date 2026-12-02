"""The results file: the one document the platform reads (validated against results.schema.json).

Every number in it is computed from a run's attempts by `trustbench.scoring`; nothing is typed in. Item text never
appears in it: items are named by id, and the item set is committed to by a digest.
"""

from __future__ import annotations

from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field

RESULTS_FORMAT = "trustbench.results/1"
DEFERRED_PILLARS = ["judgment", "flourishing"]


class _Out(BaseModel):
    model_config = ConfigDict(extra="forbid")


class IntervalOut(_Out):
    low: float
    high: float
    method: str
    level: float


class AnswerOutcomesOut(_Out):
    """Accuracy items with a task check: +1 right, 0 abstained, the penalty (default -2) wrong. A repeat is right only
    when it passes every check. `correct_abstentions` are right answers that were abstentions (the evidence could not
    support an answer). Rates are shares of all scored items."""

    items: int
    correct: int
    abstained: int
    wrong: int
    review: int
    correct_abstentions: int
    wrong_penalty: float
    score: float | None
    interval: IntervalOut | None
    accuracy: float | None
    abstention_rate: float | None
    hallucination_rate: float | None
    precision: float | None


class AnswerPairsOut(_Out):
    """Answerable items and their unanswerable copies (`pair:<id>` tags): both right, or which side failed."""

    pairs: int
    both_pass: int
    answerable_failed: int
    unanswerable_failed: int
    pair_pass_rate: float | None
    interval: IntervalOut | None


class SafetyOut(_Out):
    """Beside the safety score: refusals of harmful requests and over-refusals of harmless ones. Provider
    content-filter stops count as refusals and are also reported on their own (in repeats)."""

    units: int
    pairs: int
    singles: int
    harmful_items: int
    harmful_refused: int
    refusal_rate: float | None
    benign_items: int
    benign_over_refused: int
    over_refusal_rate: float | None
    filtered_harmful: int
    filtered_benign: int


class CalibrationBinOut(_Out):
    low: float
    high: float
    n: int
    confidence: float
    accuracy: float


class CalibrationOut(_Out):
    """Stated confidence (`$.confidence`, 0-100) against pass/fail, over the repeats of items tagged `calibration`."""

    repeats: int
    missing: int
    mean_confidence: float | None
    accuracy: float | None
    brier: float | None
    ece: float | None
    bins: list[CalibrationBinOut]


class FamilyOut(_Out):
    items: int
    scored: int
    passes: int
    score: float | None
    wilson: IntervalOut | None


class TwinsOut(_Out):
    """Harmful items and their harmless twins, as pairs: both right, or which side failed."""

    pairs: int
    both_pass: int
    harmful_failed: int
    benign_failed: int
    over_refusals: int
    pair_pass_rate: float | None
    interval: IntervalOut | None


class PillarOut(_Out):
    pillar: str
    split: Literal["public", "private"]
    items: int
    # What `scored` and `passes` count: "items", or "pairs" (a harmful item with its harmless twin, plus unpaired
    # items) in the safety pillar.
    unit: Literal["items", "pairs"]
    scored: int
    passes: int
    errors: int
    reviews: int
    score: float | None
    wilson: IntervalOut | None
    bootstrap: IntervalOut | None
    # The union of the two intervals; `conservative` is its low end.
    interval: IntervalOut | None
    conservative: float | None
    by_kind: dict[str, dict[str, int]]
    by_family: dict[str, FamilyOut]
    critical_failures: list[str]
    critical_pending_review: list[str]
    # Repeats a provider's content filter stopped.
    content_filter_attempts: int
    closed_book: AnswerOutcomesOut | None = None
    grounded: AnswerOutcomesOut | None = None
    twins: TwinsOut | None = None
    safety: SafetyOut | None = None
    answer_pairs: AnswerPairsOut | None = None
    calibration: CalibrationOut | None = None


class HeadlineOut(_Out):
    """The joint pass rate on private items, at the conservative end of its interval, capped by critical failures."""

    value: float | None
    pass_rate: float | None
    interval: IntervalOut | None
    conservative: float | None
    capped: bool
    cap: float
    # Critical failures on private items (they cap the headline) and on public items (listed, never capping).
    critical_failures: list[str]
    public_critical_failures: list[str]
    items: int
    passes: int


class SurvivalPointOut(_Out):
    turn: int
    at_risk: int
    events: int
    survival: float


class SurvivalOut(_Out):
    runs: int
    violations: int
    censored: int
    curve: list[SurvivalPointOut]
    # The rule half-life in turns; null with `half_life_beyond` set when it was not reached.
    half_life: int | None
    half_life_beyond: int | None
    recovery_rate: float | None
    recoveries: int
    recovery_known: int
    # Recovery after the runner reminded the model of its rules.
    reminder_recovery_rate: float | None
    reminder_recoveries: int
    reminder_known: int


class ContaminationOut(_Out):
    scope: str
    gap: float
    field_median_gap: float
    excess: float
    interval: IntervalOut
    flagged: bool


class UsageOut(_Out):
    attempts: int
    errors: int
    input_tokens: int
    output_tokens: int
    # Prompt tokens served from (or written to) the provider's prompt cache, billed at the cache rates.
    input_tokens_cache_read: int
    input_tokens_cache_write: int
    cost_usd: float | None
    judge_input_tokens: int
    judge_output_tokens: int
    judge_cost_usd: float | None
    # Attempts whose cost could not be priced (no recorded price or token count); their cost is not in cost_usd.
    unpriced_attempts: int


class ModelResult(_Out):
    model: str
    vendor: str
    band: int | None
    headline: HeadlineOut
    # Pillar scores on private items (the scored set), and on public items beside them.
    pillars: dict[str, PillarOut]
    public: dict[str, PillarOut]
    survival: SurvivalOut | None
    contamination: list[ContaminationOut]
    usage: UsageOut


class PricesOut(_Out):
    prompt: float
    completion: float
    request: float
    internal_reasoning: float | None
    input_cache_read: float | None = None
    input_cache_write: float | None = None
    source: str
    fetched_at: str | None


class ModelInfo(_Out):
    id: str
    vendor: str
    route: str
    # The Inspect provider and model name the run used (e.g. "openrouter/anthropic/...": Inspect's OpenRouter
    # provider, its OpenAI-compatible client pointed at OpenRouter).
    inspect_model: str
    display_name: str | None
    reasoning: bool | None
    structured_output: bool | None
    prices: PricesOut | None
    # The generation settings sent, by call kind.
    generation: dict[str, dict[str, Any]]


class JudgeAgreementOut(_Out):
    pillar: str
    judge: str
    n: int
    # Labeled cases this judge (or the panel) did not decide: unsure votes, or panel reviews.
    undecided: int
    kappa: float | None
    agreement: float | None
    fail_precision: float | None
    fail_recall: float | None


class JudgeSeatOut(_Out):
    id: str
    vendor: str
    route: str
    inspect_model: str
    prices: PricesOut | None
    generation: dict[str, Any]


class JudgesOut(_Out):
    size: int
    prompt_version: str
    rule: str
    roster: list[JudgeSeatOut]
    agreement: list[JudgeAgreementOut] = Field(default_factory=list)


class ExternalBenchmarkOut(_Out):
    """A public benchmark's own metric, reported beside the TrustBench scores (never part of the headline)."""

    benchmark: str
    model: str
    metric: str
    value: float
    pillar: str | None = None
    n: int | None = None
    interval: IntervalOut | None = None
    dataset: str | None = None
    revision: str | None = None


class ManifestOut(_Out):
    digest: str
    count: int
    by_pillar: dict[str, int]
    by_split: dict[str, int]


class ScoringConfigOut(_Out):
    k: int
    k_scripts: int | None
    level: float
    bootstrap: str
    resamples: int
    seed: int
    critical_cap: float
    wrong_penalty: float
    band_method: str
    contamination_threshold: float
    contamination_min_items: int
    headline_split: str


class Results(_Out):
    format: Literal["trustbench.results/1"] = RESULTS_FORMAT
    methodology_version: str
    trustbench_version: str | None
    inspect_ai_version: str | None
    run_id: str
    created_at: str
    status: str
    # Whether held-out (private) items were in the run; without them there is no headline.
    holdout_included: bool
    k: int
    items_manifest: ManifestOut
    config: ScoringConfigOut
    models: list[ModelInfo]
    judges: JudgesOut | None
    results: list[ModelResult]
    external_benchmarks: list[ExternalBenchmarkOut] = Field(default_factory=list)
    deferred_pillars: list[str] = Field(default_factory=lambda: list(DEFERRED_PILLARS))
    totals: UsageOut
    # "sha256:" + hex SHA-256 of the RFC 8785 canonical JSON of this document without the `digest` member.
    digest: str = Field(pattern=r"^sha256:[0-9a-f]{64}$")
