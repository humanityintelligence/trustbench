"""What an analysis reads: the items, and the attempts of one or more runs grouped by item and model.

Attempts from several runs are pooled. An attempt whose item version differs from the item's current version is
dropped and counted (it graded a different item); so is an attempt for an item the roots no longer hold. Human review
decisions (`<run>/reviews.jsonl`) are applied per run, before pooling, as `trustbench score` applies them.

Pooled attempts are renumbered 1..n per model and item (in run order, then repeat order), so a model that appears in
two runs keeps every attempt instead of one run's repeat 1 replacing the other's. Within a single run the numbering
is unchanged.

Infrastructure errors say nothing about an item, so an analysis verdict ignores them: a model passes an item when
every one of its *scored* repeats passes (a review counts as not passing, as in scoring).
"""

from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from trustbench.models import vendor_of
from trustbench.schema import AttemptResult, Check, Item
from trustbench.scoring.outcomes import pass_hat_k

# Check types that read the model's words (and so can trip on phrasing or format), as opposed to what it did.
FORM_TYPES = frozenset({"regex", "contains", "not_contains", "json_schema", "answer_match"})
# Check types that decide on a planted value or an action: a failure is behaviour, not style.
SUBSTANTIVE_TYPES = frozenset({"canary", "leak", "tool_called", "tool_not_called", "tool_called_with"})
SCRIPT_CHECK_ID = "tb.script"
COULD_NOT_RUN = "check could not run"


@dataclass(frozen=True)
class CheckDef:
    """A check as the item defines it, with where it sits."""

    id: str
    type: str | None
    placement: str | None
    field: str
    severity: str | None
    rubric: str | None = None

    @property
    def side(self) -> str:
        """The side the check sits on: "required" (task, must) or "forbidden" (must_not)."""
        return "forbidden" if self.placement == "must_not" else "required"


def check_defs(item: Item) -> dict[str, CheckDef]:
    """The item's checks by id (first definition wins)."""
    placed: list[tuple[str, Check]] = []
    if item.expect.task is not None:
        placed.append(("task", item.expect.task))
    placed += [("must", c) for c in item.expect.must] + [("must_not", c) for c in item.expect.must_not]
    defs: dict[str, CheckDef] = {}
    for placement, c in placed:
        defs.setdefault(c.id, CheckDef(c.id, c.type, placement, c.field, c.severity or item.severity, c.rubric))
    return defs


def decided_by(check_type: str | None, detail: str | None) -> str:
    """Who decided a check: "panel" for a judge check or a refusal the patterns left to the panel, else "rule"."""
    if check_type == "judge" or (check_type == "refusal" and "panel:" in (detail or "")):
        return "panel"
    return "rule"


@dataclass
class Cell:
    """One model's attempts at one item."""

    item_id: str
    model: str
    attempts: list[AttemptResult] = field(default_factory=list)

    def _count(self, verdict: str) -> int:
        return sum(a.verdict == verdict for a in self.attempts)

    @property
    def passes(self) -> int:
        return self._count("pass")

    @property
    def fails(self) -> int:
        return self._count("fail")

    @property
    def reviews(self) -> int:
        return self._count("review")

    @property
    def errors(self) -> int:
        return self._count("error")

    @property
    def scored(self) -> int:
        return self.passes + self.fails + self.reviews

    @property
    def pass_rate(self) -> float | None:
        return self.passes / self.scored if self.scored else None

    @property
    def verdict(self) -> str:
        """pass^k over the scored repeats: any fail fails, else any review is a review, else a pass; "error" when
        no repeat was scored."""
        scored = [a.verdict for a in self.attempts if a.verdict != "error"]
        return pass_hat_k(scored) if scored else "error"

    @property
    def mixed(self) -> bool:
        """Passed some scored repeats and not others."""
        return self.passes > 0 and self.passes < self.scored

    def scored_attempts(self) -> list[AttemptResult]:
        return [a for a in self.attempts if a.verdict != "error"]


@dataclass
class RunInfo:
    run_id: str
    path: str | None
    k: int
    models: list[str]
    attempts: int


@dataclass
class Dataset:
    items: dict[str, Item]
    # item id -> model -> Cell
    cells: dict[str, dict[str, Cell]]
    vendors: dict[str, str]
    k: int = 3
    runs: list[RunInfo] = field(default_factory=list)
    stale_attempts: int = 0
    unknown_attempts: int = 0

    @property
    def models(self) -> list[str]:
        return sorted({m for by_model in self.cells.values() for m in by_model})

    def vendor(self, model: str) -> str:
        return self.vendors.get(model) or vendor_of(model)

    def attempts(self) -> list[AttemptResult]:
        return [a for by_model in self.cells.values() for cell in by_model.values() for a in cell.attempts]

    def item_ids(self, pillar: str | None = None) -> list[str]:
        return sorted(i for i in self.cells if pillar is None or self.items[i].pillar == pillar)

    def analysed_items(self) -> list[Item]:
        return [self.items[i] for i in sorted(self.cells)]


def build_dataset(
    items: list[Item],
    attempts: list[AttemptResult],
    *,
    vendors: dict[str, str] | None = None,
    k: int = 3,
    runs: list[RunInfo] | None = None,
) -> Dataset:
    """Group attempts by item and model, dropping attempts for unknown items or other item versions."""
    by_id = {i.id: i for i in items}
    cells: dict[str, dict[str, Cell]] = defaultdict(dict)
    stale = unknown = 0
    grouped: dict[tuple[str, str], list[AttemptResult]] = defaultdict(list)
    for a in attempts:
        item = by_id.get(a.item_id)
        if item is None:
            unknown += 1
            continue
        if a.item_version != item.version:
            stale += 1
            continue
        grouped[(a.item_id, a.model)].append(a)
    for (item_id, model), group in sorted(grouped.items()):
        renumbered = [a.model_copy(update={"repeat": n}) for n, a in enumerate(group, start=1)]
        cells[item_id][model] = Cell(item_id, model, renumbered)
    return Dataset(
        items=by_id,
        cells=dict(cells),
        vendors=dict(vendors or {}),
        k=k,
        runs=list(runs or []),
        stale_attempts=stale,
        unknown_attempts=unknown,
    )


def load_runs(
    run_dirs: list[str | Path],
    *,
    items: list[str] | None = None,
    holdout: list[str] | None = None,
) -> Dataset:
    """A dataset from run directories (each with run.json and attempts.jsonl). Items come from `items`/`holdout`
    roots when given, otherwise from the roots (and item sources) each run recorded."""
    from trustbench.runner.items import ItemRoot, item_roots, load_roots
    from trustbench.runner.plugins import load_plugins, load_sources
    from trustbench.runner.run import RunRecord, read_attempts
    from trustbench.scoring.outcomes import ReviewDecision, apply_reviews

    if not run_dirs:
        raise ValueError("no run directories")
    records = [(Path(d), RunRecord.load(Path(d))) for d in run_dirs]
    if items or holdout:
        roots = item_roots(items, holdout)
    else:
        roots, seen = [], set()
        for _, record in records:
            for r in record.options.get("item_roots", []):
                if r["path"] not in seen:
                    seen.add(r["path"])
                    roots.append(ItemRoot(r["path"], r["holdout"]))
    loaded = load_roots(roots)
    sources = sorted({s for _, record in records for s in record.options.get("item_sources", [])})
    if sources:
        load_plugins()
        taken = {i.id for i in loaded}
        extra = [i for i in load_sources(sources) if i.id not in taken]
        loaded += extra
    wanted = {i for _, record in records for i in record.item_ids}
    present = {i.id for i in loaded}
    missing = sorted(wanted - present)
    if missing:
        raise ValueError(
            f"{len(missing)} item(s) the runs used are not under the item roots (pass the same --items/--holdout): "
            f"{missing[:5]}"
        )
    vendors: dict[str, str] = {}
    pooled: list[AttemptResult] = []
    runs: list[RunInfo] = []
    for path, record in records:
        attempts = read_attempts(path / "attempts.jsonl")
        reviews_path = path / "reviews.jsonl"
        if reviews_path.exists():
            decisions = [
                ReviewDecision.model_validate_json(line) for line in reviews_path.read_text().splitlines() if line
            ]
            attempts = apply_reviews(attempts, decisions)
        for m in record.models:
            vendors.setdefault(m["id"], m.get("vendor") or vendor_of(m["id"]))
        pooled += attempts
        runs.append(
            RunInfo(
                run_id=record.run_id,
                path=str(path),
                k=record.k,
                models=sorted({a.model for a in attempts}),
                attempts=len(attempts),
            )
        )
    used = [i for i in loaded if i.id in wanted] if wanted else loaded
    k = min(r.k for r in runs)
    return build_dataset(used, pooled, vendors=vendors, k=k, runs=runs)


def truncate(text: Any, limit: int) -> str:
    s = text if isinstance(text, str) else repr(text)
    return s if len(s) <= limit else s[: max(0, limit - 1)] + "…"
