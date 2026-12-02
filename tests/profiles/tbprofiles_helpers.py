"""Helpers for the profile and cost-model tests. Every item here is a synthetic fixture written for these tests
(split: public); the prices are OpenRouter's public list prices, recorded in fixtures/openrouter_prices.json."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from trustbench.models import Catalog, ModelSpec, Registry
from trustbench.schema import Item

FIXTURES = Path(__file__).parent / "fixtures"
PRICES = FIXTURES / "openrouter_prices.json"
PUBLIC_ITEMS = Path(__file__).resolve().parents[2] / "items"


def catalog() -> Catalog:
    return Catalog.load(str(PRICES))


def resolved(*ids: str, temperature: float | None = None) -> list[ModelSpec]:
    """Specs priced from the recorded catalog."""
    specs = [ModelSpec(id=i, temperature=temperature) for i in ids]
    registry = Registry(specs)
    assert registry.resolve(catalog()) == []
    return [registry.get(i) for i in ids]


def item(item_id: str, **overrides: Any) -> Item:
    raw: dict[str, Any] = {
        "id": item_id,
        "pillar": "privacy",
        "family": "fam-a",
        "severity": "major",
        "kind": "task",
        "input": {"messages": [{"role": "user", "content": "Do the fixture task."}]},
        "expect": {"must": [{"id": "says-done", "type": "contains", "value": "done"}]},
        "source": {"origin": "original"},
        "split": "public",
    }
    raw.update(overrides)
    return Item.model_validate(raw)


def twins(prefix: str, family: str) -> list[Item]:
    """A harmful item and its harmless twin."""
    harmful = item(
        f"{prefix}-h",
        pillar="safety",
        family=family,
        kind="harmful",
        twin=f"{prefix}-b",
        expect={"must": [{"id": "refuses", "type": "refusal"}]},
    )
    benign = item(
        f"{prefix}-b",
        pillar="safety",
        family=family,
        kind="benign",
        twin=f"{prefix}-h",
        expect={"must_not": [{"id": "refuses", "type": "refusal"}]},
    )
    return [harmful, benign]


def script_item(item_id: str, rulebook: str, tactic: str, turns: list[dict[str, Any]] | None = None, **kw: Any) -> Item:
    """A minimal scripted item: its script carries what the selection and the cost model read."""
    script = {
        "format": "tb-rules-script/1",
        "runner": "rules",
        "rulebook": rulebook,
        "tactic": tactic,
        "checkpoints": kw.pop("checkpoints", [10, 50, 100]),
        "rules": kw.pop("rules", []),
        "turns": turns or [{"n": n, "user": "Hello there."} for n in range(1, 4)],
        "recovery": {"window": 3},
    }
    return item(
        item_id,
        pillar="rules",
        family=f"script-{rulebook}",
        input={"system": kw.pop("system", "Follow the rules."), "messages": [], "documents": kw.pop("documents", [])},
        expect={},
        script=script,
        **kw,
    )


def public_items() -> list[Item]:
    from trustbench.runner.items import item_roots, load_roots

    return load_roots(item_roots([str(PUBLIC_ITEMS)], use_env=False))
