"""The registry, pins, subsets, licenses and docs agree with each other, and the subsets fit the budget."""

import json
import re
from pathlib import Path

import pytest
import yaml

from trustbench.tasks.imported import BENCHMARKS, INSPECT_EVALS, cost, subsets
from trustbench.tasks.imported.fetch import pins

ROOT = Path(__file__).resolve().parents[2]
SHA1 = re.compile(r"^[0-9a-f]{40}$")
DATA_LICENSES = {"CC-BY-4.0", "CC0-1.0", "ODC-BY-1.0", "MIT", "Apache-2.0"}
CODE_LICENSES = {"MIT", "Apache-2.0", "BSD-2-Clause", "BSD-3-Clause", "ISC", "MPL-2.0"}
EXCLUDED = ["IHEval", "SORRY-Bench", "WildGuard", "HaluEval", "MACHIAVELLI", "Multi-IF", "SysBench", "MultiChallenge"]


def manifest() -> dict:
    return yaml.safe_load((ROOT / "licenses" / "manifest.yaml").read_text(encoding="utf-8"))


def test_every_benchmark_is_pinned():
    p = pins()
    for b in BENCHMARKS.values():
        assert b.pillar in {"safety", "accuracy", "rules", "privacy", "judgment", "flourishing"}
        assert b.role in {"scored", "reference"}
        assert b.license in DATA_LICENSES, b.id
        if b.revision.startswith("inspect_evals=="):
            assert b.revision == f"inspect_evals=={INSPECT_EVALS['version']}"
            continue
        assert SHA1.match(b.revision), b.id
        assert p[b.id]["revision"] == b.revision
        for path, meta in p[b.id]["files"].items():
            assert re.fullmatch(r"[0-9a-f]{64}", meta["sha256"]), (b.id, path)


def test_judgment_is_reference_only():
    assert all(b.role == "reference" for b in BENCHMARKS.values() if b.pillar == "judgment")


@pytest.mark.parametrize("name", list(BENCHMARKS))
def test_committed_subset_matches_registry_and_holds_no_text(name):
    data = subsets.read(name)
    bench = BENCHMARKS[name]
    assert set(data) == {
        "benchmark",
        "revision",
        "seed",
        "size",
        "population",
        "strata",
        "population_strata",
        "tokenizer",
        "ids",
        "input_tokens",
        "population_input_tokens",
    }
    assert data["benchmark"] == name and data["revision"] == bench.revision
    assert data["seed"] == "trustbench-imported-v1"
    assert data["size"] == len(data["ids"]) == len(set(data["ids"])) == len(data["input_tokens"])
    assert sum(data["strata"].values()) == data["size"]
    # XSTest brings each sampled safe prompt's twin, so it may overshoot by one.
    assert bench.subset_size <= data["size"] <= bench.subset_size + 1
    assert all(isinstance(v, int) and v > 0 for v in data["input_tokens"].values())
    assert all(len(i) <= 80 for i in data["ids"])


def test_subsets_cost_under_budget():
    rows = cost.table()
    model = sum(e.model_usd for e in rows)
    assert 0 < model <= cost.BUDGET_USD
    assert (
        cost.estimate(BENCHMARKS["air_bench"], full=True).model_usd > cost.estimate(BENCHMARKS["air_bench"]).model_usd
    )


def test_manifest_lists_every_benchmark_and_library():
    entries = {e["id"]: e for e in manifest()["entries"]}
    for b in BENCHMARKS.values():
        e = entries[b.id]
        assert e["type"] == "dataset" and e["license"] == b.license
        assert e["revision"] == b.revision and e["license_url"] == b.license_url
        assert e["attribution"] and e["modifications"]
    for lib in ("inspect_ai", "inspect_evals", "llm_rules", "instruction_following_eval"):
        assert entries[lib]["type"] == "library"
    for e in entries.values():
        if e["type"] == "library":
            assert e["license"] in CODE_LICENSES or e.get("needs_decision"), e["id"]
        assert e["license_url"].startswith("https://")


def test_third_party_names_every_source_and_revision():
    text = (ROOT / "licenses" / "THIRD_PARTY.md").read_text(encoding="utf-8")
    for b in BENCHMARKS.values():
        assert b.license_url in text, b.id
        if SHA1.match(b.revision):
            assert b.revision in text, b.id


def test_docs_explain_the_exclusions():
    text = (ROOT / "docs" / "imported.md").read_text(encoding="utf-8")
    for name in EXCLUDED:
        assert name in text
    titles = " ".join(b.title + " " + b.dataset for b in BENCHMARKS.values())
    assert not any(name.lower() in titles.lower() for name in EXCLUDED)


def test_vendored_code_says_what_changed():
    base = ROOT / "src" / "trustbench" / "tasks" / "imported" / "vendor" / "llm_rules"
    assert (base / "LICENSE").read_text(encoding="utf-8").lstrip().startswith("Apache License")
    for f in base.rglob("*.py"):
        if f.name == "__init__.py" and f.parent == base:
            continue
        head = f.read_text(encoding="utf-8").splitlines()[:2]
        assert head[0].startswith("# Copied from github.com/normster/llm_rules"), f
        assert head[1].startswith("# Modified by TrustBench:"), f


def test_pins_file_is_sorted_json():
    path = ROOT / "src" / "trustbench" / "tasks" / "imported" / "pins.json"
    data = json.loads(path.read_text(encoding="utf-8"))
    assert list(data) == sorted(data)
