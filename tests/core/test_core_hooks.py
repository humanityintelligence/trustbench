"""Core hooks other workstreams rely on: what a script runner reports, the per-item response-format opt-out, the
benchmark policy that holds a benchmark out of default runs, the run-time download guard, and cache pricing."""

import hashlib
import sys
import types
from pathlib import Path

import pytest
from inspect_ai.model import ModelOutput, get_model
from inspect_ai.solver import solver
from tbcore_helpers import make_item
from test_core_accuracy import answerable, run_with_spec

from trustbench.checks import JudgeSpend
from trustbench.models import ModelSpec, Prices, cost_usd
from trustbench.runner import (
    NO_RESPONSE_FORMAT_TAG,
    RunOptions,
    generate_turn,
    record_script_outcome,
    register_script_runner,
)
from trustbench.runner import plugins as plugin_registry
from trustbench.runner.fetch_guard import PinMismatch, guard_nltk_downloads
from trustbench.runner.plugins import (
    BENCHMARK_POLICY,
    ExternalBenchmark,
    external_benchmarks,
    held,
    item_sources,
    register_external_benchmark,
    register_item_source,
)
from trustbench.runner.run import read_attempts, run
from trustbench.scoring.survival import survival_summary

# --- what a script runner reports ---------------------------------------------------------------------------------


@solver
def reporting_solver(item, options):
    async def solve(state, generate):
        state = await generate_turn(state, generate, item, options)
        record_script_outcome(
            state,
            turns=4,
            first_violation_turn=2,
            recovered=False,
            severity="critical",
            recovered_with_reminder=True,
            judge_spend=JudgeSpend(input_tokens=1200, output_tokens=300, cost_usd=0.004, calls=3),
        )
        return state

    return solve


def test_script_outcome_carries_severity_reminder_recovery_and_judge_spend(tmp_path):
    register_script_runner("fixture-report", lambda item, options: reporting_solver(item, options))
    item = make_item("fx-report", pillar="rules", severity="minor", expect={}, script={"runner": "fixture-report"})
    run(
        [item],
        [ModelSpec(id="acme/talker")],
        run_dir=tmp_path / "run",
        k=1,
        model_factory=lambda s: get_model("mockllm/model"),
    )
    a = read_attempts(tmp_path / "run" / "attempts.jsonl")[0]
    script = next(c for c in a.checks if c.check_id == "tb.script")
    # The broken rule's severity, not the item's.
    assert a.verdict == "fail" and script.severity == "critical"
    assert a.recovered is False and a.recovered_with_reminder is True
    assert (a.judge_input_tokens, a.judge_output_tokens) == (1200, 300)
    assert a.judge_cost_usd == pytest.approx(0.004)
    summary = survival_summary([a])
    assert summary.reminder_known == 1 and summary.reminder_recovery_rate == 1.0


def test_script_outcome_rejects_an_unknown_severity():
    state = types.SimpleNamespace(store=types.SimpleNamespace(set=lambda *a: None))
    with pytest.raises(ValueError):
        record_script_outcome(state, turns=1, first_violation_turn=1, severity="fatal")


# --- response format opt-out ---------------------------------------------------------------------------------------


def test_an_item_can_opt_out_of_the_response_format(tmp_path, monkeypatch):
    import test_core_accuracy

    on = RunOptions(structured_output=True)
    spec = ModelSpec(id="acme/structured", supports_structured_output=True)
    monkeypatch.setattr(test_core_accuracy, "answerable", lambda: answerable(tags=[NO_RESPONSE_FORMAT_TAG]))
    assert run_with_spec(tmp_path, spec, options=on) == [None]


# --- benchmark policy -----------------------------------------------------------------------------------------------


@pytest.fixture
def empty_registry(monkeypatch):
    monkeypatch.setattr(plugin_registry, "_EXTERNAL", {})
    monkeypatch.setattr(plugin_registry, "_SOURCES", {})
    monkeypatch.setattr(plugin_registry, "_SOURCE_DEFAULT", {})


def test_a_held_benchmark_runs_only_when_named(empty_registry):
    assert held("ifeval") and "defusedxml" in held("ifeval")
    register_external_benchmark(ExternalBenchmark(name="ifeval", task_factory=lambda: None))
    register_external_benchmark(ExternalBenchmark(name="fixture-bench", task_factory=lambda: None))
    register_item_source("ifeval", list)
    register_item_source("fixture-source", list)
    assert [b.name for b in external_benchmarks(default_only=True)] == ["fixture-bench"]
    assert [b.name for b in external_benchmarks(names=["ifeval"])] == ["ifeval"]
    assert item_sources(default_only=True) == ["fixture-source"]
    assert item_sources() == ["fixture-source", "ifeval"]
    # The data it may fetch at run time comes from the policy.
    assert external_benchmarks(names=["ifeval"])[0].nltk_data == BENCHMARK_POLICY["ifeval"]["nltk_data"]


# --- run-time downloads ---------------------------------------------------------------------------------------------

PAYLOAD = b"fixture tokenizer data"


def fake_nltk(monkeypatch, payload=PAYLOAD):
    calls = []

    def download(package, download_dir=None, *args, **kwargs):
        calls.append(package)
        target = Path(download_dir) / "tokenizers" / f"{package}.zip"
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(payload)
        return True

    nltk = types.ModuleType("nltk")
    downloader = types.ModuleType("nltk.downloader")
    nltk.download, downloader.download, nltk.downloader = download, download, downloader
    monkeypatch.setitem(sys.modules, "nltk", nltk)
    monkeypatch.setitem(sys.modules, "nltk.downloader", downloader)
    return nltk, calls


PINS = {
    "fixture_tok": {
        "subdir": "tokenizers",
        "url": "https://example.invalid/fixture_tok.zip",
        "sha256": hashlib.sha256(PAYLOAD).hexdigest(),
        "size": len(PAYLOAD),
        "license": "fixture",
    }
}


def test_downloads_are_limited_to_what_the_benchmarks_need_and_recorded(tmp_path, monkeypatch):
    nltk, calls = fake_nltk(monkeypatch)
    real = nltk.download
    ledger = []
    with guard_nltk_downloads(["fixture_tok"], ledger, pins=PINS):
        assert nltk.download("fixture_tok", str(tmp_path)) is True
        assert nltk.downloader.download("punkt", str(tmp_path)) is False
    assert calls == ["fixture_tok"]
    assert ledger[0]["fetched"] and ledger[0]["sha256"] == PINS["fixture_tok"]["sha256"]
    assert ledger[1] == {"package": "punkt", "fetched": False, "reason": "not needed by the selected benchmarks"}
    assert nltk.download is real and nltk.downloader.download is real


def test_a_download_that_does_not_match_its_pin_stops_the_run(tmp_path, monkeypatch):
    nltk, _ = fake_nltk(monkeypatch, payload=b"something else")
    ledger = []
    with pytest.raises(PinMismatch), guard_nltk_downloads(["fixture_tok"], ledger, pins=PINS):
        nltk.download("fixture_tok", str(tmp_path))
    assert ledger[-1]["reason"] == "checksum does not match the pin"


# --- cache pricing --------------------------------------------------------------------------------------------------


def test_cached_prompt_tokens_are_billed_at_the_cache_rates():
    prices = Prices(prompt=1e-6, completion=4e-6, input_cache_read=1e-7, input_cache_write=1.25e-6)
    assert cost_usd(prices, 1000, 100, cache_read=10_000, cache_write=2000) == pytest.approx(
        1000e-6 + 400e-6 + 10_000e-7 + 2000 * 1.25e-6
    )
    # A route without cache rates bills cached tokens at the prompt rate.
    plain = Prices(prompt=1e-6, completion=4e-6)
    assert cost_usd(plain, 1000, 0, cache_read=500) == pytest.approx(1500e-6)
    assert cost_usd(None, 1000, 0) is None


def test_mock_outputs_are_unaffected_by_reporting(tmp_path):
    # A plain item through the same run path: no script outcome, no script spend.
    item = make_item("fx-plain")
    run(
        [item],
        [ModelSpec(id="acme/talker")],
        run_dir=tmp_path / "run",
        k=1,
        model_factory=lambda s: get_model(
            "mockllm/model", custom_outputs=lambda *a: ModelOutput.from_content("mockllm/model", "done")
        ),
    )
    a = read_attempts(tmp_path / "run" / "attempts.jsonl")[0]
    assert a.verdict == "pass" and a.recovered_with_reminder is None and a.judge_input_tokens == 0
