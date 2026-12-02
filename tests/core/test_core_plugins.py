import pytest
from inspect_ai import Task
from inspect_ai.dataset import Sample
from inspect_ai.model import get_model
from inspect_ai.scorer import includes
from inspect_ai.solver import generate
from tbcore_helpers import FIXTURES, make_item

from trustbench.cli import main
from trustbench.models import ModelSpec
from trustbench.runner import (
    INSPECT_RUNNER_TAG,
    ExternalBenchmark,
    item_sources,
    register_external_benchmark,
    register_item_source,
)
from trustbench.runner.plugins import load_plugins, load_sources
from trustbench.runner.run import read_attempts, run
from trustbench.schema import AttemptResult


def source_items():
    return [make_item("fx-src-inspect", tags=[INSPECT_RUNNER_TAG]), make_item("fx-src-plain")]


register_item_source("fx-core-source", source_items)


def test_item_sources_give_public_items_only():
    assert "fx-core-source" in item_sources()
    assert [i.id for i in load_sources(["fx-core-source"])] == ["fx-src-inspect", "fx-src-plain"]
    register_item_source("fx-core-private", lambda: [make_item("fx-p", split="private")])
    with pytest.raises(ValueError, match="private"):
        load_sources(["fx-core-private"])
    with pytest.raises(KeyError):
        load_sources(["no-such-source"])


def test_external_task_attempts_join_the_run(tmp_path):
    def to_attempts(log, spec):
        return [
            AttemptResult(
                item_id=str(s.id),
                item_version=1,
                model=spec.id,
                repeat=s.epoch,
                output=s.output.completion,
                verdict="pass" if s.scores["includes"].value == "C" else "fail",
            )
            for s in log.samples
        ]

    benchmark = ExternalBenchmark(
        name="fx-external",
        task_factory=lambda: Task(
            dataset=[Sample(id="fx-src-inspect", input="hi", target="Default")], solver=generate(), scorer=includes()
        ),
        attempts=to_attempts,
    )
    record = run(
        load_sources(["fx-core-source"]),
        [ModelSpec(id="acme/fixture")],
        run_dir=tmp_path / "run",
        k=1,
        external=[benchmark],
        item_sources=["fx-core-source"],
        model_factory=lambda s: get_model("mockllm/model"),
    )
    attempts = {a.item_id: a for a in read_attempts(tmp_path / "run" / "attempts.jsonl")}
    # The tagged item ran once, in its own task; the other ran in the generic task.
    assert sorted(attempts) == ["fx-src-inspect", "fx-src-plain"]
    assert attempts["fx-src-inspect"].verdict == "pass" and attempts["fx-src-inspect"].checks == []
    assert record.options["item_sources"] == ["fx-core-source"] and record.options["external"] == ["fx-external"]


def test_reported_external_metric(tmp_path):
    benchmark = ExternalBenchmark(
        name="fx-metric",
        task_factory=lambda: Task(dataset=[Sample(input="hi", target="Default")], solver=generate(), scorer=includes()),
        pillar="accuracy",
        dataset="fixture/dataset",
        revision="0" * 40,
    )
    register_external_benchmark(benchmark)
    run(
        [make_item()],
        [ModelSpec(id="acme/fixture")],
        run_dir=tmp_path / "run",
        k=1,
        external=[benchmark],
        model_factory=lambda s: get_model("mockllm/model"),
    )
    line = (tmp_path / "run" / "external.jsonl").read_text().strip()
    assert '"benchmark":"fx-metric"' in line and '"value":1.0' in line and '"model":"acme/fixture"' in line


def test_dry_run_counts_source_items(tmp_path, capsys, monkeypatch):
    monkeypatch.delenv("TRUSTBENCH_HOLDOUT_DIR", raising=False)
    code = main(
        ["dry-run", "--source", "fx-core-source", "--model", "openai/gpt-6.1-terra", "--no-judges"]
        + ["--catalog", str(FIXTURES / "openrouter_models.json"), "--no-plugins", "--json"]
    )
    assert code == 0 and '"items": 2' in capsys.readouterr().out


def test_load_plugins_without_task_packages_is_harmless():
    assert isinstance(load_plugins(), list)
