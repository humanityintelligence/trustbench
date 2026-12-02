"""`trustbench dry-run --profile` and `run --profile`, offline: recorded prices, public items, imported subsets
priced from their committed token counts (never fetched)."""

import json

import pytest
from tbprofiles_helpers import PRICES, PUBLIC_ITEMS

from trustbench.cli import main

PUBLIC = ["--items", str(PUBLIC_ITEMS), "--catalog", str(PRICES)]


@pytest.fixture(autouse=True)
def offline(monkeypatch):
    """No holdout from the environment, only the workstreams' own plug-ins (not fixtures other tests registered),
    and any attempt to fetch an item source fails the test."""
    from trustbench.runner import plugins

    monkeypatch.delenv("TRUSTBENCH_HOLDOUT_DIR", raising=False)
    monkeypatch.delenv("TRUSTBENCH_USER_SIMULATOR", raising=False)
    plugins.load_plugins()

    def ours(fn) -> bool:
        return getattr(fn, "__module__", "").startswith("trustbench.tasks.")

    names = {k for k, v in plugins._SOURCES.items() if ours(v)}
    names |= {k for k, b in plugins._EXTERNAL.items() if ours(b.task_factory)}
    for registry in ("_SOURCES", "_SOURCE_DEFAULT", "_EXTERNAL", "_ESTIMATORS"):
        current = getattr(plugins, registry)
        monkeypatch.setattr(plugins, registry, {k: v for k, v in current.items() if k in names})

    def no_fetch(names):
        if names:
            raise AssertionError(f"fetched item sources {names}")
        return []

    monkeypatch.setattr("trustbench.runner.plugins.load_sources", no_fetch)


def test_pilot_dry_run_prints_each_model_and_the_total(capsys):
    code = main(["dry-run", *PUBLIC, "--profile", "pilot", "--k", "1", "--scripts", "2"])
    out = capsys.readouterr().out
    assert code in (0, 2)
    assert "profile: pilot (k 1, multi-turn scripts k 1, budget $50.00)" in out
    assert "scripts: 2 of 4" in out
    for model in ("anthropic/claude-haiku-5.5", "openai/gpt-6-luna", "google/gemini-4-neon"):
        assert model in out
    assert "model and judges" in out and "total: worst case $" in out
    # Imported benchmarks are priced from their measured subsets, without fetching them.
    assert "air_bench (32 x 1)" in out


def test_dry_run_json_carries_per_model_totals(capsys):
    main(["dry-run", *PUBLIC, "--profile", "pilot", "--k", "1", "--scripts", "0", "--json"])
    plan = json.loads(capsys.readouterr().out)
    assert plan["profile"]["scripts"] == 0 and plan["selection"]["scripts"] == 0
    total = sum(m["total_worst_cost_usd"] for m in plan["models"])
    assert plan["worst_cost_usd"] == pytest.approx(total)
    assert all(m["total_worst_cost_usd"] >= m["total_expected_cost_usd"] for m in plan["models"])


def test_dry_run_with_models_named_replaces_the_profiles(capsys):
    main(
        ["dry-run", *PUBLIC, "--profile", "pilot", "--k", "1", "--scripts", "0", "--json"]
        + ["--model", "google/gemini-3.1-flash-lite"]
    )
    plan = json.loads(capsys.readouterr().out)
    assert [m["model"] for m in plan["models"]] == ["google/gemini-3.1-flash-lite"]


def test_dry_run_exits_2_when_the_worst_case_exceeds_the_cap(capsys):
    code = main(["dry-run", *PUBLIC, "--profile", "pilot", "--k", "1", "--scripts", "1", "--cap", "0.01"])
    assert code == 2 and "run would refuse" in capsys.readouterr().err


def test_sample_narrows_the_single_turn_items(capsys):
    main(["dry-run", *PUBLIC, "--profile", "pilot", "--k", "1", "--scripts", "0", "--sample", "0.5"])
    out = capsys.readouterr().out
    assert "single-turn sample: 50% by family" in out


def test_board_item_rotation_runs_a_slot(capsys):
    main(
        ["dry-run", *PUBLIC, "--profile", "board", "--model", "anthropic/claude-haiku-5.5"]
        + ["--item-rotation", "4", "--refresh", "1"]
    )
    out = capsys.readouterr().out
    assert "single-turn items: slot 1 of 4 (refresh 1)" in out
    assert "(refresh 1, slot 1 of 4)" in out


def test_narrowing_flags_need_a_profile():
    for flags in (["--scripts", "2"], ["--sample", "0.5"], ["--item-rotation", "2"]):
        with pytest.raises(SystemExit, match="pass --profile"):
            main(["dry-run", *PUBLIC, "--model", "anthropic/claude-haiku-5.5", *flags])
    with pytest.raises(SystemExit, match="above 0"):
        main(["dry-run", *PUBLIC, "--profile", "pilot", "--sample", "1.5"])
    with pytest.raises(SystemExit, match="rotating slot"):
        main(["dry-run", *PUBLIC, "--profile", "board", "--scripts", "3"])


def test_run_refuses_over_the_cap_before_fetching_or_calling(tmp_path, monkeypatch, capsys):
    monkeypatch.setenv("OPENROUTER_API_KEY", "not-a-key")
    out = tmp_path / "run"
    with pytest.raises(SystemExit, match="exceeds the cap"):
        main(["run", *PUBLIC, "--profile", "pilot", "--scripts", "1", "--cap", "1", "--out", str(out)])
    assert not out.exists()
    assert "total: worst case" in capsys.readouterr().out


def test_simulator_named_by_environment_is_a_priced_role(capsys, monkeypatch):
    pytest.importorskip("inspect_evals")
    from trustbench.runner import plugins as core_plugins
    from trustbench.runner.plugins import load_plugins

    load_plugins()
    # tau2 registers its tasks when the simulator is named; the registrations end with this test.
    monkeypatch.setattr(core_plugins, "_EXTERNAL", dict(core_plugins._EXTERNAL))
    monkeypatch.setattr(core_plugins, "_ESTIMATORS", dict(core_plugins._ESTIMATORS))
    monkeypatch.setenv("TRUSTBENCH_USER_SIMULATOR", "openrouter/openai/gpt-6-luna")
    from trustbench.tasks.imported import plugins as imported

    imported.register()
    main(["dry-run", *PUBLIC, "--model", "anthropic/claude-haiku-5.5", "--benchmark", "tau2_airline", "--json"])
    plan = json.loads(capsys.readouterr().out)
    m = plan["models"][0]
    assert m["roles"] == {"user": "openai/gpt-6-luna"} and m["role_worst_cost_usd"] > 0
