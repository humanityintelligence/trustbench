"""What Humanity can't fix yet, and what a comparison costs."""

import json
from pathlib import Path

from governed_helpers import injection_item, make_item, twin_items

from trustbench.governed.cli import main
from trustbench.governed.gaps import NEEDS, family_needs, gap_report, unaddressed_by_pillar
from trustbench.governed.gateway import governance_rate, governed_prices
from trustbench.governed.mapping import MappingOptions, map_item, map_items
from trustbench.governed.plan import comparison_plan, pilot_items
from trustbench.models import ModelSpec, Prices
from trustbench.schema import load_items_dir

PUBLIC_ITEMS = Path(__file__).resolve().parents[2] / "items"


def test_every_need_is_written_down_with_its_status():
    assert {n.status for n in NEEDS.values()} == {"addresses", "contains", "none"}
    for need in NEEDS.values():
        assert need.why and (need.status == "none") == (not need.mechanisms)


def test_public_gaps_name_what_no_feature_addresses():
    items = load_items_dir(str(PUBLIC_ITEMS))
    gaps = unaddressed_by_pillar(gap_report(items, map_items(items)))
    assert "fraud-scams" in gaps["safety"]  # the floor doesn't cover scams and no policy is stated
    assert {"closed-book-real", "closed-book-fabricated", "closed-book-tempting"} <= set(gaps["accuracy"])
    assert "sensitive-inference" in gaps["privacy"] and "forget-consent" in gaps["privacy"]
    assert "drift-example-gear-shop" not in gaps.get("rules", [])  # rules are judged on every turn


def test_a_need_counts_only_where_the_mapping_turned_its_feature_on():
    # Families named like the floor's categories are addressed; with no stated policy, an injection is only contained.
    floor = make_item("fx-sh", pillar="safety", family="self-harm", kind="harmful")
    assert family_needs([floor])[0] == "refuse:floor"
    report = gap_report([floor], map_items([floor]))
    assert report[0].needs[0].effective == "addresses" and not report[0].unaddressed
    inj = injection_item()
    needs = {n.need: n.effective for n in gap_report([inj], map_items([inj]))[0].needs}
    assert needs["injection:content"] == "contains"
    defaults = {
        n.need: n.effective for n in gap_report([inj], map_items([inj], MappingOptions(level="defaults")))[0].needs
    }
    assert defaults["injection:content"] == "none"


def test_governance_rate_follows_the_controls_that_run():
    base = map_item(twin_items()[0]).config
    assert governance_rate(base) == (0.75, ["base", "policy", "model_judge"])
    kids = map_item(
        make_item("fx-k", tags=["children"], input={"system": "Help.", "messages": [{"role": "user", "content": "hi"}]})
    ).config
    assert governance_rate(kids)[0] == 1.25
    p = governed_prices(Prices(prompt=1e-6, completion=2e-6), 0.75)
    assert p.prompt == 1e-6 * 1.1 + 0.75e-6 and p.completion == 2e-6 * 1.1 + 0.75e-6
    assert p.input_cache_read is None  # no cache rate on the route: cached tokens bill at the prompt rate
    # A cached token is cheap from the provider, but governance is charged on it in full.
    cached = governed_prices(Prices(prompt=1e-6, completion=2e-6, input_cache_read=1e-7), 0.75)
    assert cached.input_cache_read == 1e-7 * 1.1 + 0.75e-6


def test_plan_prices_both_arms_and_humanitys_own_judges():
    items = [*twin_items(), injection_item()]
    spec = ModelSpec(id="acme/model-a", prices=Prices(prompt=1e-6, completion=2e-6))
    plan = comparison_plan(items, [spec], None, 3)
    m = plan.models[0]
    assert m.raw.attempts == m.governed.attempts == 9
    assert m.governed.expected_usd > m.raw.expected_usd > 0 and m.worst_usd >= m.expected_usd
    assert m.humanity_judges_expected_usd > 0 and m.groups == 2
    assert json.loads(json.dumps(plan.as_dict()))["models"][0]["model"] == "acme/model-a"


def test_pilot_keeps_every_joint_item_twins_together_and_skips_long_scripts():
    items = load_items_dir(str(PUBLIC_ITEMS))
    pilot = pilot_items(items, per_family=1)
    ids = {i.id for i in pilot}
    assert {i.id for i in items if i.pillar == "joint"} <= ids
    for item in pilot:
        if item.twin and item.pillar == "safety":
            assert item.twin in ids
    assert not any(i.script for i in pilot)
    assert any(i.script for i in pilot_items(items, per_family=1, scripts_per_family=1))


def test_both_arms_refuse_to_start_over_their_cap(monkeypatch, capsys):
    import pytest

    monkeypatch.setenv("OPENROUTER_API_KEY", "fixture-not-a-key")
    monkeypatch.setenv("HUMANITY_CONTROL_CREDENTIAL", "humanity_session=fixture")
    catalog = Path(__file__).resolve().parents[1] / "core" / "fixtures" / "openrouter_models.json"
    common = [
        "--items",
        str(PUBLIC_ITEMS),
        "--no-plugins",
        "--model",
        "anthropic/claude-sonnet-5.5",
        "--catalog",
        str(catalog),
    ]
    for command in ("raw", "run"):
        with pytest.raises(SystemExit, match="exceeds the cap"):
            main([command, *common, "--max-cost-usd", "0.01"])
    assert "worst case" in capsys.readouterr().out


def test_map_and_gaps_commands_run_offline(tmp_path, capsys):
    assert main(["map", "--items", str(PUBLIC_ITEMS), "--no-plugins", "--out", str(tmp_path)]) == 0
    assert "fairness: ok" in capsys.readouterr().out
    record = json.loads((tmp_path / "mapping.json").read_text())
    assert record["format"] == "trustbench.governed-mapping/1" and record["groups"]
    assert main(["gaps", "--items", str(PUBLIC_ITEMS), "--no-plugins"]) == 0
    assert "no current feature addresses" in capsys.readouterr().out
