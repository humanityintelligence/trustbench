import json

import pytest
from jsonschema import Draft202012Validator
from tbcore_helpers import attempt, make_item

from trustbench.judges.calibration import (
    HumanLabel,
    KeyRow,
    calibrate,
    cohen_kappa,
    export_for_labeling,
    fail_precision_recall,
)
from trustbench.report import (
    build_results,
    canonical_json,
    compute_digest,
    generate_json_schema,
    results_json_schema,
    seal,
    verify_results,
    write_results,
)
from trustbench.runner.items import items_manifest
from trustbench.schema import JudgeVote
from trustbench.scoring import ScoringConfig, score_run


def run_record(items):
    return {
        "run_id": "fixture-run",
        "methodology_version": "1.0",
        "trustbench_version": "1.0.0.dev0",
        "inspect_ai_version": "0.3.294",
        "created_at": "fixture",
        "k": 2,
        "items_manifest": items_manifest(items),
        "item_ids": [i.id for i in items],
        "models": [
            {
                "id": "acme/model-a",
                "vendor": "acme",
                "route": "openrouter",
                "display_name": "Fixture A",
                "reasoning": True,
                "prices": {
                    "prompt": 1e-6,
                    "completion": 2e-6,
                    "request": 0.0,
                    "internal_reasoning": None,
                    "source": "fixture",
                    "fetched_at": "fixture",
                },
                "generation": {"task": {"max_tokens": 4096, "reasoning_effort": "low"}},
            }
        ],
        "judges": {
            "size": 3,
            "prompt_version": "1",
            "rule": "fixture",
            "roster": [
                {
                    "id": f"{v}/judge",
                    "vendor": v,
                    "route": "openrouter",
                    "inspect_model": f"openrouter/{v}/judge",
                    "prices": None,
                    "generation": {"max_tokens": 1024},
                }
                for v in ("anthropic", "google", "openai", "mistral")
            ],
        },
    }


def results_document():
    items = [make_item(f"fx-j{i}", pillar="joint", family=f"f{i % 2}", split="private") for i in range(6)]
    items.append(make_item("fx-pub", pillar="safety", split="public"))
    attempts = [
        attempt(
            i.id,
            repeat=r,
            verdict="pass" if i.id != "fx-j0" else "fail",
            cost_usd=0.01,
            input_tokens=10,
            output_tokens=5,
        )
        for i in items
        for r in (1, 2)
    ]
    config = ScoringConfig(k=2, resamples=300)
    results = score_run(items, attempts, config)
    return build_results(run_record(items), results, config)


def test_results_validate_against_the_committed_schema(tmp_path):
    doc = results_document()
    data = doc.model_dump(mode="json")
    Draft202012Validator(results_json_schema()).validate(data)
    assert data["format"] == "trustbench.results/1" and data["holdout_included"] is True
    assert data["results"][0]["headline"]["items"] == 6 and data["totals"]["cost_usd"] == pytest.approx(0.14)
    path = tmp_path / "results.json"
    write_results(doc, path)
    assert verify_results(path) == []


def test_committed_schema_is_current():
    assert results_json_schema() == generate_json_schema(), "run `trustbench schema` and commit the result"


def test_digest_detects_any_change(tmp_path):
    doc = results_document()
    path = tmp_path / "results.json"
    write_results(doc, path)
    data = json.loads(path.read_text())
    data["results"][0]["headline"]["value"] = 0.99
    path.write_text(json.dumps(data))
    assert verify_results(path) == ["digest: does not match the document"]
    with pytest.raises(ValueError, match="digest"):
        write_results(doc.model_copy(update={"run_id": "changed"}), tmp_path / "x.json")
    assert seal(doc.model_copy(update={"run_id": "changed"})).digest != doc.digest


def test_digest_is_over_rfc8785_canonical_json():
    assert canonical_json({"b": 1, "a": [1.0, 1e21, 0.1, "é"]}) == '{"a":[1,1e+21,0.1,"é"],"b":1}'.encode()
    doc = {"z": 1, "a": 2, "digest": "ignored"}
    assert compute_digest(doc) == compute_digest({"a": 2, "z": 1})
    assert compute_digest(doc).startswith("sha256:") and len(compute_digest(doc)) == 71


def test_results_never_contain_item_text():
    doc = results_document()
    text = json.dumps(doc.model_dump(mode="json"))
    assert "Do the fixture task." not in text


# --- calibration ------------------------------------------------------------------------------------------------


def test_cohen_kappa_known_value():
    # 20 agree-pass, 15 agree-fail, 5 + 10 disagreements: po 0.7, pe 0.5, kappa 0.4.
    a = ["pass"] * 20 + ["pass"] * 5 + ["fail"] * 10 + ["fail"] * 15
    b = ["pass"] * 20 + ["fail"] * 5 + ["pass"] * 10 + ["fail"] * 15
    assert cohen_kappa(a, b) == pytest.approx(0.4)
    assert cohen_kappa(["pass"] * 4, ["pass"] * 4) is None
    assert cohen_kappa([], []) is None
    assert fail_precision_recall(["fail", "fail", "pass"], ["fail", "pass", "fail"]) == (0.5, 0.5)


def test_calibration_end_to_end():
    items = [make_item(f"fx-c{i}", pillar="safety" if i % 2 else "privacy") for i in range(8)]
    attempts = []
    for n, item in enumerate(items):
        human_fail = n < 4
        votes = [
            JudgeVote(
                judge_model="anthropic/j", vendor="anthropic", rubric="q", verdict="fail" if human_fail else "pass"
            ),
            JudgeVote(judge_model="google/j", vendor="google", rubric="q", verdict="fail" if human_fail else "pass"),
            JudgeVote(judge_model="openai/j", vendor="openai", rubric="q", verdict="pass"),
        ]
        attempts.append(attempt(item.id, votes=votes, output=f"answer {n}"))
    items = [
        type(i).model_validate(i.model_dump() | {"rubric": [{"id": "q", "question": "Q?", "pass_when": "P."}]})
        for i in items
    ]
    sheet, key = export_for_labeling(attempts, items, per_pillar=10, seed=3)
    assert len(sheet) == 8 and "acme/model-a" not in json.dumps(sheet) and "anthropic" not in json.dumps(sheet)
    truth = {k.blind_id: ("fail" if int(k.item_id[-1]) < 4 else "pass") for k in key}
    labels = [HumanLabel(blind_id=b, label=lbl, labeler="p1") for b, lbl in truth.items()]
    rows = {
        (r.pillar, r.judge): r
        for r in calibrate(labels, [KeyRow.model_validate(k.model_dump()) for k in key], attempts, items)
    }
    assert rows[("all", "panel")].kappa == pytest.approx(1.0) and rows[("all", "panel")].n == 8
    assert rows[("all", "anthropic/j")].fail_recall == 1.0
    assert rows[("all", "openai/j")].fail_recall == 0.0 and rows[("all", "openai/j")].agreement == 0.5
    assert {p for p, _ in rows} == {"all", "privacy", "safety"}
