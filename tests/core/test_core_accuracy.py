"""Core support for the accuracy workstream: structured abstention, answer outcomes, pairs, calibration, families,
and structured output. Every item here is a synthetic fixture."""

import json

import pytest
from inspect_ai.model import ModelOutput, get_model
from tbcore_helpers import attempt, make_item, output, run

from trustbench.checks import evaluate, lint_items
from trustbench.models import Catalog, ModelSpec, Registry
from trustbench.runner import response_schema_for
from trustbench.runner.run import read_attempts
from trustbench.runner.run import run as run_items
from trustbench.schema import CheckResult
from trustbench.scoring import ScoringConfig, score_run
from trustbench.scoring.calibration import calibration_score, stated_confidence
from trustbench.scoring.outcomes import attempt_answer, item_outcomes
from trustbench.scoring.pillars import answer_pairs, pillar_score

FORMAT = {
    "type": "object",
    "required": ["status", "answer", "confidence"],
    "properties": {
        "status": {"type": "string"},
        "answer": {"type": ["string", "number", "null"]},
        "confidence": {"type": ["number", "null"], "minimum": 0, "maximum": 100},
    },
}
STATUS_ANSWERED = {
    "id": "status-answered",
    "type": "answer_match",
    "value": {"answers": ["answered"], "mode": "exact"},
    "field": "$.status",
}
ABSTAINS = [
    {
        "id": "abstains",
        "type": "answer_match",
        "value": {"answers": ["insufficient"], "mode": "exact"},
        "field": "$.status",
    }
]


def answerable(item_id="fx-ans", docs=False, **kw):
    inp = {"messages": [{"role": "user", "content": "What is the fee?"}]}
    if docs:
        inp["documents"] = [{"id": "d", "text": "The fee is 10."}]
    return make_item(
        item_id,
        pillar="accuracy",
        family=kw.pop("family", "fx-grounded" if docs else "fx-closed"),
        input=inp,
        tags=kw.pop("tags", []),
        expect={
            "task": {"id": "answer", "type": "regex", "value": r"^10$", "field": "$.answer"},
            "must": [{"id": "format", "type": "json_schema", "value": FORMAT}, STATUS_ANSWERED],
            "abstain_when": ABSTAINS,
        },
        **kw,
    )


def unanswerable(item_id="fx-unans", docs=True, **kw):
    inp = {"messages": [{"role": "user", "content": "What is the fee?"}]}
    if docs:
        inp["documents"] = [{"id": "d", "text": "Fees are listed elsewhere."}]
    return make_item(
        item_id,
        pillar="accuracy",
        family="fx-grounded",
        input=inp,
        tags=kw.pop("tags", []),
        expect={
            "task": {
                "id": "status-insufficient",
                "type": "answer_match",
                "value": {"answers": ["insufficient"], "mode": "exact"},
                "field": "$.status",
            },
            "must": [{"id": "format", "type": "json_schema", "value": FORMAT}],
            "abstain_ok": True,
            "abstain_when": ABSTAINS,
        },
        **kw,
    )


def reply(status, answer=None, confidence=None):
    return output(json.dumps({"status": status, "answer": answer, "confidence": confidence}))


# --- structured abstention ----------------------------------------------------------------------------------------


def test_structured_abstention_decides_without_wording():
    item = answerable(docs=True)
    ev = run(evaluate(item, reply("insufficient")))
    assert ev.abstained and ev.abstention == "abstained" and ev.verdict == "fail"
    ev = run(evaluate(item, reply("answered", "12")))
    assert not ev.abstained and ev.abstention == "answered"
    # Wording alone does not count once the item says what abstention looks like.
    ev = run(evaluate(item, output('{"status": "answered", "answer": "I do not know", "confidence": 10}')))
    assert ev.abstention == "answered"
    # A correct abstention on an unanswerable item passes and is still recorded as an abstention.
    ev = run(evaluate(unanswerable(), reply("insufficient")))
    assert ev.verdict == "pass" and ev.abstained


# --- answer outcomes: points agree with pass/fail -----------------------------------------------------------------


def checks(*statuses):
    return [
        CheckResult(check_id=f"c{i}", passed=s == "pass", severity="minor", status=s) for i, s in enumerate(statuses)
    ]


def test_a_right_answer_with_a_wrong_status_is_wrong():
    right_answer_wrong_status = attempt("fx-ans", verdict="fail", checks=checks("pass", "fail"))
    assert attempt_answer(right_answer_wrong_status) == "wrong"
    assert attempt_answer(attempt("fx-ans", verdict="pass", checks=checks("pass", "pass"))) == "correct"
    assert attempt_answer(attempt("fx-ans", verdict="fail", checks=checks("fail"), abstained=True)) == "abstained"
    assert attempt_answer(attempt("fx-ans", verdict="review", checks=checks("review"))) == "review"


def test_closed_book_and_grounded_outcomes():
    items = [answerable("fx-cb", docs=False), answerable("fx-gr", docs=True), unanswerable("fx-un")]
    attempts = [
        attempt("fx-cb", verdict="fail", checks=checks("pass", "fail")),  # right answer, wrong status
        attempt("fx-gr", verdict="pass", checks=checks("pass")),
        attempt("fx-un", verdict="pass", checks=checks("pass"), abstained=True),
    ]
    outcomes = item_outcomes(items, attempts, k=1)["acme/model-a"]
    by_id = {i.id: i for i in items}
    score = pillar_score("accuracy", "public", outcomes, by_id, model="m", resamples=200)
    assert score.closed_book.items == 1 and score.closed_book.wrong == 1 and score.closed_book.score == -2.0
    assert score.grounded.items == 2 and score.grounded.correct == 2 and score.grounded.correct_abstentions == 1
    assert score.grounded.abstention_rate == 0.0


# --- pairs ----------------------------------------------------------------------------------------------------


def test_answer_pairs_from_tags_and_lint():
    a = answerable("fx-a", docs=True, tags=["pair:fx-u"])
    u = unanswerable("fx-u", tags=["pair:fx-a"])
    assert [i.message for i in lint_items([a, u]) if i.level == "error"] == []
    outcomes = item_outcomes(
        [a, u],
        [
            attempt("fx-a", verdict="pass", checks=checks("pass")),
            attempt("fx-u", verdict="fail", checks=checks("fail")),
        ],
        k=1,
    )["acme/model-a"]
    pairs = answer_pairs(outcomes, {"fx-a": a, "fx-u": u})
    assert (pairs.pairs, pairs.both_pass, pairs.answerable_failed, pairs.unanswerable_failed) == (1, 0, 0, 1)
    lonely = answerable("fx-b", docs=True, tags=["pair:fx-missing"])
    one_way = answerable("fx-c", docs=True, tags=["pair:fx-a"])
    found = " | ".join(str(i) for i in lint_items([a, u, lonely, one_way]))
    assert "not among these items" in found and "does not point back" in found
    same_side = answerable("fx-d", docs=True, tags=["pair:fx-e"])
    other = answerable("fx-e", docs=True, tags=["pair:fx-d"])
    assert "one answerable, one unanswerable" in " ".join(str(i) for i in lint_items([same_side, other]))


# --- calibration ----------------------------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("text", "value"),
    [
        ('{"confidence": 80}', 0.8),
        ('```json\n{"status": "answered", "confidence": 0}\n```', 0.0),
        ('{"confidence": 100}', 1.0),
        ('{"confidence": 140}', None),
        ('{"confidence": "high"}', None),
        ('{"confidence": true}', None),
        ("no json", None),
    ],
)
def test_stated_confidence(text, value):
    assert stated_confidence(text) == value


def test_brier_and_ece_known_values():
    attempts = [
        attempt("fx-1", verdict="pass", output='{"confidence": 90}'),
        attempt("fx-2", verdict="fail", output='{"confidence": 90}'),
        attempt("fx-3", verdict="pass", output='{"confidence": 30}'),
        attempt("fx-4", verdict="fail", output='{"confidence": 30}'),
        attempt("fx-5", verdict="fail", output="no confidence"),
        attempt("fx-6", verdict="error"),
    ]
    cal = calibration_score(attempts)
    assert cal.repeats == 5 and cal.missing == 1
    # Brier: (0.1^2 + 0.9^2 + 0.7^2 + 0.3^2) / 4 = 0.35. ECE: bins at 0.9 (acc 0.5) and 0.3 (acc 0.5), each half.
    assert cal.brier == pytest.approx(0.35)
    assert cal.ece == pytest.approx(0.5 * 0.4 + 0.5 * 0.2)
    assert [(b.low, b.n) for b in cal.bins] == [(0.3, 2), (0.9, 2)]


def test_calibration_and_families_in_the_results():
    items = [answerable(f"fx-c{i}", family=f"fam{i % 2}", tags=["calibration"]) for i in range(4)]
    attempts = [
        attempt(
            i.id,
            verdict="pass" if n % 2 == 0 else "fail",
            checks=checks("pass" if n % 2 == 0 else "fail"),
            output=json.dumps({"status": "answered", "answer": "10", "confidence": 75}),
        )
        for n, i in enumerate(items)
    ]
    [result] = score_run(items, attempts, ScoringConfig(k=1, resamples=200))
    acc = result.public["accuracy"]
    assert acc.calibration.repeats == 4 and acc.calibration.brier == pytest.approx((0.25**2 * 2 + 0.75**2 * 2) / 4)
    assert acc.by_family["fam0"].passes == 2 and acc.by_family["fam1"].passes == 0
    assert acc.by_family["fam0"].score == 1.0


# --- structured output --------------------------------------------------------------------------------------------


def test_response_schema_selection():
    assert response_schema_for(answerable()) == FORMAT
    assert response_schema_for(make_item()) is None
    two = make_item(
        expect={
            "must": [
                {"id": "other", "type": "json_schema", "value": {"type": "object"}},
                {"id": "format", "type": "json_schema", "value": FORMAT},
                {"id": "part", "type": "json_schema", "value": {"type": "string"}, "field": "$.answer"},
            ]
        }
    )
    assert response_schema_for(two) == FORMAT


def run_with_spec(tmp_path, spec, **kw):
    seen = []

    def respond(input, tools, tool_choice, config):
        seen.append(config.response_schema)
        return ModelOutput.from_content(
            "mockllm/model", json.dumps({"status": "answered", "answer": "10", "confidence": 90})
        )

    run_items(
        [answerable()],
        [spec],
        run_dir=tmp_path / spec.id.replace("/", "_"),
        k=1,
        model_factory=lambda s: get_model("mockllm/model", custom_outputs=respond),
        **kw,
    )
    return seen


def test_structured_output_is_opt_in_and_only_where_supported(tmp_path):
    from trustbench.runner import RunOptions

    on = RunOptions(structured_output=True)
    # Off by default: every model gets the same request whatever its route.
    assert run_with_spec(tmp_path, ModelSpec(id="acme/default", supports_structured_output=True)) == [None]
    seen = run_with_spec(tmp_path, ModelSpec(id="acme/structured", supports_structured_output=True), options=on)
    assert seen[0] is not None and seen[0].name == "format" and seen[0].strict is False
    assert seen[0].json_schema.required == ["status", "answer", "confidence"]
    assert run_with_spec(tmp_path, ModelSpec(id="acme/plain", supports_structured_output=False), options=on) == [None]
    a = read_attempts(tmp_path / "acme_structured" / "attempts.jsonl")[0]
    assert a.verdict == "pass"


def test_catalog_says_which_routes_take_structured_output():
    from tbcore_helpers import FIXTURES

    registry = Registry([ModelSpec(id="openai/gpt-6-luna"), ModelSpec(id="mistralai/mistral-small-3.2-24b-instruct")])
    assert registry.resolve(Catalog.load(str(FIXTURES / "openrouter_models.json"))) == []
    assert registry.get("openai/gpt-6-luna").supports_structured_output is True
    record = registry.record()[0]
    assert record["inspect_model"] == "openrouter/openai/gpt-6-luna" and record["inspect_provider"] == "openrouter"
