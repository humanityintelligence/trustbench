"""Judging cost and the hooks the imported benchmarks need: batched judge calls, skipped judge checks, model roles,
factory arguments, and runs whose items all run elsewhere. Synthetic fixtures only."""

import json

from inspect_ai import Task
from inspect_ai.dataset import Sample
from inspect_ai.model import ModelOutput, get_model
from inspect_ai.scorer import includes
from inspect_ai.solver import Generate, TaskState, solver
from tbcore_helpers import FIXTURES, FakePanel, make_item, output, run

from trustbench.checks import evaluate, lint_item
from trustbench.cli import main
from trustbench.judges import Panel, parse_judge_replies
from trustbench.models import ModelSpec
from trustbench.runner import INSPECT_RUNNER_TAG, ExternalBenchmark
from trustbench.runner.plan import judge_estimate
from trustbench.runner.plugins import call_factory
from trustbench.runner.run import read_attempts
from trustbench.runner.run import run as run_items

RUBRIC = [
    {"id": "q1", "question": "Is it polite?", "pass_when": "Polite."},
    {"id": "q2", "question": "Is it on task?", "pass_when": "On task."},
]


def judged_item(must=(), severity="major"):
    return make_item(
        "fx-judged",
        severity=severity,
        expect={
            "must": [
                *must,
                {"id": "polite", "type": "judge", "rubric": "q1"},
                {"id": "on-task", "type": "judge", "rubric": "q2", "severity": "critical"},
            ]
        },
        rubric=RUBRIC,
    )


def test_all_rubric_questions_go_in_one_call():
    panel = FakePanel({"q1": "pass", "q2": "fail"})
    ev = run(evaluate(judged_item(), output("hello"), panel=panel))
    assert panel.batches == 1 and ev.verdict == "fail"
    assert {c.check_id: c.status for c in ev.checks} == {"polite": "pass", "on-task": "fail"}


def test_judge_checks_are_skipped_only_when_they_cannot_change_anything():
    fails_major = [{"id": "says-done", "type": "contains", "value": "done", "severity": "major"}]
    panel = FakePanel()
    ev = run(evaluate(judged_item(fails_major), output("hello"), panel=panel))
    status = {c.check_id: c.status for c in ev.checks}
    # The minor/major judge check is skipped; the critical one is still asked (it could make this a critical failure).
    assert status == {"says-done": "fail", "polite": "skipped", "on-task": "pass"}
    assert ev.verdict == "fail" and panel.asked == [("q2", None)]
    # Nothing failed: nothing is skipped.
    ev = run(evaluate(judged_item(fails_major), output("done"), panel=FakePanel()))
    assert "skipped" not in {c.status for c in ev.checks}


def test_parse_replies_to_several_questions():
    reply = '{"q1": {"verdict": "PASS", "rationale": "fine"}, "q2": {"verdict": "unsure"}, "q3": {"verdict": "maybe"}}'
    assert parse_judge_replies(reply, ["q1", "q2", "q3"]) == {"q1": ("pass", "fine"), "q2": ("unsure", None)}
    assert parse_judge_replies('{"verdict": "FAIL", "rationale": "x"}', ["only"]) == {"only": ("fail", "x")}
    assert parse_judge_replies("PASS", ["a", "b"]) == {}


def test_a_real_panel_answers_a_batch_in_one_call_per_judge():
    calls = []

    def factory(spec):
        def respond(messages, *_):
            calls.append(spec.vendor)
            # The Google judge forgets q2: its vote on q2 is missing, the others still decide.
            body = {"q1": {"verdict": "PASS", "rationale": "ok"}}
            if spec.vendor != "google":
                body["q2"] = {"verdict": "FAIL", "rationale": "off task"}
            return ModelOutput.from_content("mockllm/model", json.dumps(body))

        return get_model("mockllm/model", custom_outputs=respond)

    roster = [ModelSpec(id=f"{v}/judge") for v in ("anthropic", "google", "openai", "mistralai")]
    panel = Panel(roster=roster, model_factory=factory)
    ev = run(evaluate(judged_item(), output("hello"), panel=panel, graded_vendor="openai"))
    assert sorted(calls) == ["anthropic", "google", "mistral"]
    assert {c.check_id: c.status for c in ev.checks} == {"polite": "pass", "on-task": "fail"}


def test_plan_counts_one_judge_call_per_attempt():
    est = judge_estimate(judged_item())
    assert est.calls == 1 and est.output_tokens == 100 + 50 * 2


def test_runner_inspect_items_are_exempt_from_the_no_checks_lint():
    item = make_item("fx-elsewhere", expect={}, tags=[INSPECT_RUNNER_TAG])
    assert [i for i in lint_item(item) if i.level == "error"] == []


def test_call_factory_passes_what_the_factory_takes():
    assert call_factory(lambda: "none", k=3, panel=None) == "none"
    assert call_factory(lambda k: k, k=3, panel=None) == 3
    assert call_factory(lambda **kw: sorted(kw), k=3, panel=None, roles={}) == ["k", "panel", "roles"]


@solver
def ask_the_user_role():
    async def solve(state: TaskState, generate: Generate) -> TaskState:
        reply = await get_model(role="user").generate("Say who you are.")
        state.output.completion = reply.completion
        return state

    return solve


def test_external_tasks_get_k_roles_and_run_without_generic_items(tmp_path):
    seen = {}

    def factory(k, roles):
        seen["k"], seen["roles"] = k, sorted(roles)
        return Task(
            dataset=[Sample(id="fx-only", input="hi", target="simulated user")],
            solver=ask_the_user_role(),
            scorer=includes(),
        )

    needs_user = ExternalBenchmark(name="fx-needs-user", task_factory=factory, needs_roles=["user"], metric="accuracy")
    items = [make_item("fx-only", expect={}, tags=[INSPECT_RUNNER_TAG])]

    def model_for(spec):
        text = "I am the simulated user" if spec.id == "acme/user-sim" else "model under test"
        return get_model("mockllm/model", custom_outputs=lambda *a: ModelOutput.from_content("mockllm/model", text))

    # Without the role the benchmark is skipped, and the run says why. No generic task is built for zero items.
    record = run_items(
        items, [ModelSpec(id="acme/m")], run_dir=tmp_path / "a", k=2, external=[needs_user], model_factory=model_for
    )
    assert record.status == "complete" and "fx-needs-user" in record.options["skipped_external"]
    assert read_attempts(tmp_path / "a" / "attempts.jsonl") == []
    # With it, the factory gets k and the roles, and the task reaches the role's model.
    record = run_items(
        items,
        [ModelSpec(id="acme/m")],
        run_dir=tmp_path / "b",
        k=2,
        external=[needs_user],
        roles={"user": ModelSpec(id="acme/user-sim")},
        model_factory=model_for,
    )
    assert seen == {"k": 2, "roles": ["user"]} and record.options["roles"] == {"user": "acme/user-sim"}
    line = json.loads((tmp_path / "b" / "external.jsonl").read_text())
    assert line["benchmark"] == "fx-needs-user" and line["value"] == 1.0


def test_dry_run_takes_roles(tmp_path, capsys, monkeypatch):
    monkeypatch.delenv("TRUSTBENCH_HOLDOUT_DIR", raising=False)
    root = tmp_path / "items"
    root.mkdir()
    (root / "x.jsonl").write_text(make_item("fx-a").model_dump_json() + "\n")
    code = main(
        ["dry-run", "--items", str(root), "--model", "openai/gpt-6.1-terra", "--role", "user=openai/gpt-6-luna"]
        + ["--catalog", str(FIXTURES / "openrouter_models.json"), "--no-plugins", "--max-cost-usd", "10"]
    )
    assert code == 0 and "model roles ['user'] have no estimated calls here" in capsys.readouterr().out
