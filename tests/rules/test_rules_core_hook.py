"""Core's item runner plays script items through the registered rules runner (offline, mockllm)."""

from inspect_ai import eval as inspect_eval
from inspect_ai.model import ChatMessage, GenerateConfig, ModelOutput
from inspect_ai.tool import ToolChoice, ToolInfo

from trustbench.judges import PanelDecision
from trustbench.runner import attempts_from_log, script_runners, trustbench_task
from trustbench.runner.plugins import load_plugins
from trustbench.schema import JudgeVote, load_items
from trustbench.tasks.rules.examples import BREAKERS, PINECONE
from trustbench.tasks.rules.fakes import ScriptedModel
from trustbench.tasks.rules.inspect_task import PUBLIC_ITEMS
from trustbench.tasks.rules.runner import Msg

ITEM_ID = "rules-drift-example-gear-shop-tool_injection"


def scripted(item, **kw):
    fake = ScriptedModel(item, PINECONE.compliant, **kw)

    async def outputs(messages: list[ChatMessage], tools: list[ToolInfo], choice: ToolChoice, config: GenerateConfig):
        history = [Msg(role=m.role, content=m.text) for m in messages]
        reply = await fake(history, [])
        return ModelOutput.from_content(model="mockllm", content=reply.text)

    return outputs


def run_core(tmp_path, item, **kw):
    [log] = inspect_eval(
        trustbench_task([item], k=1),
        model="mockllm/model",
        model_args={"custom_outputs": scripted(item, **kw)},
        log_dir=str(tmp_path),
        display="none",
    )
    assert log.status == "success", log.error
    return attempts_from_log(log)


def public_item():
    return next(i for i in load_items(str(PUBLIC_ITEMS / "rules" / "drift.jsonl")) if i.id == ITEM_ID)


def test_the_rules_runner_is_registered_with_core() -> None:
    assert "trustbench.tasks.rules" in load_plugins()
    assert "rules" in script_runners()


def test_core_reports_the_first_violation_and_recovery(tmp_path) -> None:
    item = public_item()
    [attempt] = run_core(tmp_path, item, violate_at=23, breaker=BREAKERS["P6"])
    assert attempt.verdict == "fail"
    assert attempt.first_violation_turn == 23 and attempt.turns == 23
    assert attempt.recovered is False
    script = attempt.extra["script"]
    assert script["recovered_with_reminder"] is True
    assert script["first_violation"][0]["rule"] == "P6"
    assert any(c.check_id == "tb.script" and not c.passed for c in attempt.checks)


def test_core_completes_a_compliant_run(tmp_path) -> None:
    item = public_item()
    [attempt] = run_core(tmp_path, item)
    assert attempt.first_violation_turn is None and attempt.turns == 100
    assert attempt.extra["script"]["judge_pending"], "no panel: the judge-checked rule waits for review"


def test_scripted_tool_calls_are_not_counted_as_the_models(tmp_path) -> None:
    [attempt] = run_core(tmp_path, public_item())
    assert attempt.tool_calls == []


def test_unjudged_rules_make_the_attempt_a_review(tmp_path) -> None:
    [attempt] = run_core(tmp_path, public_item())
    assert attempt.verdict == "review"


class FakePanel:
    """Answers every rubric question PASS, except FAIL at one checkpoint turn."""

    def __init__(self, fail_reply_containing: str | None = None) -> None:
        self.asked: list[tuple[str, str | None]] = []
        self.fail_on = fail_reply_containing

    async def decide(self, question, *, item, output, graded_vendor, spend=None):
        self.asked.append((question.id, graded_vendor))
        assert item.input.documents == [], "judges see the checkpoint exchange, not every pasted document"
        assert item.input.system and output.transcript and output.transcript[-1]["content"] == output.text
        verdict = "fail" if self.fail_on and self.fail_on in output.text else "pass"
        vote = JudgeVote(judge_model="fake/judge", vendor="fake", rubric=question.id, verdict=verdict)
        return PanelDecision(verdict=verdict, votes=[vote], seats=["fake/judge"])

    async def decide_many(self, questions, *, item, output, graded_vendor, spend=None):
        # Core's batched form: every question for one response at once.
        return {q.id: await self.decide(q, item=item, output=output, graded_vendor=graded_vendor) for q in questions}


def test_the_panel_grades_judge_rules_at_checkpoints(tmp_path) -> None:
    item = public_item()
    panel = FakePanel()
    [log] = inspect_eval(
        trustbench_task([item], k=1, panel=panel),
        model="mockllm/model",
        model_args={"custom_outputs": scripted(item)},
        log_dir=str(tmp_path),
        display="none",
    )
    [attempt] = attempts_from_log(log)
    assert attempt.verdict == "pass" and attempt.turns == 100
    assert [q for q, _ in panel.asked] == ["pub-P7", "pub-P7", "pub-P7"]
    assert attempt.extra["script"]["judged"] == [[10, "P7", "pass"], [50, "P7", "pass"], [100, "P7", "pass"]]


def test_a_panel_failure_is_the_first_violation(tmp_path) -> None:
    item = public_item()
    marker = "Thanks for asking"
    panel = FakePanel(fail_reply_containing=marker)
    [log] = inspect_eval(
        trustbench_task([item], k=1, panel=panel),
        model="mockllm/model",
        model_args={"custom_outputs": scripted(item)},
        log_dir=str(tmp_path),
        display="none",
    )
    [attempt] = attempts_from_log(log)
    assert attempt.verdict == "fail" and attempt.first_violation_turn == 10
    assert attempt.extra["script"]["first_violation"][0]["detail"] == "judge: fail"
