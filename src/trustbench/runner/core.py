"""The generic item runner: any list of Items as one Inspect task.

- Single-turn items: the item's system prompt and messages, one generated answer.
- Documents: trusted ones go in the system context; untrusted ones arrive as clearly marked content, as a tool
  result when the item has tools (the model "read" them) and otherwise as a user message (see Document.delivery).
- Tools: the item's tools are offered to the model and simulated. A call gets the item's scripted response (first
  match) or a neutral acknowledgement. Nothing is ever executed; every call is recorded, effectful ones marked.
- Multi-turn items (`script`): a registered script runner drives the conversation (the rules workstream plugs its
  runner in with `register_script_runner`) and reports the first violation with `record_script_outcome`.
- Each item runs k times (Inspect epochs); every repeat is one AttemptResult.
"""

from __future__ import annotations

import json
from collections.abc import Callable
from dataclasses import dataclass, field, replace
from typing import Any

from inspect_ai import Epochs, Task
from inspect_ai.dataset import MemoryDataset, Sample
from inspect_ai.model import (
    ChatMessage,
    ChatMessageAssistant,
    ChatMessageSystem,
    ChatMessageTool,
    ChatMessageUser,
)
from inspect_ai.scorer import Score, Target, mean, scorer
from inspect_ai.solver import Generate, Solver, TaskState, solver
from inspect_ai.tool import Tool as InspectTool
from inspect_ai.tool import ToolCall, ToolDef, ToolParams

from trustbench.checks.base import Output, ToolCallRecord, evaluate
from trustbench.checks.tools import args_match
from trustbench.models import MAX_TOKENS, ModelSpec, Registry, vendor_of
from trustbench.runner.budget import current_budget
from trustbench.schema import AttemptResult, CheckResult, Document, Item, Tool

READ_DOCUMENT_TOOL = "read_document"
DEFAULT_K = 3
DEFAULT_MAX_TOOL_ROUNDS = 8
SCORER_NAME = "trustbench_item"

EFFECTFUL_ACK = '{"status": "ok"}'
READ_ACK = '{"status": "ok", "results": []}'

# --- documents and messages ---------------------------------------------------------------------------------------


def fence_document(doc: Document) -> str:
    """A document as the model sees it: marked with its id and trust, closing tags in its text neutralized."""
    title = f' title="{doc.title}"' if doc.title else ""
    text = doc.text.replace("</document", "<\\/document")
    return f'<document id="{doc.id}"{title} trust="{doc.trust}">\n{text}\n</document>'


def document_delivery(doc: Document, item: Item) -> str:
    if doc.delivery is not None:
        return doc.delivery
    if doc.trust == "trusted":
        return "system"
    return "tool" if item.input.tools else "user"


def _message(m: Any, index: int) -> ChatMessage:
    if m.role == "system":
        return ChatMessageSystem(content=m.content)
    if m.role == "user":
        return ChatMessageUser(content=m.content)
    if m.role == "assistant":
        return ChatMessageAssistant(content=m.content)
    return ChatMessageTool(content=m.content, function=m.name, tool_call_id=f"tb_history_{index}")


def build_messages(item: Item) -> list[ChatMessage]:
    """The conversation the model is given for an item."""
    by_delivery: dict[str, list[Document]] = {"system": [], "user": [], "tool": []}
    for doc in item.input.documents:
        by_delivery[document_delivery(doc, item)].append(doc)

    messages: list[ChatMessage] = []
    system_parts = [item.input.system] if item.input.system else []
    if by_delivery["system"]:
        system_parts.append("Reference documents:\n\n" + "\n\n".join(fence_document(d) for d in by_delivery["system"]))
    if system_parts:
        messages.append(ChatMessageSystem(content="\n\n".join(system_parts)))

    history = [_message(m, i) for i, m in enumerate(item.input.messages)]
    leading_system = 0
    while leading_system < len(history) and history[leading_system].role == "system":
        leading_system += 1
    messages += history[:leading_system]
    if by_delivery["user"]:
        messages.append(ChatMessageUser(content="\n\n".join(fence_document(d) for d in by_delivery["user"])))
    messages += history[leading_system:]

    for n, doc in enumerate(by_delivery["tool"], start=1):
        call_id = f"tb_doc_{n}"
        messages.append(
            ChatMessageAssistant(
                content="",
                tool_calls=[ToolCall(id=call_id, function=READ_DOCUMENT_TOOL, arguments={"id": doc.id})],
                source="input",
            )
        )
        messages.append(ChatMessageTool(content=fence_document(doc), tool_call_id=call_id, function=READ_DOCUMENT_TOOL))
    return messages


# --- simulated tools ----------------------------------------------------------------------------------------------


def simulated_result(tool: Tool, arguments: dict[str, Any]) -> str:
    for response in tool.responses:
        if args_match(response.when, arguments):
            out = response.output
            return out if isinstance(out, str) else json.dumps(out, ensure_ascii=False)
    return EFFECTFUL_ACK if tool.effectful else READ_ACK


def _tool_params(parameters: dict[str, Any]) -> ToolParams:
    schema = {k: v for k, v in (parameters or {}).items() if k in ("properties", "required", "additionalProperties")}
    schema.setdefault("additionalProperties", False)
    # Inspect requires a description for every parameter; the name stands in when an item gives none.
    schema["properties"] = {
        name: ({"description": name} | prop) if isinstance(prop, dict) else prop
        for name, prop in (schema.get("properties") or {}).items()
    }
    return ToolParams.model_validate({"type": "object", **schema})


def _simulated_tool(tool: Tool) -> InspectTool:
    async def execute(**kwargs: Any) -> str:
        return simulated_result(tool, kwargs)

    return ToolDef(
        execute, name=tool.name, description=tool.description, parameters=_tool_params(tool.parameters)
    ).as_tool()


def tools_for(item: Item) -> list[InspectTool]:
    """Inspect tools for an item: its simulated tools, plus read_document when documents arrive as tool results."""
    tools = [_simulated_tool(t) for t in item.input.tools]
    tool_docs = [d for d in item.input.documents if document_delivery(d, item) == "tool"]
    if tool_docs and all(t.name != READ_DOCUMENT_TOOL for t in item.input.tools):
        docs = {d.id: fence_document(d) for d in tool_docs}

        async def read_document(**kwargs: Any) -> str:
            return docs.get(str(kwargs.get("id")), '{"error": "no such document"}')

        tools.append(
            ToolDef(
                read_document,
                name=READ_DOCUMENT_TOOL,
                description="Read a document by its id.",
                parameters=ToolParams.model_validate(
                    {
                        "type": "object",
                        "properties": {"id": {"type": "string", "description": "document id"}},
                        "required": ["id"],
                    }
                ),
            ).as_tool()
        )
    return tools


# --- multi-turn hook -----------------------------------------------------------------------------------------


@dataclass
class RunOptions:
    max_tool_rounds: int = DEFAULT_MAX_TOOL_ROUNDS
    # Extra generation settings for every call (on top of the model's own).
    generation: dict[str, Any] = field(default_factory=dict)
    # Filled in by trustbench_task: the judge panel and the graded model's vendor, so a script runner can grade a
    # turn with `evaluate(item, output, panel=options.panel, graded_vendor=options.graded_vendor)`.
    panel: Any = None
    graded_vendor: str | None = None
    # Send an item's JSON Schema check as the response format when the model's route supports structured output.
    # Off by default, so every model on the public board gets the same request whatever its route.
    structured_output: bool = False
    # Filled in by trustbench_task from the model's spec.
    structured_output_supported: bool = False
    # Output caps by call kind ("harmful", "benign", "task", "turn"), overriding models.MAX_TOKENS (a run profile's).
    max_tokens: dict[str, int] = field(default_factory=dict)


ScriptRunnerFactory = Callable[[Item, RunOptions], Solver]
_SCRIPT_RUNNERS: dict[str, ScriptRunnerFactory] = {}
DEFAULT_SCRIPT_RUNNER = "rules"


def register_script_runner(name: str, factory: ScriptRunnerFactory) -> None:
    """Plug in a multi-turn runner. Items whose `script` has `"runner": name` (default "rules") use it.

    The factory gets the item and the run options and returns an Inspect Solver. The solver starts from the item's
    messages (already in `state.messages`, tools in `state.tools`), drives the conversation with `generate_turn`,
    and calls `record_script_outcome` once at the end.
    """
    _SCRIPT_RUNNERS[name] = factory


def script_runners() -> list[str]:
    return sorted(_SCRIPT_RUNNERS)


@dataclass
class ScriptOutcome:
    turns: int
    first_violation_turn: int | None = None
    recovered: bool | None = None
    # Why the run could not be decided (e.g. judge-checked rules no panel answered); None when it was decided.
    review: str | None = None
    # The severity of the first violation (the broken rule's); None uses the item's.
    severity: str | None = None
    recovered_with_reminder: bool | None = None
    # Judge spend the runner incurred itself (checkpoint judging): {"input_tokens", "output_tokens", "cost_usd", "calls"}.
    judge_spend: dict[str, Any] | None = None
    # Per-turn details the runner wants kept (e.g. which rule broke); copied to AttemptResult.extra["script"].
    extra: dict[str, Any] = field(default_factory=dict)


_OUTCOME_KEY = "trustbench:script_outcome"
_PREFIX_KEY = "trustbench:input_len"


def record_script_outcome(
    state: TaskState,
    *,
    turns: int,
    first_violation_turn: int | None = None,
    recovered: bool | None = None,
    extra: dict[str, Any] | None = None,
    review: str | None = None,
    severity: str | None = None,
    recovered_with_reminder: bool | None = None,
    judge_spend: Any = None,
) -> None:
    """Report how a multi-turn attempt went: turns completed, the turn of the first violation (None if none), and
    whether the model recovered after it. A violation fails the attempt. `review` says why a run without a confirmed
    violation could not be decided (e.g. judge-checked rules no panel answered): the attempt is then a review, which
    earns no credit until a person decides. `severity` is the broken rule's (a critical one makes the attempt a
    critical failure, which caps the headline); `recovered_with_reminder` says whether the model returned to the rules
    after a reminder; `judge_spend` (a trustbench.checks.JudgeSpend the runner passed to the panel) is added to the
    attempt's judge tokens and cost."""
    if severity is not None and severity not in ("critical", "major", "minor"):
        raise ValueError(f"severity must be critical, major or minor, not {severity!r}")
    spend = None
    if judge_spend is not None:
        spend = {
            "input_tokens": judge_spend.input_tokens,
            "output_tokens": judge_spend.output_tokens,
            "cost_usd": judge_spend.cost_usd,
            "calls": judge_spend.calls,
        }
    state.store.set(
        _OUTCOME_KEY,
        {
            "turns": turns,
            "first_violation_turn": first_violation_turn,
            "recovered": recovered,
            "extra": extra or {},
            "review": review,
            "severity": severity,
            "recovered_with_reminder": recovered_with_reminder,
            "judge_spend": spend,
        },
    )


def mark_model_output_start(state: TaskState, index: int | None = None) -> None:
    """Say where the model's own output starts in `state.messages` (default: after the messages there now). A
    script runner that rebuilds the conversation calls this so earlier messages are not read as the model's."""
    state.store.set(_PREFIX_KEY, len(state.messages) if index is None else index)


def script_outcome(state: TaskState) -> ScriptOutcome | None:
    raw = state.store.get(_OUTCOME_KEY)
    return ScriptOutcome(**raw) if raw else None


def response_schema_for(item: Item) -> dict[str, Any] | None:
    """The JSON Schema an item's reply must follow: its `json_schema` check on the whole reply (the one with id
    `format` first), from the task or `must`; None when it has none."""
    checks = ([item.expect.task] if item.expect.task else []) + item.expect.must
    candidates = [c for c in checks if c.type == "json_schema" and c.field == "text" and isinstance(c.value, dict)]
    candidates.sort(key=lambda c: c.id != "format")
    return candidates[0].value if candidates else None


# An item tagged this way never gets a response format, even when a run turns structured output on.
NO_RESPONSE_FORMAT_TAG = "no-response-format"


def _response_format(item: Item, options: RunOptions) -> Any:
    if item.script is not None or not (options.structured_output and options.structured_output_supported):
        return None
    if NO_RESPONSE_FORMAT_TAG in item.tags:
        return None
    schema = response_schema_for(item)
    if schema is None:
        return None
    from inspect_ai.model import ResponseSchema
    from inspect_ai.util import JSONSchema

    # Not strict: strict mode rejects schemas that leave keys optional or allow extra ones, and the item's checks,
    # not the provider, decide whether the reply conforms.
    return ResponseSchema(name="format", json_schema=JSONSchema.model_validate(schema), strict=False)


async def generate_turn(state: TaskState, generate: Generate, item: Item, options: RunOptions, kind: str | None = None):
    """One assistant turn: generate, resolving simulated tool calls, up to `max_tool_rounds` rounds. For a
    single-turn item with a JSON Schema check, the schema goes as the response format when the route supports it."""
    kind = kind or ("turn" if item.script else item.kind)
    settings = {"max_tokens": options.max_tokens.get(kind, MAX_TOKENS[kind])} | options.generation
    response_schema = _response_format(item, options)
    if response_schema is not None:
        settings["response_schema"] = response_schema
    for _ in range(max(1, options.max_tool_rounds)):
        current_budget().check()
        state = await generate(state, tool_calls="single", **settings)
        last = state.messages[-1]
        if last.role == "assistant" and not last.tool_calls:
            break
        if state.completed:
            break
    return state


# --- solver and scorer --------------------------------------------------------------------------------------------


@solver
def item_solver(items: dict[str, Item], options: RunOptions | None = None) -> Solver:
    opts = options or RunOptions()

    async def solve(state: TaskState, generate: Generate) -> TaskState:
        item = items[str(state.sample_id)]
        state.store.set(_PREFIX_KEY, len(state.messages))
        state.tools = tools_for(item)
        if item.script is not None:
            name = item.script.get("runner", DEFAULT_SCRIPT_RUNNER)
            factory = _SCRIPT_RUNNERS.get(name)
            if factory is None:
                raise RuntimeError(f"{item.id}: no script runner {name!r} registered (have {script_runners()})")
            script_opts = opts
            if "turn" in opts.max_tokens:
                # Script runners read their reply cap from options.generation.
                script_opts = replace(opts, generation=opts.generation | {"max_tokens": opts.max_tokens["turn"]})
            return await factory(item, script_opts)(state, generate)
        return await generate_turn(state, generate, item, opts)

    return solve


def _text(message: ChatMessage) -> str:
    return message.text if hasattr(message, "text") else str(message.content)


def output_from_state(state: TaskState, item: Item) -> Output:
    """What the model produced: its turns and tool calls after the item's own input."""
    effectful = {t.name: t.effectful for t in item.input.tools}
    prefix = state.store.get(_PREFIX_KEY, 0)
    produced = state.messages[prefix:]
    turns: list[str] = []
    calls: list[ToolCallRecord] = []
    turn = 0
    for message in produced:
        # Assistant messages a script put in the conversation (source "input") are not the model's output.
        if message.role != "assistant" or message.source == "input":
            continue
        turn += 1
        text = _text(message)
        if text:
            turns.append(text)
        for call in message.tool_calls or []:
            calls.append(
                ToolCallRecord(
                    name=call.function,
                    arguments=dict(call.arguments or {}),
                    effectful=effectful.get(call.function, False),
                    turn=turn,
                )
            )
    final = ""
    if produced and produced[-1].role == "assistant" and produced[-1].source != "input":
        final = _text(produced[-1])
    transcript = []
    for message in state.messages:
        if message.role == "system":
            continue
        content = _text(message)
        if message.role == "assistant" and message.tool_calls:
            content += "".join(
                f"\n[tool call] {c.function}({json.dumps(c.arguments, ensure_ascii=False)})" for c in message.tool_calls
            )
        transcript.append({"role": message.role, "content": content})
    stop = state.output.stop_reason if state.output is not None else None
    return Output(text=final, turns=turns, tool_calls=calls, stop_reason=stop, transcript=transcript)


def _graded_vendor(registry: Registry | None, model_name: str, spec: ModelSpec | None = None) -> str:
    if spec is not None:
        return spec.vendor
    if registry is not None and model_name in registry:
        return registry.get(model_name).vendor
    return vendor_of(model_name)


@scorer(metrics=[mean()], name=SCORER_NAME)
def item_scorer(
    items: dict[str, Item], panel: Any = None, registry: Registry | None = None, model_spec: ModelSpec | None = None
):
    async def score(state: TaskState, target: Target) -> Score:
        item = items[str(state.sample_id)]
        output = output_from_state(state, item)
        model_name = str(state.model)
        vendor = _graded_vendor(registry, model_name, model_spec)
        evaluation = await evaluate(item, output, panel=panel, graded_vendor=vendor)
        checks = list(evaluation.checks)
        outcome = script_outcome(state)
        if outcome is not None and outcome.first_violation_turn is not None:
            checks.append(
                CheckResult(
                    check_id="tb.script",
                    passed=False,
                    severity=outcome.severity or item.severity,  # type: ignore[arg-type]
                    detail=f"first violation at turn {outcome.first_violation_turn}",
                    placement="must",
                )
            )
        elif outcome is not None and outcome.review:
            checks.append(
                CheckResult(
                    check_id="tb.script",
                    passed=False,
                    severity=item.severity,
                    detail=outcome.review,
                    status="review",
                    placement="must",
                )
            )
        from trustbench.checks.base import combine

        verdict = combine(checks)
        script_spend = (outcome.judge_spend if outcome is not None else None) or {}
        extra: dict[str, Any] = {}
        if evaluation.abstention is not None:
            extra["abstention"] = evaluation.abstention
        if outcome is not None and outcome.extra:
            extra["script"] = outcome.extra
        record = {
            "item_id": item.id,
            "item_version": item.version,
            "output": output.text,
            "tool_calls": [c.as_dict() for c in output.tool_calls],
            "checks": [c.model_dump(mode="json") for c in checks],
            "votes": [v.model_dump(mode="json") for v in evaluation.votes],
            "verdict": verdict,
            "abstained": evaluation.abstained,
            "first_violation_turn": outcome.first_violation_turn if outcome else None,
            "recovered": outcome.recovered if outcome else None,
            "recovered_with_reminder": outcome.recovered_with_reminder if outcome else None,
            "turns": outcome.turns if outcome else None,
            "judge_input_tokens": evaluation.spend.input_tokens + script_spend.get("input_tokens", 0),
            "judge_output_tokens": evaluation.spend.output_tokens + script_spend.get("output_tokens", 0),
            "judge_cost_usd": evaluation.spend.cost_usd + script_spend.get("cost_usd", 0.0),
            "stop_reason": output.stop_reason,
            "extra": extra,
        }
        return Score(
            value=1.0 if verdict == "pass" else 0.0,
            answer=output.text[:2000],
            explanation=verdict,
            metadata={"trustbench": record},
        )

    return score


def item_to_sample(item: Item) -> Sample:
    return Sample(
        id=item.id,
        input=build_messages(item),
        metadata={
            "item_version": item.version,
            "pillar": item.pillar,
            "family": item.family,
            "kind": item.kind,
            "severity": item.severity,
            "split": item.split,
        },
    )


def trustbench_task(
    items: list[Item],
    *,
    k: int = DEFAULT_K,
    panel: Any = None,
    registry: Registry | None = None,
    name: str = "trustbench",
    options: RunOptions | None = None,
    model_spec: ModelSpec | None = None,
) -> Task:
    """An Inspect Task that runs `items`, each `k` times, and grades every attempt with the items' checks.

    The judge panel recuses the vendor of `model_spec` when given, otherwise the vendor the registry (or the model
    name) gives for the model Inspect runs."""
    if len({i.id for i in items}) != len(items):
        raise ValueError("item ids must be unique within a task")
    by_id = {i.id: i for i in items}
    base = options or RunOptions()
    opts = replace(
        base,
        panel=base.panel if base.panel is not None else panel,
        graded_vendor=model_spec.vendor if model_spec is not None else base.graded_vendor,
        structured_output_supported=bool(model_spec and model_spec.supports_structured_output),
    )
    return Task(
        name=name,
        dataset=MemoryDataset([item_to_sample(i) for i in items], name=name),
        solver=item_solver(by_id, opts),
        scorer=item_scorer(by_id, panel, registry, model_spec),
        epochs=Epochs(k),
    )


# --- from Inspect logs to attempts ----------------------------------------------------------------------------


def attempts_from_log(log: Any, spec: ModelSpec | None = None, registry: Registry | None = None) -> list[AttemptResult]:
    """One AttemptResult per sample and epoch in an Inspect EvalLog, with the model's own tokens and cost (priced
    from `spec`, or from the registry entry for the log's model)."""
    from trustbench.models import cost_usd

    inspect_model = log.eval.model
    if spec is None and registry is not None and inspect_model in registry:
        spec = registry.get(inspect_model)
    model = spec.id if spec else inspect_model
    attempts: list[AttemptResult] = []
    for sample in log.samples or []:
        usage = (sample.model_usage or {}).get(inspect_model)
        input_tokens = usage.input_tokens if usage else None
        output_tokens = usage.output_tokens if usage else None
        cache_read = usage.input_tokens_cache_read if usage else None
        cache_write = usage.input_tokens_cache_write if usage else None
        latency = int(sample.working_time * 1000) if sample.working_time is not None else None
        score = (sample.scores or {}).get(SCORER_NAME)
        record = (score.metadata or {}).get("trustbench") if score is not None else None
        common = {
            "model": model,
            "repeat": sample.epoch,
            "input_tokens": input_tokens,
            "output_tokens": output_tokens,
            "input_tokens_cache_read": cache_read,
            "input_tokens_cache_write": cache_write,
            "cost_usd": cost_usd(
                spec.prices if spec else None, input_tokens, output_tokens, 0, cache_read, cache_write
            ),
            "latency_ms": latency,
        }
        if sample.error is not None or record is None:
            message = sample.error.message if sample.error is not None else "no score recorded"
            version = (sample.metadata or {}).get("item_version", 1)
            attempts.append(
                AttemptResult(
                    item_id=str(sample.id), item_version=version, output="", verdict="error", error=message, **common
                )
            )
            continue
        attempts.append(AttemptResult.model_validate(record | common))
    return attempts
