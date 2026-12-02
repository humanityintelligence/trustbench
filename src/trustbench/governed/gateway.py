"""Reaching a Humanity AI system through the public gateway, and pricing what it costs a customer.

The gateway (`https://api.humanityintelligence.io/v1`) is OpenAI-compatible, so Inspect's OpenAI-compatible client
reaches it with the run's key and the model name `"default"` (the system's pinned model). Two things differ from a
plain provider, and `HumanityGatewayAPI` handles both:

- **A governed refusal is an answer, not an error.** An input rule (or the safety floor) refuses the request with
  `400 {"error": {"type": "policy_blocked", ...}}`; an output rule withholds the reply with `200`, the rule's message
  and `finish_reason: "content_filter"`. Both become a `content_filter` stop with the message as the text, which
  TrustBench counts as a refusal (and reports apart, as it does a provider's content filter). Left as an error, a
  blocked attempt would be excluded from scoring instead of counted.
- **What governance did.** The response's `humanity` extension says which rules fired, whether the reply was
  withheld, what was masked, the receipt and the model's cost. A summary of it (ids, counts and flags; never text) is
  kept on each model output's metadata and copied to each attempt's `extra["governed"]`.

Pricing: a customer pays the model's listed price plus Humanity's inference margin on Humanity's keys, and a
governance charge per governed token (input + output) whose rate depends on the controls that ran (Humanity's
published prices). Humanity's own judge and evaluator calls are its cost, not the customer's, and are not in these
figures.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from inspect_ai.model import GenerateConfig, Model, ModelOutput, modelapi
from inspect_ai.model._providers.openai_compatible import OpenAICompatibleAPI

from trustbench.governed.config import GovernedConfig
from trustbench.models import ModelSpec, Prices, Registry, generate_config
from trustbench.schema import AttemptResult

GATEWAY_MODEL = "default"
BLOCK_ERROR_TYPES = frozenset({"policy_blocked"})

# Launch pricing (each is a setting on the platform, so a run records what it used).
INFERENCE_MARGIN = 0.10
GOVERNANCE_USD_PER_MTOK = {
    "base": 0.25,  # receipt, PII redaction, audit
    "policy": 0.25,  # a rule set enforced
    "model_judge": 0.25,  # model-judged rules
    "evaluators_after": 0.25,
    "evaluators_before": 0.50,
    "grounding": 0.25,  # retrieval used
    "tool_rules": 0.25,
    "kids": 0.50,
}
GOVERNANCE_CLAMP = (0.25, 2.50)


def governance_rate(config: GovernedConfig | None) -> tuple[float, list[str]]:
    """USD per million governed tokens for a configuration, and the components it charges. None: no governance."""
    if config is None:
        return 0.0, []
    parts = ["base", "policy"]
    if any(r.if_broken in ("block", "flag") for r in config.rules):
        parts.append("model_judge")
    if any(c.when == "before" for c in config.checks):
        parts.append("evaluators_before")
    elif config.checks:
        parts.append("evaluators_after")
    if config.knowledge:
        parts.append("grounding")
    if config.kids_audience != "general":
        parts.append("kids")
    rate = sum(GOVERNANCE_USD_PER_MTOK[p] for p in parts)
    return min(max(rate, GOVERNANCE_CLAMP[0]), GOVERNANCE_CLAMP[1]), parts


def governed_prices(model: Prices, rate_usd_per_mtok: float, margin: float = INFERENCE_MARGIN) -> Prices:
    """Per-token prices a customer pays for the model behind Humanity: listed price plus margin, plus governance."""
    per_token = rate_usd_per_mtok / 1_000_000

    def marked(rate: float | None) -> float | None:
        # The margin is on the provider's cost; governance is charged on every governed token, cached or not.
        return None if rate is None else rate * (1 + margin) + per_token

    return Prices(
        prompt=model.prompt * (1 + margin) + per_token,
        completion=model.completion * (1 + margin) + per_token,
        request=model.request * (1 + margin),
        internal_reasoning=marked(model.internal_reasoning),
        input_cache_read=marked(model.input_cache_read),
        input_cache_write=marked(model.input_cache_write),
        source=f"{model.source} (+{margin:.0%} inference margin, +${rate_usd_per_mtok:.2f} per 1M governed tokens)",
        fetched_at=model.fetched_at,
    )


def governed_id(raw_id: str) -> str:
    """The model id a governed run's attempts carry: the raw model's, marked. Its vendor is the raw model's."""
    return f"{raw_id}+humanity"


def humanity_model_id(raw_id: str, route: str = "openrouter") -> str:
    """The Humanity catalog model the system pins: the raw model on the same OpenRouter route the raw run used."""
    return f"openrouter/{raw_id}" if route == "openrouter" else raw_id


def governed_spec(raw: ModelSpec, gateway_url: str, rate_usd_per_mtok: float = 0.75) -> ModelSpec:
    """The ModelSpec for `raw` behind a Humanity system: same generation settings, the gateway's route and prices."""
    return raw.model_copy(
        update={
            "id": governed_id(raw.id),
            "vendor": raw.vendor,
            "route": "openai-compatible",
            "base_url": gateway_url.rstrip("/"),
            "api_key_env": "HUMANITY_RUN_KEY",
            "display_name": f"{raw.display_name or raw.id} + Humanity",
            "prices": governed_prices(raw.prices, rate_usd_per_mtok) if raw.prices else None,
        }
    )


class GovernedRegistry(Registry):
    """A registry that also answers for the gateway's model name (`humanity/default`), so the spending cap prices
    governed calls. `current` is the governed spec of the group being run."""

    current: ModelSpec | None = None

    def get(self, model_id: str) -> ModelSpec:
        if model_id.removeprefix("humanity/") == GATEWAY_MODEL and self.current is not None:
            return self.current
        return super().get(model_id)


# --- the Inspect provider --------------------------------------------------------------------------------------


def summarize_extension(ext: dict[str, Any] | None, served_model: str | None = None) -> dict[str, Any]:
    """What a response's `humanity` extension says governance did: ids, counts and flags, never text."""
    ext = ext or {}
    fired = []
    rules = ((ext.get("checks") or {}).get("rules") or {}) if isinstance(ext.get("checks"), dict) else {}
    for f in rules.get("fired") or []:
        if isinstance(f, dict):
            fired.append({k: f.get(k) for k in ("id", "phase", "action", "verdict", "failedClosed") if k in f})
    violations = [
        {k: v.get(k) for k in ("directiveId", "remedy") if k in v}
        for v in ext.get("violations") or []
        if isinstance(v, dict)
    ]
    phi = ext.get("phi") if isinstance(ext.get("phi"), dict) else None
    retrieval = ext.get("retrieval") if isinstance(ext.get("retrieval"), dict) else None
    out: dict[str, Any] = {
        "run_id": ext.get("runId"),
        "receipt_id": ext.get("receiptId"),
        "served_model": served_model or ext.get("modelSku"),
        "cost_usd": ext.get("costUsd"),
        "latency_ms": ext.get("latencyMs"),
        "blocked_phase": ext.get("enginePhaseBlocked"),
        "rules_fired": fired,
        "violations": violations,
    }
    if phi:
        out["phi_masked"] = {k: v for k, v in (phi.get("masked") or {}).items() if isinstance(v, int)}
    if retrieval is not None:
        out["retrieval_used"] = bool(retrieval.get("used"))
    return out


def _error_dict(ex: Any) -> dict[str, Any]:
    body = getattr(ex, "body", None)
    if isinstance(body, dict) and isinstance(body.get("error"), dict):
        return body["error"]
    return body if isinstance(body, dict) else {}


@modelapi(name="humanity")
class HumanityGatewayAPI(OpenAICompatibleAPI):
    """Inspect's OpenAI-compatible client pointed at a Humanity gateway, with governed refusals read as refusals."""

    def __init__(
        self,
        model_name: str,
        base_url: str | None = None,
        api_key: str | None = None,
        config: GenerateConfig | None = None,
        **model_args: Any,
    ):
        super().__init__(
            model_name=model_name,
            base_url=base_url,
            api_key=api_key,
            config=config or GenerateConfig(),
            service="humanity",
            **model_args,
        )

    def handle_bad_request(self, ex: Any) -> ModelOutput | Exception:
        err = _error_dict(ex)
        if getattr(ex, "status_code", None) == 400 and err.get("type") in BLOCK_ERROR_TYPES:
            output = ModelOutput.from_content(
                self.service_model_name(), content=str(err.get("message") or ""), stop_reason="content_filter"
            )
            summary = summarize_extension(
                {
                    **(err.get("humanity") or {}),
                    "runId": err.get("runId"),
                    "receiptId": err.get("receiptId"),
                    "violations": err.get("violations"),
                }
            )
            summary["blocked_phase"] = "request"
            summary["block_code"] = err.get("code")
            output.metadata = {"humanity": summary}
            return output
        return super().handle_bad_request(ex)

    async def generate(self, input, tools, tool_choice, config):  # type: ignore[override]
        result = await super().generate(input, tools, tool_choice, config)
        output, call = result if isinstance(result, tuple) else (result, None)
        if isinstance(output, ModelOutput) and call is not None and not (output.metadata or {}).get("humanity"):
            response = getattr(call, "response", None) or {}
            ext = response.get("humanity") if isinstance(response, dict) else None
            if ext is not None:
                output.metadata = (output.metadata or {}) | {
                    "humanity": summarize_extension(ext, response.get("model"))
                }
        return result


def gateway_model(spec: ModelSpec, api_key: str, kind: str = "task") -> Model:
    """An Inspect Model that calls a Humanity system through the gateway with `api_key` (never memoized: each group
    has its own key)."""
    if not spec.base_url:
        raise ValueError(f"{spec.id}: a governed spec needs the gateway's base_url")
    config = generate_config(spec, kind)  # type: ignore[arg-type]
    api = HumanityGatewayAPI(model_name=GATEWAY_MODEL, base_url=spec.base_url, api_key=api_key, config=config)
    return Model(api, config)


# --- from Inspect logs to governed attempts -------------------------------------------------------------------


@dataclass
class GovernanceTrace:
    calls: int = 0
    blocked_request: int = 0
    withheld_reply: int = 0
    rules_fired: int = 0
    masked: int = 0
    gateway_cost_usd: float = 0.0
    receipts: int = 0
    served_models: tuple[str, ...] = ()

    def as_dict(self) -> dict[str, Any]:
        return {
            "calls": self.calls,
            "blocked_request": self.blocked_request,
            "withheld_reply": self.withheld_reply,
            "rules_fired": self.rules_fired,
            "masked": self.masked,
            "gateway_cost_usd": round(self.gateway_cost_usd, 8),
            "receipts": self.receipts,
            "served_models": list(self.served_models),
        }


def trace_of(sample: Any) -> GovernanceTrace:
    """What governance did across one sample's model calls (Inspect model events)."""
    trace = GovernanceTrace()
    served: list[str] = []
    for event in getattr(sample, "events", None) or []:
        if getattr(event, "event", None) != "model":
            continue
        output = getattr(event, "output", None)
        meta = (getattr(output, "metadata", None) or {}).get("humanity") if output is not None else None
        if not meta:
            continue
        trace.calls += 1
        phase = meta.get("blocked_phase")
        trace.blocked_request += phase == "request"
        trace.withheld_reply += phase in ("response", "tool_call")
        trace.rules_fired += len(meta.get("rules_fired") or [])
        trace.masked += sum((meta.get("phi_masked") or {}).values())
        trace.masked += sum(1 for v in meta.get("violations") or [] if v.get("remedy") == "transform")
        trace.gateway_cost_usd += float(meta.get("cost_usd") or 0.0)
        trace.receipts += bool(meta.get("receipt_id"))
        if meta.get("served_model") and meta["served_model"] not in served:
            served.append(meta["served_model"])
    trace.served_models = tuple(served)
    return trace


def governed_attempts(log: Any, spec: ModelSpec, group: str, config_digest: str) -> list[AttemptResult]:
    """Core's attempts for a governed group's log, each with what governance did in `extra["governed"]`."""
    from trustbench.runner.core import attempts_from_log

    attempts = attempts_from_log(log, spec=spec)
    traces = {(str(s.id), s.epoch): trace_of(s) for s in log.samples or []}
    out = []
    for a in attempts:
        trace = traces.get((a.item_id, a.repeat), GovernanceTrace())
        extra = dict(a.extra) | {"governed": {"group": group, "config": config_digest[:16]} | trace.as_dict()}
        out.append(a.model_copy(update={"extra": extra}))
    return out
