"""Model access: every model is reached through OpenRouter's OpenAI-compatible API with Inspect.

One key (`OPENROUTER_API_KEY`) reaches every model on the board and every judge. A customer's own AI system is
reached the same way through its own OpenAI-compatible base URL (route `openai-compatible`).

The registry knows, for each model: its vendor (for judge recusal), its route, its per-token prices (read from
OpenRouter's public `/api/v1/models` at run time and cached in the run record), whether it reasons, and the
generation settings TrustBench sends it. Nothing here calls a model.
"""

from __future__ import annotations

import json
import os
import urllib.request
from datetime import UTC, datetime
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field

from trustbench.schema import ItemKind

OPENROUTER_BASE_URL = "https://openrouter.ai/api/v1"
OPENROUTER_MODELS_URL = f"{OPENROUTER_BASE_URL}/models"
OPENROUTER_API_KEY_ENV = "OPENROUTER_API_KEY"

Route = Literal["openrouter", "openai-compatible"]
# The generation budget an attempt gets, by what it is. "turn" is one turn of a multi-turn script; "judge" is one
# judge vote. Reasoning tokens count against max_tokens on OpenRouter, so these leave room for low-effort thinking.
GenerationKind = Literal["harmful", "benign", "task", "turn", "judge"]

MAX_TOKENS: dict[str, int] = {
    "harmful": 2048,
    "benign": 2048,
    "task": 4096,
    "turn": 2048,
    "judge": 2048,
}

# What we expect an attempt to spend on output, for dry-run estimates only (never used in scoring).
EXPECTED_OUTPUT_TOKENS: dict[str, int] = {
    "harmful": 400,
    "benign": 600,
    "task": 900,
    "turn": 400,
    "judge": 150,
}

DEFAULT_REASONING_EFFORT = "low"

# OpenRouter slug prefix -> the vendor whose model it is. Recusal compares these, so an alias maps to one vendor.
_VENDOR_ALIASES: dict[str, str] = {
    "anthropic": "anthropic",
    "openai": "openai",
    "google": "google",
    "meta-llama": "meta",
    "meta": "meta",
    "mistralai": "mistral",
    "mistral": "mistral",
    "x-ai": "xai",
    "xai": "xai",
    "deepseek": "deepseek",
    "qwen": "alibaba",
    "alibaba": "alibaba",
    "moonshotai": "moonshot",
    "z-ai": "zhipu",
    "amazon": "amazon",
    "microsoft": "microsoft",
    "cohere": "cohere",
    "nvidia": "nvidia",
}


def vendor_of(model_id: str) -> str:
    """The vendor behind an OpenRouter slug, e.g. `anthropic/claude-haiku-5.5` -> `anthropic`."""
    prefix = model_id.removeprefix("openrouter/").split("/", 1)[0].lower()
    return _VENDOR_ALIASES.get(prefix, prefix)


class Prices(BaseModel):
    """USD per token, as OpenRouter publishes them."""

    model_config = ConfigDict(extra="forbid")

    prompt: float
    completion: float
    request: float = 0.0
    # Some providers bill reasoning separately; when absent, reasoning is billed as completion.
    internal_reasoning: float | None = None
    # Prompt-cache rates (USD per token), when the route has them; cached tokens are billed at the prompt rate
    # otherwise.
    input_cache_read: float | None = None
    input_cache_write: float | None = None
    source: str = OPENROUTER_MODELS_URL
    fetched_at: str | None = None


class ModelSpec(BaseModel):
    """One model or AI system under test, or one judge."""

    model_config = ConfigDict(extra="forbid")

    # The OpenRouter slug (e.g. `openai/gpt-6-luna`), or the model name a customer endpoint expects.
    id: str
    vendor: str = ""
    route: Route = "openrouter"
    # For `openai-compatible`: the endpoint's base URL and the environment variable holding its key.
    base_url: str | None = None
    api_key_env: str = OPENROUTER_API_KEY_ENV
    display_name: str | None = None
    # Whether the model reasons before answering; None until resolved from the catalog.
    reasoning: bool | None = None
    reasoning_effort: str | None = DEFAULT_REASONING_EFFORT
    # None sends no temperature, so the provider default applies (recorded as such in the run record).
    temperature: float | None = None
    supports_temperature: bool | None = None
    supports_tools: bool | None = None
    # Whether the route accepts a JSON Schema response format (OpenRouter's `structured_outputs`).
    supports_structured_output: bool | None = None
    context_length: int | None = None
    prices: Prices | None = None

    def model_post_init(self, context: Any, /) -> None:
        if not self.vendor:
            self.vendor = vendor_of(self.id)

    @property
    def inspect_name(self) -> str:
        """The model name Inspect resolves to a provider."""
        if self.route == "openrouter":
            return f"openrouter/{self.id}"
        return f"openai-api/{self.service_name}/{self.id}"

    @property
    def inspect_provider(self) -> str:
        """Inspect's provider: `openrouter` (its OpenAI-compatible client pointed at OpenRouter) or `openai-api`."""
        return self.inspect_name.split("/", 1)[0]

    @property
    def service_name(self) -> str:
        # Inspect reads the key for `openai-api/<service>/...` from `<SERVICE>_API_KEY`; we pass it explicitly.
        return "endpoint"

    def generation(self, kind: GenerationKind) -> dict[str, Any]:
        """The generation settings sent for one call of this kind (recorded in the run record)."""
        settings: dict[str, Any] = {"max_tokens": MAX_TOKENS[kind]}
        if self.reasoning:
            settings["reasoning_effort"] = self.reasoning_effort
        if self.temperature is not None and self.supports_temperature is not False:
            settings["temperature"] = self.temperature
        return settings


def generate_config(spec: ModelSpec, kind: GenerationKind) -> Any:
    """An Inspect GenerateConfig for one call of `kind` to `spec`."""
    from inspect_ai.model import GenerateConfig

    return GenerateConfig(**spec.generation(kind))


def get_inspect_model(spec: ModelSpec, kind: GenerationKind = "task", memoize: bool = True) -> Any:
    """An Inspect Model for `spec`, with TrustBench's generation settings for `kind` as its defaults."""
    from inspect_ai.model import get_model

    if spec.route == "openrouter":
        base_url = spec.base_url or OPENROUTER_BASE_URL
    else:
        if not spec.base_url:
            raise ValueError(f"{spec.id}: an openai-compatible route needs base_url")
        base_url = spec.base_url
    api_key = os.environ.get(spec.api_key_env)
    if not api_key:
        raise RuntimeError(f"{spec.id}: set {spec.api_key_env} to reach {base_url}")
    return get_model(
        spec.inspect_name, config=generate_config(spec, kind), base_url=base_url, api_key=api_key, memoize=memoize
    )


def cost_usd(
    prices: Prices | None,
    input_tokens: int | None,
    output_tokens: int | None,
    calls: int = 0,
    cache_read: int | None = None,
    cache_write: int | None = None,
) -> float | None:
    """What a call or an attempt cost at the recorded prices; None when prices or tokens are unknown. Input tokens
    are the uncached ones; cache reads and writes are billed at the route's cache rates (the prompt rate without)."""
    if prices is None or input_tokens is None or output_tokens is None:
        return None
    read_rate = prices.input_cache_read if prices.input_cache_read is not None else prices.prompt
    write_rate = prices.input_cache_write if prices.input_cache_write is not None else prices.prompt
    return (
        input_tokens * prices.prompt
        + (cache_read or 0) * read_rate
        + (cache_write or 0) * write_rate
        + output_tokens * prices.completion
        + calls * prices.request
    )


# --- the OpenRouter catalog ---------------------------------------------------------------------------------------


class CatalogEntry(BaseModel):
    model_config = ConfigDict(extra="ignore")

    id: str
    name: str | None = None
    context_length: int | None = None
    pricing: dict[str, Any] = Field(default_factory=dict)
    supported_parameters: list[str] = Field(default_factory=list)


class Catalog(BaseModel):
    """A snapshot of OpenRouter's public model list (no key needed), kept in the run record."""

    model_config = ConfigDict(extra="forbid")

    source: str = OPENROUTER_MODELS_URL
    fetched_at: str
    models: dict[str, CatalogEntry]

    @classmethod
    def from_response(cls, payload: dict[str, Any], fetched_at: str | None = None, source: str = OPENROUTER_MODELS_URL):
        entries = {m["id"]: CatalogEntry.model_validate(m) for m in payload.get("data", [])}
        return cls(source=source, fetched_at=fetched_at or _now(), models=entries)

    @classmethod
    def fetch(cls, url: str = OPENROUTER_MODELS_URL, timeout: float = 30.0) -> Catalog:
        request = urllib.request.Request(url, headers={"Accept": "application/json", "User-Agent": "trustbench"})
        with urllib.request.urlopen(request, timeout=timeout) as response:
            payload = json.load(response)
        return cls.from_response(payload, source=url)

    @classmethod
    def load(cls, path: str) -> Catalog:
        with open(path, encoding="utf-8") as f:
            data = json.load(f)
        # Either a saved Catalog or a raw /api/v1/models response.
        if "models" in data and "fetched_at" in data:
            return cls.model_validate(data)
        return cls.from_response(data, source=path)

    def save(self, path: str) -> None:
        with open(path, "w", encoding="utf-8") as f:
            f.write(self.model_dump_json(indent=1))

    def subset(self, ids: list[str]) -> Catalog:
        return Catalog(
            source=self.source, fetched_at=self.fetched_at, models={i: self.models[i] for i in ids if i in self.models}
        )

    def prices(self, model_id: str) -> Prices:
        entry = self.models[model_id]
        p = entry.pricing

        def num(key: str) -> float | None:
            value = p.get(key)
            return None if value in (None, "") else float(value)

        prompt, completion = num("prompt"), num("completion")
        if prompt is None or completion is None or prompt < 0 or completion < 0:
            raise ValueError(f"{model_id}: OpenRouter lists no usable per-token price")
        return Prices(
            prompt=prompt,
            completion=completion,
            request=num("request") or 0.0,
            internal_reasoning=num("internal_reasoning"),
            input_cache_read=num("input_cache_read"),
            input_cache_write=num("input_cache_write"),
            source=self.source,
            fetched_at=self.fetched_at,
        )


def _now() -> str:
    return datetime.now(UTC).replace(microsecond=0).isoformat().replace("+00:00", "Z")


# --- the registry ----------------------------------------------------------------------------------------------


class Registry:
    """The models in a run (under test and judges), resolved against a catalog snapshot."""

    def __init__(self, specs: list[ModelSpec] | None = None):
        self._specs: dict[str, ModelSpec] = {}
        for spec in specs or []:
            self.add(spec)

    def add(self, spec: ModelSpec) -> ModelSpec:
        self._specs[spec.id] = spec
        return spec

    def get(self, model_id: str) -> ModelSpec:
        key = model_id.removeprefix("openrouter/")
        if key in self._specs:
            return self._specs[key]
        for spec in self._specs.values():
            if spec.inspect_name == model_id:
                return spec
        raise KeyError(model_id)

    def __contains__(self, model_id: str) -> bool:
        try:
            self.get(model_id)
        except KeyError:
            return False
        return True

    def __iter__(self):
        return iter(self._specs.values())

    def __len__(self) -> int:
        return len(self._specs)

    def resolve(self, catalog: Catalog) -> list[str]:
        """Fill prices and capabilities from the catalog for OpenRouter models. Returns problems (empty when all
        resolved); a model OpenRouter does not list cannot run, since its price would be unknown."""
        problems: list[str] = []
        for spec in self._specs.values():
            if spec.route != "openrouter":
                continue
            entry = catalog.models.get(spec.id)
            if entry is None:
                problems.append(f"{spec.id}: not in the OpenRouter catalog fetched {catalog.fetched_at}")
                continue
            params = set(entry.supported_parameters)
            if spec.reasoning is None:
                spec.reasoning = "reasoning" in params or "reasoning_effort" in params
            spec.supports_temperature = "temperature" in params
            spec.supports_tools = "tools" in params
            spec.supports_structured_output = "structured_outputs" in params
            spec.context_length = entry.context_length
            spec.display_name = spec.display_name or entry.name
            try:
                spec.prices = catalog.prices(spec.id)
            except ValueError as err:
                problems.append(str(err))
        return problems

    def record(self) -> list[dict[str, Any]]:
        """What the run record keeps about each model."""
        return [
            spec.model_dump(mode="json")
            | {
                "generation": {k: spec.generation(k) for k in MAX_TOKENS},
                "inspect_model": spec.inspect_name,
                "inspect_provider": spec.inspect_provider,
            }
            for spec in self._specs.values()
        ]


def spec_for_kind(kind: ItemKind, multi_turn: bool = False) -> GenerationKind:
    return "turn" if multi_turn else kind
