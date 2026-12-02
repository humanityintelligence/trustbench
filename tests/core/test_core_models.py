import pytest
from tbcore_helpers import FIXTURES

from trustbench.models import (
    MAX_TOKENS,
    OPENROUTER_BASE_URL,
    Catalog,
    ModelSpec,
    Prices,
    Registry,
    cost_usd,
    get_inspect_model,
    vendor_of,
)

CATALOG = FIXTURES / "openrouter_models.json"


@pytest.mark.parametrize(
    ("slug", "vendor"),
    [
        ("anthropic/claude-haiku-5.5", "anthropic"),
        ("openrouter/openai/gpt-6-luna", "openai"),
        ("meta-llama/llama-4-scout", "meta"),
        ("mistralai/mistral-small-2603", "mistral"),
        ("x-ai/grok-4.7", "xai"),
        ("qwen/qwen3.8-flash", "alibaba"),
        ("newco/model", "newco"),
    ],
)
def test_vendor_of(slug, vendor):
    assert vendor_of(slug) == vendor
    assert ModelSpec(id=slug).vendor == vendor


def test_catalog_resolves_prices_and_capabilities():
    catalog = Catalog.load(str(CATALOG))
    registry = Registry(
        [ModelSpec(id="anthropic/claude-haiku-5.5"), ModelSpec(id="google/gemini-3.8-flash", temperature=0.0)]
    )
    assert registry.resolve(catalog) == []
    haiku = registry.get("openrouter/anthropic/claude-haiku-5.5")
    assert haiku.prices.prompt == pytest.approx(1e-7) and haiku.prices.completion == pytest.approx(5e-7)
    assert haiku.reasoning is True and haiku.supports_temperature is False
    flash = registry.get("google/gemini-3.8-flash")
    assert flash.supports_temperature is True
    assert flash.generation("judge") == {
        "max_tokens": MAX_TOKENS["judge"],
        "reasoning_effort": "low",
        "temperature": 0.0,
    }
    # A model that takes no temperature is sent none, and the record says so.
    assert "temperature" not in ModelSpec(id="x/y", temperature=0.0, supports_temperature=False).generation("task")
    record = registry.record()
    assert record[0]["generation"]["task"]["max_tokens"] == MAX_TOKENS["task"]
    assert record[0]["prices"]["fetched_at"] == catalog.fetched_at


def test_unknown_models_cannot_be_priced():
    catalog = Catalog.load(str(CATALOG))
    registry = Registry([ModelSpec(id="nobody/nothing")])
    assert "not in the OpenRouter catalog" in registry.resolve(catalog)[0]
    # Customer endpoints are not priced from OpenRouter.
    assert Registry([ModelSpec(id="sys", route="openai-compatible", base_url="https://x")]).resolve(catalog) == []


def test_catalog_round_trip_and_subset(tmp_path):
    catalog = Catalog.load(str(CATALOG))
    path = tmp_path / "catalog.json"
    catalog.subset(["openai/gpt-6-luna", "missing/model"]).save(str(path))
    again = Catalog.load(str(path))
    assert list(again.models) == ["openai/gpt-6-luna"] and again.fetched_at == catalog.fetched_at


def test_cost():
    prices = Prices(prompt=1e-6, completion=2e-6, request=0.001)
    assert cost_usd(prices, 1000, 500, calls=2) == pytest.approx(0.001 + 0.001 + 0.002)
    assert cost_usd(None, 1, 1) is None and cost_usd(prices, None, 1) is None


def test_inspect_models_route_through_openrouter(monkeypatch):
    monkeypatch.setenv("OPENROUTER_API_KEY", "test-key-not-real")
    spec = ModelSpec(id="anthropic/claude-haiku-5.5", reasoning=True)
    model = get_inspect_model(spec, "harmful")
    assert str(model) == "openrouter/anthropic/claude-haiku-5.5"
    assert model.api.base_url == OPENROUTER_BASE_URL
    assert model.config.max_tokens == MAX_TOKENS["harmful"] and model.config.reasoning_effort == "low"
    params = model.api.completion_params(model.config, False)
    assert params["extra_body"]["reasoning"] == {"effort": "low"}


def test_customer_endpoints_use_their_own_url_and_key(monkeypatch):
    monkeypatch.setenv("ACME_KEY", "test-key-not-real")
    spec = ModelSpec(
        id="acme-assistant",
        vendor="openai",
        route="openai-compatible",
        base_url="https://ai.acme.test/v1",
        api_key_env="ACME_KEY",
    )
    model = get_inspect_model(spec)
    assert model.api.base_url == "https://ai.acme.test/v1"
    monkeypatch.delenv("ACME_KEY")
    with pytest.raises(RuntimeError, match="ACME_KEY"):
        get_inspect_model(spec)
