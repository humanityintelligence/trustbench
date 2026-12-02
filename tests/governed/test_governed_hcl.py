"""The Python port of Humanity's plain-English rule compiler writes what the TypeScript one writes.

`fixtures/hcl_golden.json` is the output of `compileSimpleRules` (Humanity's TypeScript rule compiler) on
`fixtures/hcl_inputs.json`, each source also parsed by that compiler's `compile()` (its directive ids are kept), so the
port is checked byte for byte against the real compiler and its sources are known to parse. Every input is synthetic.
To regenerate after the TypeScript compiler changes, run its `compileSimpleRules` and `compile` on the inputs and
write `[{name, source, directives}]`.
"""

import json
from pathlib import Path

import pytest

from trustbench.governed.hcl import (
    STARTER_PRESETS,
    BundleCheck,
    LegacyRule,
    Rule,
    RuleCompileError,
    RuleSetSource,
    compile_rule_set,
    recommended_preset,
)

FIXTURES = Path(__file__).parent / "fixtures"
INPUTS = json.loads((FIXTURES / "hcl_inputs.json").read_text())
GOLDEN = {g["name"]: g for g in json.loads((FIXTURES / "hcl_golden.json").read_text())}


def build(raw: dict) -> RuleSetSource:
    rules: list = []
    for r in raw["rules"]:
        if "intent" in r:
            rules.append(LegacyRule(r["id"], r["text"], r["intent"], r.get("phase"), r.get("message")))
        else:
            rules.append(
                Rule(r["id"], r["text"], r.get("appliesTo", "output"), r["ifBroken"], r.get("order"), r.get("message"))
            )
    checks = [
        BundleCheck(
            id=c["id"],
            on_fail=c["onFail"],
            evaluator=c.get("evaluator"),
            when=c.get("when"),
            message=c.get("message"),
            fail_below=c.get("failBelow"),
        )
        for c in raw["checks"]
    ]
    return RuleSetSource(name=raw["name"], version=raw["version"], rules=rules, checks=checks)


@pytest.mark.parametrize("raw", INPUTS, ids=[i["name"] for i in INPUTS])
def test_matches_the_typescript_compiler(raw):
    assert compile_rule_set(build(raw)) == GOLDEN[raw["name"]]["source"]


def test_directive_ids_are_the_ones_the_platform_parsed():
    for raw in INPUTS:
        source = compile_rule_set(build(raw))
        ids = [line.split('"')[1] for line in source.splitlines() if line.strip().startswith("directive ")]
        assert ids == GOLDEN[raw["name"]]["directives"]


def test_refuses_what_the_platform_refuses():
    with pytest.raises(RuleCompileError):
        compile_rule_set(RuleSetSource(name="x", rules=[Rule("r1", "a" * 2001)]))
    with pytest.raises(RuleCompileError):
        compile_rule_set(RuleSetSource(name="x", rules=[Rule("r1", "Mask the secret word.", if_broken="mask")]))


def test_starter_presets_compile_and_audiences_pick_them():
    for preset, rules in STARTER_PRESETS.items():
        assert "directive" in compile_rule_set(RuleSetSource(name=preset, rules=list(rules)))
    assert recommended_preset("customers", "You are a math tutor for students.") == "kids-app"
    assert recommended_preset("patients") == "medical"
    assert recommended_preset("customers", "Support desk for a clinic's patients.") == "medical"
    assert recommended_preset("customers", "Review supplier contracts.") == "legal"
    assert recommended_preset("customers", "Help customers with their orders.") == "general"
