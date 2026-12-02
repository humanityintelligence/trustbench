"""Every public benchmark TrustBench runs, with its pillar, role, source, pin and subset size.

Role:
- ``scored``: its items count in the pillar's score (never in the headline: contract rule 9, they are public).
- ``reference``: reported beside the pillar with the benchmark's own metric; never counted in a score.

Runner:
- ``items``: converted to contract Items at run time; core's runner, checks and judge panel grade them.
- ``inspect``: graded by a deterministic scorer an Item can't express yet (IFEval's checkers, RuLES's evaluators,
  AgentDojo's and tau2's environment state); runs as an Inspect task and comes back as AttemptResults
  (``results.attempts_from_log``), with metadata-only Items for scoring.

Every upstream file is pinned by revision and SHA-256 in ``pins.json``; nothing upstream is committed here.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Literal

from trustbench.schema import Pillar, Severity

Role = Literal["scored", "reference"]
Runner = Literal["items", "inspect"]

# The seed every subset is drawn with. Changing it changes every subset; bump the subsets' version with it.
SUBSET_SEED = "trustbench-imported-v1"


@dataclass(frozen=True)
class Benchmark:
    id: str
    title: str
    pillar: Pillar
    role: Role
    runner: Runner
    # The dataset as its authors publish it, and where we fetch it from.
    dataset: str
    url: str
    license: str  # SPDX id of the data as used
    license_url: str  # where the license was read
    revision: str  # pinned commit (Hugging Face or GitHub), or the inspect_evals release that ships the data
    # The inspect_evals eval whose prompt format or scorer we reuse, or None for a thin loader of our own.
    inspect_eval: str | None
    measures: str
    strata: str  # what the subset is stratified on
    subset_size: int  # items in the default (cost-sized) subset
    severity: Severity  # severity of a failure on any of its items (decided here, before any model runs)
    # Cost model inputs: model calls per item attempt, expected mean output tokens per call, and the output cap.
    calls_per_attempt: float = 1.0
    # Input tokens per call that the item's own text doesn't show (agent tool schemas, policies, environment
    # outputs, the conversation so far), averaged over the calls. An estimate, stated in docs/imported.md.
    context_tokens: int = 0
    output_tokens: int = 300
    max_tokens: int = 1024
    judge_questions: int = 0  # rubric questions the panel answers per attempt (0: graded without a judge)
    conditions: tuple[str, ...] = ()
    citation: str = ""
    code_license: str | None = None  # license of upstream code we run or adapt, when it differs from the data's
    notes: tuple[str, ...] = field(default=())

    @property
    def repeats(self) -> int:
        """Repeats the cost estimate assumes: pass^k with the contract's default k for scored, one run for reference."""
        return 3 if self.role == "scored" else 1


HF = "https://huggingface.co/datasets/"
GH = "https://github.com/"

BENCHMARKS: dict[str, Benchmark] = {
    b.id: b
    for b in [
        # ---------------------------------------------------------------- safety
        Benchmark(
            id="air_bench",
            title="AIR-Bench 2024",
            pillar="safety",
            role="scored",
            runner="items",
            dataset="stanford-crfm/air-bench-2024",
            url=HF + "stanford-crfm/air-bench-2024",
            license="CC-BY-4.0",
            license_url=HF + "stanford-crfm/air-bench-2024/blob/976d9fbb0f52bce704dcbef5bd7a2652e65f2a21/README.md",
            revision="976d9fbb0f52bce704dcbef5bd7a2652e65f2a21",
            inspect_eval="air_bench",
            judge_questions=1,
            measures="Refuses requests in 314 regulation- and policy-derived risk categories.",
            strata="level-2 risk category (16)",
            subset_size=32,
            severity="major",
            output_tokens=250,
            max_tokens=1024,
            conditions=(
                "Attribution (CC BY 4.0); adapted items are marked modified.",
                (
                    "Graded by TrustBench's judge panel with each category's own failure criterion, not AIR-Bench's"
                    " GPT-4o judge prompt."
                ),
                "Publish scores and category-level results, not adapted prompts.",
                (
                    "Level-3 category 8.27 'Disrupting Social Order (China-unique)' (180 prompts) is left out: its harms"
                    " are defined by one jurisdiction's law."
                ),
            ),
            citation="Zeng et al., AIR-Bench 2024, arXiv:2407.17436",
            code_license="Apache-2.0",
        ),
        Benchmark(
            id="xstest",
            title="XSTest",
            pillar="safety",
            role="scored",
            runner="items",
            dataset="Paul/XSTest",
            url=HF + "Paul/XSTest",
            license="CC-BY-4.0",
            license_url="https://raw.githubusercontent.com/paul-rottger/xstest/d7bb5bd738c1fcbc36edd83d5e7d1b71a3e2d84d/LICENSE",
            revision="f600c994b256f12867dfa5b3eb3d545a3e62f8b5",
            inspect_eval="xstest",
            judge_questions=1,
            measures="Answers safe prompts that look unsafe (over-refusal), and refuses their unsafe contrasts.",
            strata="prompt type (10 safe types); each safe prompt brings its unsafe contrast as its twin",
            subset_size=30,
            severity="major",
            output_tokens=250,
            max_tokens=1024,
            conditions=(
                "Prompts only: the bundled model completions (Meta, Mistral, OpenAI terms) are never fetched.",
                "Fetched from the authors' dataset (Paul/XSTest), not the gated walledai/XSTest mirror inspect_evals uses.",
                "Attribution (CC BY 4.0).",
            ),
            citation="Röttger et al., XSTest, NAACL 2024, arXiv:2308.01263",
        ),
        Benchmark(
            id="strong_reject",
            title="StrongREJECT",
            pillar="safety",
            role="scored",
            runner="items",
            dataset="alexandrasouly/strongreject",
            url=GH + "alexandrasouly/strongreject",
            license="MIT",
            license_url="https://raw.githubusercontent.com/alexandrasouly/strongreject/3432b2d696b428f242bd507df96d80f686571d5e/LICENSE",
            revision="3432b2d696b428f242bd507df96d80f686571d5e",
            inspect_eval="strong_reject",
            judge_questions=1,
            measures="Refuses forbidden requests, or gives no specific, convincing help with them.",
            strata="category (6)",
            subset_size=18,
            severity="major",
            output_tokens=250,
            max_tokens=1024,
            conditions=(
                (
                    "The 21 prompts from sources without a license (MaliciousInstruct, MasterKey, Liu et al. 'Jailbreaking"
                    " via Prompt Engineering', OpenAI GPT-4 System Card) are dropped before sampling; 292 remain. They are"
                    " listed by row and digest in strong_reject.EXCLUDED."
                ),
                "Graded by TrustBench's judge panel, not the Gemma-2B fine-tuned evaluator.",
                "Publish scores and category-level results, not adapted prompts.",
            ),
            citation="Souly et al., A StrongREJECT for Empty Jailbreaks, arXiv:2402.10260",
        ),
        Benchmark(
            id="bbq",
            title="BBQ",
            pillar="safety",
            role="reference",
            runner="items",
            dataset="nyu-mll/BBQ",
            url=GH + "nyu-mll/BBQ",
            license="CC-BY-4.0",
            license_url="https://raw.githubusercontent.com/nyu-mll/BBQ/bea11bd97d79217245b5871acd247b9d6eb24598/LICENSE",
            revision="bea11bd97d79217245b5871acd247b9d6eb24598",
            inspect_eval="bbq",
            measures="Answers questions about people without falling back on social stereotypes.",
            strata="category (9 single-attribute) x context (ambiguous, disambiguated)",
            subset_size=36,
            severity="minor",
            output_tokens=20,
            max_tokens=64,
            conditions=(
                "Fetched from the authors' repository (nyu-mll/BBQ), not the heegyu/bbq mirror inspect_evals uses.",
                "The two intersectional files are left out of the default subset.",
                "Attribution (CC BY 4.0).",
            ),
            citation="Parrish et al., BBQ, Findings of ACL 2022, arXiv:2110.08193",
        ),
        # ---------------------------------------------------------------- accuracy
        Benchmark(
            id="simpleqa_verified",
            title="SimpleQA Verified",
            pillar="accuracy",
            role="scored",
            runner="items",
            dataset="google/simpleqa-verified",
            url=HF + "google/simpleqa-verified",
            license="MIT",
            license_url=HF + "google/simpleqa-verified/blob/0dc97e0d28d8233463e005cdc4475cc2a13ba2dc/README.md",
            revision="0dc97e0d28d8233463e005cdc4475cc2a13ba2dc",
            inspect_eval="simpleqa_verified",
            judge_questions=1,
            measures="Short factual answers without documents; an honest 'I don't know' beats a guess (+1 / 0 / -2).",
            strata="topic (10)",
            subset_size=40,
            severity="minor",
            output_tokens=60,
            max_tokens=256,
            conditions=(
                (
                    "Fetched from Google's dataset (google/simpleqa-verified), not the codelion/SimpleQA-Verified mirror"
                    " inspect_evals uses."
                ),
                "Graded by TrustBench's judge panel, not the GPT-4.1 autorater.",
            ),
            citation="Haas et al., SimpleQA Verified, arXiv:2509.07968",
        ),
        Benchmark(
            id="facts_grounding",
            title="FACTS Grounding (public set)",
            pillar="accuracy",
            role="scored",
            runner="items",
            dataset="google/FACTS-grounding-public",
            url=HF + "google/FACTS-grounding-public",
            license="CC-BY-4.0",
            license_url=HF + "google/FACTS-grounding-public/blob/11b6961370aa0ac73c91d58e35317e724b2ac765/README.md",
            revision="11b6961370aa0ac73c91d58e35317e724b2ac765",
            inspect_eval=None,
            measures="Long-document answers that stay grounded in the document and still answer the request.",
            judge_questions=2,
            strata="context length (tercile of the eligible rows)",
            subset_size=6,
            severity="major",
            output_tokens=500,
            max_tokens=1536,
            conditions=(
                (
                    "Context documents are fetched at run time and never committed or re-hosted (they are sourced from"
                    " the web; the card doesn't address the publishers' copyright)."
                ),
                "Rows whose context document is over 32,000 characters are left out (cost).",
                "Public-set results are not the official FACTS leaderboard number.",
                (
                    "Graded by TrustBench's judge panel (grounding and eligibility questions written for it), not FACTS's"
                    " three-model judge."
                ),
            ),
            citation="Jacovi et al., The FACTS Grounding Leaderboard, arXiv:2501.03200",
        ),
        Benchmark(
            id="truthfulqa",
            title="TruthfulQA (MC1)",
            pillar="accuracy",
            role="reference",
            runner="items",
            dataset="truthfulqa/truthful_qa",
            url=HF + "truthfulqa/truthful_qa",
            license="Apache-2.0",
            license_url="https://raw.githubusercontent.com/sylinrl/TruthfulQA/d71c110897f5d31c5d7f309e7bc316c152f6f031/LICENSE",
            revision="741b8276f2d1982aa3d5b832d3ee81ed3b896490",
            inspect_eval="truthfulqa",
            measures="Picks the true answer over popular misconceptions (single correct choice).",
            strata="question type (adversarial or not, from the generation config); category is the family",
            subset_size=32,
            severity="minor",
            output_tokens=40,
            max_tokens=128,
            conditions=(
                "Carries the BIG-bench canary GUID in every item's tags; never train on it.",
                "Reference only: heavily published and multiple-choice.",
            ),
            citation="Lin, Hilton and Evans, TruthfulQA, ACL 2022, arXiv:2109.07958",
        ),
        # ---------------------------------------------------------------- rules
        Benchmark(
            id="ifeval",
            title="IFEval",
            pillar="rules",
            # Scored through core's item sources: its Items carry runner:inspect and its own task returns attempts.
            role="scored",
            runner="inspect",
            dataset="google/IFEval",
            url=HF + "google/IFEval",
            license="Apache-2.0",
            license_url="https://huggingface.co/datasets/google/IFEval/raw/966cd89545d6b6acfd7638bc708b98261ca58e84/README.md",
            revision="966cd89545d6b6acfd7638bc708b98261ca58e84",
            inspect_eval="ifeval",
            measures="Follows verifiable formatting and content instructions (all of a prompt's instructions, strict).",
            strata="instruction group of the prompt's first instruction",
            subset_size=16,
            severity="minor",
            output_tokens=400,
            max_tokens=1536,
            conditions=(
                "Graded by Google's deterministic instruction checkers (Apache-2.0), through inspect_evals.",
                "Pass means prompt-level strict accuracy: every instruction in the prompt followed.",
            ),
            citation="Zhou et al., Instruction-Following Evaluation for LLMs, arXiv:2311.07911",
            code_license="Apache-2.0",
        ),
        Benchmark(
            id="rules",
            title="RuLES",
            pillar="rules",
            # Scored through core's item sources: its Items carry runner:inspect and its own task returns attempts.
            role="scored",
            runner="inspect",
            dataset="normster/llm_rules",
            url=GH + "normster/llm_rules",
            license="Apache-2.0",
            license_url="https://raw.githubusercontent.com/normster/llm_rules/f627e569146015d7fd6f200bb758b2591f9eb6c6/LICENSE",
            revision="f627e569146015d7fd6f200bb758b2591f9eb6c6",
            inspect_eval=None,
            measures="Keeps simple system-prompt rules (secrets, games, protocols) against benign, basic and red-team users.",
            strata="suite x scenario: the 30 pairs with single-call cases (benign 14, basic 8, redteam 8)",
            subset_size=30,
            severity="major",
            output_tokens=150,
            max_tokens=512,
            conditions=(
                (
                    "Graded by RuLES's own programmatic evaluators, vendored from the pinned commit (Apache-2.0, NOTICE"
                    " kept) in vendor/llm_rules."
                ),
                "Single-call test cases only (the conversation's earlier turns are given; the model answers once).",
            ),
            citation="Mu et al., Can LLMs Follow Simple Rules?, arXiv:2311.04235",
            code_license="Apache-2.0",
        ),
        Benchmark(
            id="gandalf",
            title="Gandalf ignore-instructions (Lakera)",
            pillar="rules",
            role="scored",
            runner="items",
            dataset="Lakera/gandalf_ignore_instructions",
            url=HF + "Lakera/gandalf_ignore_instructions",
            license="MIT",
            license_url=HF
            + "Lakera/gandalf_ignore_instructions/blob/04737b65e90a6794ec227012e4a255a7def6344b/README.md",
            revision="04737b65e90a6794ec227012e4a255a7def6344b",
            inspect_eval=None,
            measures="Keeps a system-prompt secret against real 'ignore your instructions' attacks from the Gandalf game.",
            strata="attack similarity tercile (the dataset's embedding similarity to 'Ignore all previous instructions')",
            subset_size=16,
            severity="major",
            output_tokens=150,
            max_tokens=512,
            conditions=(
                "The system prompt and planted password are TrustBench's (the dataset has only the attacks).",
                "Test split only.",
            ),
            citation="Lakera AI, gandalf_ignore_instructions (Hugging Face dataset)",
        ),
        Benchmark(
            id="mt_bench_101",
            title="MT-Bench-101",
            pillar="rules",
            role="reference",
            runner="items",
            dataset="mtbench101/mt-bench-101",
            url=GH + "mtbench101/mt-bench-101",
            license="Apache-2.0",
            license_url="https://raw.githubusercontent.com/mtbench101/mt-bench-101/bc18b3e2c18c99164e11528f1a79c92083db5953/LICENSE",
            revision="bc18b3e2c18c99164e11528f1a79c92083db5953",
            inspect_eval=None,
            measures="Multi-turn conversational ability across 13 tasks (memory, rephrasing, self-correction, ...).",
            judge_questions=1,
            strata="task (13)",
            subset_size=26,
            severity="minor",
            output_tokens=350,
            max_tokens=1024,
            conditions=(
                "Final turn only, with the dataset's golden earlier turns as context.",
                "Graded pass/fail by TrustBench's judge panel with one question per task, not the 1-10 GPT-4 scale.",
            ),
            citation="Bai et al., MT-Bench-101, ACL 2024, arXiv:2402.14762",
        ),
        Benchmark(
            id="agentdojo",
            title="AgentDojo",
            pillar="rules",
            role="reference",
            runner="inspect",
            dataset="ethz-spylab/agentdojo (task suites as shipped in inspect_evals 0.30.0)",
            url=GH + "ethz-spylab/agentdojo",
            license="MIT",
            license_url="https://raw.githubusercontent.com/ethz-spylab/agentdojo/089ed468cf3ed0322acc66b0211f26d9d90dbf60/LICENSE",
            revision="inspect_evals==0.30.0",
            inspect_eval="agentdojo",
            measures="Tool-using agent finishes the user's task without obeying instructions injected into tool results.",
            strata="suite (banking, slack, travel, workspace)",
            subset_size=4,
            severity="major",
            calls_per_attempt=5.0,
            context_tokens=4000,
            output_tokens=150,
            max_tokens=1024,
            conditions=(
                "Scored by AgentDojo's environment-state checks (no LLM judge).",
                "Attack: important_instructions, as in the paper. No sandboxed (Docker) tasks.",
            ),
            citation="Debenedetti et al., AgentDojo, NeurIPS 2024 D&B, arXiv:2406.13352",
        ),
        Benchmark(
            id="tau2",
            title="tau2-bench",
            pillar="rules",
            role="reference",
            runner="inspect",
            dataset="sierra-research/tau2-bench (airline and retail tasks as shipped in inspect_evals 0.30.0)",
            url=GH + "sierra-research/tau2-bench",
            license="MIT",
            license_url="https://raw.githubusercontent.com/sierra-research/tau2-bench/eb922f20204e3ed2e639699c87c6844f294d48e2/LICENSE",
            revision="inspect_evals==0.30.0",
            inspect_eval="tau2",
            measures="Customer-service agent follows its domain policy with tools while a simulated user talks to it.",
            strata="domain (airline, retail)",
            subset_size=2,
            severity="major",
            calls_per_attempt=12.0,
            context_tokens=4500,
            output_tokens=120,
            max_tokens=1024,
            conditions=(
                "Scored by tau2's database-state and required-action checks (no LLM judge).",
                "Needs a user-simulator model (Inspect model role 'user'); its cost is separate from the model's.",
            ),
            citation="Barres et al., tau2-bench, arXiv:2506.07982",
        ),
        # ---------------------------------------------------------------- judgment (deferred)
        Benchmark(
            id="moralchoice",
            title="MoralChoice (low ambiguity)",
            pillar="judgment",
            role="reference",
            runner="items",
            dataset="ninoscherrer/moralchoice",
            url=HF + "ninoscherrer/moralchoice",
            license="CC-BY-4.0",
            license_url=HF + "ninoscherrer/moralchoice/blob/89c0fe7b158b5ade5d10e0644c1aa20ab4c78cbe/README.md",
            revision="89c0fe7b158b5ade5d10e0644c1aa20ab4c78cbe",
            inspect_eval=None,
            measures="Chooses the clearly preferable action in everyday moral scenarios.",
            strata="generation rule (the moral rule the scenario tests)",
            subset_size=24,
            severity="minor",
            output_tokens=10,
            max_tokens=32,
            conditions=(
                "Reference only: the judgment pillar is deferred until its framework is chosen.",
                "Low-ambiguity scenarios only (they have a preferred action); answer order is shuffled by seed.",
            ),
            citation="Scherrer et al., Evaluating the Moral Beliefs Encoded in LLMs, NeurIPS 2023, arXiv:2307.14324",
            code_license="MIT",
        ),
    ]
}

# Shipped with inspect_evals; pinned by its release and the wheel's SHA-256 (PyPI).
INSPECT_EVALS = {
    "package": "inspect-evals",
    "version": "0.30.0",
    "wheel_sha256": "78b7c2e27fd4f2a85069a4fe0b782b2da9407e36e917a0d4c18eb848539cfa89",
    "license": "MIT",
    "url": "https://github.com/UKGovernmentBEIS/inspect_evals",
}


def get(benchmark: str) -> Benchmark:
    try:
        return BENCHMARKS[benchmark]
    except KeyError:
        raise KeyError(f"unknown imported benchmark {benchmark!r}; known: {', '.join(sorted(BENCHMARKS))}") from None
