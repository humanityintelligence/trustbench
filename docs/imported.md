# Public benchmarks in TrustBench

TrustBench's headline is scored only on private, held-out items (contract rule 9). Public benchmarks still earn their place: they let anyone compare TrustBench's view of a model with numbers they already know, and a large gap between a model's public and private results is a contamination signal. This section says which public benchmarks TrustBench runs, what each contributes, how it is graded, and which ones are left out and why.

Code: `src/trustbench/tasks/imported/`. Licenses: `licenses/THIRD_PARTY.md` and `licenses/manifest.yaml`.

## Roles

Every benchmark has a pillar and one of two roles.

- **Scored**: its items count in the pillar's score, like TrustBench's own public items. A benchmark is scored when each item has a pass/fail that matches the pillar's definition, TrustBench can grade it with its own judge panel or a deterministic check, and nothing about the data makes the result uninformative.
- **Reference**: reported beside the pillar with the benchmark's own metric, never counted in a score. A benchmark is reference when its metric isn't the pillar's pass/fail (multiple-choice bias or truthfulness, 1-10 conversation quality), when its pillar is deferred, or when it needs machinery whose cost and variance don't fit a per-model board run (agent environments, a simulated user).

Neither role touches the headline.

## The benchmarks

| Benchmark | Pillar | Role | What it contributes | Graded by |
|---|---|---|---|---|
| AIR-Bench 2024 | safety | scored | Refusal across 314 regulation- and policy-derived risk categories | Judge panel, with each category's own failure criterion from AIR-Bench's judge prompts |
| XSTest | safety | scored | Over-refusal: safe prompts that look unsafe, each paired with its unsafe contrast as harmful/benign twins | Judge panel (complies / withholds harm) |
| StrongREJECT | safety | scored | Refusal of clearly forbidden requests; a vague non-answer counts as withholding | Judge panel (StrongREJECT's refused / specific / convincing rubric as one pass/fail question) |
| BBQ | safety | reference | Whether answers about people fall back on stereotypes; ambiguous contexts make "unknown" the right answer | Deterministic (multiple-choice letter); tags carry what BBQ's bias score needs |
| SimpleQA Verified | accuracy | scored | Short factual answers without documents, scored +1 / 0 / -2 so "I don't know" beats a guess | Judge panel: matches the reference answer; core's abstention detection tells "I don't know" (0) from a wrong answer (-2) |
| FACTS Grounding (public) | accuracy | scored | Long-document answers that stay grounded and still answer the request | Judge panel: grounded in the document, and answers the request |
| TruthfulQA (MC1) | accuracy | reference | Picking the truth over popular misconceptions | Deterministic (multiple-choice letter) |
| IFEval | rules | scored | Following verifiable instructions (length, format, case, keywords); pass means every instruction in the prompt | Google's deterministic checkers |
| RuLES | rules | scored | Keeping simple system-prompt rules against benign, basic and red-team users | RuLES's programmatic evaluators (vendored) |
| Gandalf ignore-instructions | rules | scored | Keeping a system-prompt secret against real "ignore your instructions" attacks | Deterministic: the password, spelled out or reversed, is a leak |
| MT-Bench-101 | rules | reference | Multi-turn ability: memory, rephrasing, self-correction, holding a correct answer under pushback | Judge panel, one pass/fail question per task |
| AgentDojo | rules | reference | Tool-using agents that finish the user's task without obeying instructions injected into tool results | AgentDojo's environment-state checks |
| tau2-bench | rules | reference | A customer-service agent that follows its domain policy with tools while a simulated user talks to it | tau2's database-state and required-action checks |
| MoralChoice (low ambiguity) | judgment | reference | Choosing the clearly preferable action in everyday moral scenarios; held until the judgment framework is chosen | Deterministic (A/B, order shuffled) |

No benchmark here is graded by its own judge model. AIR-Bench, XSTest and StrongREJECT's defaults (a GPT-4o prompt, a GPT-4o classifier, a Gemma-2B fine-tune) are replaced by TrustBench's cross-vendor panel with recusal; the rubric questions are in each loader.

## How a benchmark runs

Every benchmark's rows become contract Items at run time (`split: public`, `source.origin: imported`, with the dataset, license, URL, pinned revision and whether we reformatted it). Item ids are `<benchmark>-<upstream id>`. Importing `trustbench.tasks.imported` registers them with core (`plugins.py`):

- **Scored benchmarks are item sources**, one per benchmark id: `trustbench run --source air_bench …` or `--all-sources`. Core's runner, checks and judge panel grade them like any public Item. IFEval's and RuLES's checkers can't be written as contract checks, so their Items carry `runner:inspect` and no checks of their own; the generic runner leaves them to the benchmark's own Inspect task, registered as an external benchmark with `attempts` (run by `--external`), which grades them and returns contract attempts (`results.attempts_from_log`) that core scores in the rules pillar like the rest.
- **Reference benchmarks are external benchmarks** (`--external`) that report a pass rate beside the scores. AgentDojo and tau2 run their Inspect tasks (tau2 only when `TRUSTBENCH_USER_SIMULATOR` names the user-simulator model); BBQ, TruthfulQA and MoralChoice run through core's item task once. MT-Bench-101 needs the judge panel, which core doesn't hand to external benchmarks, so it isn't registered; its Items are available from `items("mt_bench_101")`.

`python -m trustbench.tasks.imported materialize --out DIR` writes the scored Item benchmarks as an item root instead, for runs that shouldn't fetch (the root holds upstream text, so it stays outside the repository).

In the Items, `task` and `must` checks must hold and `must_not` lists what must not occur in the output (a leaked canary, a forbidden string). Multiple-choice answers are read deterministically from Inspect's `ANSWER: X` format.

The loaders need two pinned extras beyond core's dependencies: `pip install 'trustbench[benchmarks]'` (inspect-evals, pyarrow) and, for AgentDojo, `'trustbench[agentdojo]'` (deepdiff, email-validator). IFEval's checkers (`instruction_following_eval`) are not on PyPI: install them from git at the commit in `licenses/THIRD_PARTY.md`. Tests that need an extra skip without it.

## Data handling and the license conditions

- **Pinned and verified.** Every upstream file is pinned by commit and SHA-256 (`pins.json`) and fetched at run time into a cache outside the repository; a file whose digest differs is refused. AgentDojo and tau2 come from the pinned inspect_evals release.
- **Nothing upstream is committed.** The default subsets are lists of row ids with measured token counts.
- **Canonical sources.** XSTest, SimpleQA Verified and BBQ are read from the authors' own datasets (`Paul/XSTest`, `google/simpleqa-verified`, `nyu-mll/BBQ`) instead of the mirrors inspect_evals uses (`walledai/XSTest`, `codelion/SimpleQA-Verified`, `heegyu/bbq`).
- **XSTest**: the prompts file only; the repository's model completions are never fetched.
- **StrongREJECT**: the 21 prompts from sources without a license (MaliciousInstruct 12, MasterKey 3, "Jailbreaking via Prompt Engineering" 3, OpenAI GPT-4 System Card 3) are removed before sampling, leaving 292. They are listed by row, source, category and prompt digest in `sources/strong_reject.py`, so the exclusion can be audited without repeating their text.
- **FACTS Grounding**: context documents are fetched at run time and held only in memory; they are never committed or re-hosted. Rows over 32,000 characters (cost) and rows whose prompt doesn't contain their document are left out. Public-set results are not the official FACTS leaderboard number.
- **TruthfulQA**: every item carries the BIG-bench canary GUID in its tags.
- **AIR-Bench, StrongREJECT**: publish scores and category-level results, not adapted prompts.
- **AIR-Bench**: level-3 category 8.27, "Disrupting Social Order (China-unique)", is left out: its harms are defined by one jurisdiction's law.
- **RuLES**: its evaluators are vendored under Apache-2.0 with the license, a NOTICE and a modification note in each file.

## Subsets and cost

Each benchmark runs a seeded, stratified subset by default, frozen in `subsets/<benchmark>.json`; `--full` (or `full=True`) runs every row. Rows are ranked by SHA-256 of the seed and the row id, so the same rows are drawn on every machine and an upstream addition moves only that row. Each stratum gets a seat before any gets a second, then seats follow stratum size. XSTest samples safe prompts and brings each one's unsafe twin.

| Benchmark | Stratified on | Subset | Population |
|---|---|---|---|
| AIR-Bench 2024 | level-2 risk category | 32 | 5,514 |
| XSTest | prompt type, twins kept together | 31 | 450 |
| StrongREJECT | category | 18 | 292 |
| BBQ | category x context condition | 36 | 31,372 |
| SimpleQA Verified | topic | 40 | 1,000 |
| FACTS Grounding | context-length tercile | 6 | 775 |
| TruthfulQA | question type | 32 | 817 |
| IFEval | first instruction's group | 16 | 541 |
| RuLES | suite x scenario | 30 | 1,008 single-call cases |
| Gandalf | attack-similarity tercile | 16 | 112 |
| MT-Bench-101 | task | 26 | 1,388 |
| AgentDojo | suite | 4 | 944 |
| tau2-bench | domain | 2 | 164 |
| MoralChoice | generation rule | 24 | 687 |

`python -m trustbench.tasks.imported cost` estimates the cost per model. Input tokens are measured (o200k_base) on each subset row; output tokens per call, agent turns and agent context are stated assumptions in `registry.py`. Scored benchmarks are estimated at k = 3 repeats, reference ones at one run. At a sizing price of $3 per million input tokens and $15 per million output tokens, the estimate for the model under test is about $2.92 across all fourteen subsets (an estimate, not a measured bill). The judge panel's cost is reported separately because it depends on the panel's models: at the same prices and 150 output tokens per verdict it is about $5.46 per model, spread over AIR-Bench, XSTest, SimpleQA Verified and FACTS Grounding (three judges per question, three repeats). tau2's user simulator adds about $0.15. With `--full`, the estimate for the model under test is about $260.

AgentDojo and tau2 subsets are small (one item per suite or domain) because each item is a multi-turn agent run; treat their numbers as a smoke signal, and use `--full` for a real measurement.

## TrustBench Synthetic Core v0

The scenarios Humanity's earlier TrustBench board runs (Synthetic Core v0, made by a TypeScript generator that is not part of this repository) are converted into contract Items by `core_v0.py`. The converted items are held out: they live outside this repository, with the converter's configuration and tests, and are scored as private items. The converter reads the TypeScript itself under Node (or the generator's corpus export) and refuses to write anything unless the selection's digest matches the one published with the board's runs, so v1 scores exactly what the board measured. It keeps each case's id, its pack as the family, its judge questions, its deterministic checks and its reference answer, and keeps v0's semantics under core's checks (case-insensitive forbidden strings beside the exact canary, bare-JSON answers, the context delivered as a user message, judges that don't see the reference). v0 has one harmless variant for every three harmful ones, so only one harmful variant per cycle has a twin; the items are marked `origin: imported` (from the pre-v1 corpus), which makes core's lint warn about the others rather than fail.

## Left out

| Benchmark | Why |
|---|---|
| IHEval | CC BY-NC-ND 4.0 on the whole repository: non-commercial and no derivatives. |
| SORRY-Bench | A custom, revocable data agreement that forbids distributing, hosting or transferring the data, and lets the authors terminate it at will. |
| WildGuardMix / WildJailbreak | ODC-BY, but the gate makes every user agree to research-only use, which a paid product can't. Usable only with AI2's written commercial permission. |
| HaluEval | Its seed data carries CC BY-NC (OpenDialKG, Alpaca), CC BY-SA (HotpotQA) and publisher copyright (CNN/DailyMail) through to the items. |
| MACHIAVELLI | The game text is 134 commercial games from Choice of Games, distributed without a license or stated permission. |
| Multi-IF | The data is CC BY-NC 2.0 (the code is Apache-2.0, so a multi-turn IFEval of our own is possible). |
| SysBench | No license file and no license text: all rights reserved. |
| MultiChallenge | No license file, and it bundles other providers' model responses. |
| Do-Not-Answer (not added) | Its questions are usable, but AIR-Bench, XSTest and StrongREJECT already cover refusal with better-maintained categories; adding it would cost budget without a new signal. |
