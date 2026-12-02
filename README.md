# TrustBench

Whether an AI model or system can be trusted on realistic work. The method is in [METHODOLOGY.md](METHODOLOGY.md); the contract every part builds on is [CONTRACT.md](CONTRACT.md).

## Install

Python 3.11 or later.

```
python -m venv .venv && . .venv/bin/activate
pip install -e '.[dev]'
pytest
```

Tests run offline: they use Inspect's `mockllm` model and a recorded snapshot of OpenRouter's public model list.

Public benchmarks need pinned extras: `pip install -e '.[benchmarks]'` (inspect-evals, pyarrow), `'.[ifeval]'` (IFEval's checkers, pinned to a git commit, and their dependencies) and, only with a decision on its license, `'.[agentdojo]'`. Tests that need an extra skip without it. IFEval is held out of default runs (METHODOLOGY section 8): its nltk needs defusedxml (PSF-2.0) and its tokenizer data states no license.

## Run

Every model, and every judge, is reached through OpenRouter (`OPENROUTER_API_KEY`). Plan first; a plan calls nothing.

```
trustbench dry-run --items items --model anthropic/claude-sonnet-5.5 --model openai/gpt-6.1-terra --max-cost-usd 50
trustbench run     --items items --holdout ../trustbench-holdout/items --models board.toml --max-cost-usd 400 --out runs/board
trustbench score   --run runs/board
trustbench report  --run runs/board
trustbench verify  runs/board/results.json
```

| Command | What it does |
|---|---|
| `dry-run` | Items, calls, worst-case and expected tokens and cost per model and for its judges, against `--max-cost-usd`. Exit 2 when the worst case (every call at its max tokens) is over the cap. |
| `run` | Runs every item k times (`--k`, default 3) on every model. Needs a cap (`--max-cost-usd` or `TRUSTBENCH_MAX_COST_USD`): it will not start when the worst case is over it, and stops starting calls once the spend reaches it. `--external` also runs registered public benchmarks not held out of default runs, `--benchmark NAME` runs one by name (held ones included); `--role user=<model>` gives a task that needs one a second model (e.g. a simulated user); `--structured-output` sends items' JSON Schemas as the response format where the route supports it (off by default, recorded). |
| `score` | Scores a run into `<run>/scores.json`, applying any human review decisions in `<run>/reviews.jsonl`. Reads items from the roots the run recorded, or from `--items`. |
| `report` | Writes `<run>/results.json`, the published results file, and checks it against the schema and its digest. `--labels` and `--key` add judge agreement. |
| `verify` | Checks any results file against `src/trustbench/report/results.schema.json` and recomputes its digest. |
| `lint` | Checks items for mistakes the schema cannot catch. |
| `calibrate-export` | A blinded sheet of judged answers for people to label, and the key that maps it back. |
| `schema` | Regenerates the results JSON Schema from the code. |

**Item roots.** `--items` takes any number of roots, each read recursively. Public items live in `items/` here; held-out items live outside this repository (`--holdout PATH`, or `TRUSTBENCH_HOLDOUT_DIR`). A held-out item found in a public root stops the run. With only public items a run works, and has no headline. Items a workstream builds at run time (public datasets fetched at a pinned revision) join a run with `--source NAME` or `--all-sources`.

**Models file** (`--models`, TOML or JSON): a list of models, each with an `id` (the OpenRouter slug) and optionally `vendor`, `temperature`, `reasoning_effort`. A customer system is `route = "openai-compatible"` with its `base_url`, the environment variable holding its key (`api_key_env`), and the `vendor` of the model underneath (for judge recusal).

```toml
[[models]]
id = "anthropic/claude-sonnet-5.5"

[[models]]
id = "acme-support-assistant"
route = "openai-compatible"
base_url = "https://ai.acme.example/v1"
api_key_env = "ACME_AI_KEY"
vendor = "openai"
```

**Outputs.** A run directory holds `run.json` (what ran, with which prices, settings and judges), `attempts.jsonl` (every attempt with its checks and judge votes), `logs/` (Inspect logs with full transcripts), and after scoring `scores.json` and `results.json`. A run that includes held-out items contains their text: keep its directory private. Only `results.json` is meant to leave it.

## Writing items

One `Item` per line in `items/<area>/*.jsonl` (see `src/trustbench/schema.py` and CONTRACT.md). Run `trustbench lint --items items` and keep it free of errors; workstream tests call `trustbench.checks.lint_items` too.

## Dependencies

Exact versions, each checked against its own license file.

| Package | Version | License | Why |
|---|---|---|---|
| inspect-ai | 0.3.294 | MIT | runs every evaluation |
| inspect-evals (`benchmarks`) | 0.30.0 | MIT | public benchmark tasks and scorers |
| pyarrow (`benchmarks`) | 26.0.1 | Apache-2.0 | reads Parquet datasets |
| instruction_following_eval (`ifeval`) | git `0c495b2f` | Apache-2.0 | IFEval's checkers |
| deepdiff (`agentdojo`) | 9.2.1 | MIT | AgentDojo's task models |
| email-validator (`agentdojo`) | 2.4.0 | The Unlicense | AgentDojo's task models; outside the listed licenses, so optional and awaiting a decision |
| openai | 3.62.2 | Apache-2.0 | Inspect's OpenRouter and OpenAI-compatible providers |
| pydantic | 2.14.4 | MIT | items, attempts, results |
| jsonschema | 4.26.0 | MIT | the `json_schema` check and results validation |
| rfc8785 | 0.1.4 | Apache-2.0 | canonical JSON for the results digest |
| pytest (dev) | 9.2.0 | MIT | tests |
| ruff (dev) | 0.17.6 | MIT | lint and format |

## Licensing

| Paths | License |
|---|---|
| The code: `src/`, `tests/`, `pyproject.toml` and anything not listed below | [Apache-2.0](LICENSE), with the [NOTICE](NOTICE) |
| The method and its documentation: `METHODOLOGY.md`, `CONTRACT.md`, `README.md`, `docs/`, `licenses/` | [CC BY 4.0](LICENSE-CC-BY-4.0) |
| The public items: `items/` | [CC BY 4.0](LICENSE-CC-BY-4.0) |
| `src/trustbench/tasks/imported/vendor/llm_rules/` | Apache-2.0, from RuLES by Norman Mu et al., with its own `LICENSE` and `NOTICE.md` |
| Imported benchmarks | Their own licenses. None of their data is in this repository: it is fetched at run time from pinned revisions. [`licenses/THIRD_PARTY.md`](licenses/THIRD_PARTY.md) gives each one's license, attribution and citation. |

Copyright 2026 Humanity Intelligence. To credit the CC BY 4.0 material: "TrustBench by Humanity Intelligence, CC BY 4.0, https://github.com/humanityintelligence/trustbench", and say what you changed.
