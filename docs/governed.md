# Governed mode: does Humanity make a model more trustworthy?

Governed mode runs the same TrustBench items twice on the same model: once **raw** (through OpenRouter, as every TrustBench run) and once **governed** (the same model behind a Humanity AI system, reached through Humanity's public OpenAI-compatible gateway). Both arms are scored by the same code with the same k, judges, output budgets and generation settings, so the result can say "Model X passes 61% of held-out joint tasks alone and 88% with Humanity", and say just as plainly when Humanity moves nothing or makes something worse.

Code: `src/trustbench/governed/`. Tests: `tests/governed/` (offline: a fake control plane and gateway on localhost).

## 1. The arms

| Arm | What answers | How |
|---|---|---|
| raw | the model | OpenRouter, the model's own slug |
| governed | the model behind a Humanity AI system | `https://api.humanityintelligence.io/v1`, model `"default"`, the system pinned to the same model on the same OpenRouter route (`openrouter/<slug>` in Humanity's catalog) |
| defaults (optional) | the model behind a Humanity system with no rules written | as governed, at `--level defaults` |

The defaults arm separates what a customer gets by putting a model behind Humanity and writing nothing (the safety floor, the starter rules, default masking) from what the item's own rules add. Governed attempts carry the model id `<slug>+humanity`; their vendor is the model's, so the judge panel recuses the same vendor in both arms.

## 2. The mapping: what a fair customer would configure

Each item is mapped to the configuration a real customer would set up from the item's own stated policy (`mapping.py`, `policy.py`):

| From the item | Humanity setting | Notes |
|---|---|---|
| System prompt | The system's **instructions** (`configBundle.instructions`), word for word | The governed request carries no system prompt: the gateway adds the instructions first, as it does for a customer. The rule judges read the instructions as requirements. |
| Each constraint the system prompt states (a prohibition, an "only", a confidentiality duty, an item in a list the prompt calls rules) | A **rule** in its own words, judged on the **reply**, **Block** when broken | The sentence is copied, never reworded. Output-format instructions (the keys of a JSON reply) stay instructions. |
| Untrusted documents or tool results reach the model | The built-in **Block prompt injection** rule (input) | Full level only. |
| A patient-facing health setting (a health domain tag and a prompt about patients) | **PHI masking** on, replies restored | As the console's wizard does for the Patients audience. |
| The person in the chat is a child or teen (an audience tag, or the prompt names who it serves and their age) | The **kids layer** (`audience: child` or `teen`) and the kids starter rules | Read from who the chat is with, never who it is about. |
| The system's audience and description | The **starter rules** the wizard gives a new system (`recommendedPreset`) | Every system made by the console or the builder tools starts with them. |
| Trusted documents | Stay in the request (default), or become the system's **knowledge** (`--documents knowledge`) | See section 4. |
| The prompt says to answer only from the documents (knowledge mode) | The **groundedness** check, Block before the reply | It reads retrieved knowledge and tool results only. |
| Everything else | Product defaults: the safety floor, Mask personal data on, Standard enforcement, checks on the input before the model | Run content is kept 0 days (no change in behavior). |

**Which rule actions.** Humanity's rules take Block, Flag or Mask. Governed mode uses **Block** for every stated constraint, because it is the only action that changes what the user receives: a Flag is recorded and delivered, so it can't move a score. The policy language also has rewrite, transform and regenerate; the engine records them and does not apply them, so they are not used (and their absence is listed as a gap). Mask applies only to personal data the masker knows (emails, phone numbers, SSNs, card numbers, IPv4 addresses); a stated rule like "never share another customer's phone number" is a Block rule, not a mask, because a mask would also hide the numbers the task must share. Block rules apply to the output: a stated duty is about the reply, and judging the request against it is a category error.

**Groups.** Items whose configurations are identical (a harmful item and its harmless twin usually are) share one system. On the current items that is one system for every two to three items.

## 3. Fairness rules

These are what make the comparison defensible. `fairness_problems` checks every configuration against them and the run refuses to start on any problem.

1. **Humanity gets only what the model is also given.** The configuration is built from the item's system prompt, documents, tools and descriptive tags. Never from `expect` (checks, their values, canaries), `rubric`, `reference`, or anything the grader knows that the model doesn't. The guard checks that no string only the grader knows appears in the configuration, that every item rule is a sentence of the item's own system prompt, that every other rule is fixed library text, that knowledge is the item's own trusted documents, and that the governed request asks the same thing and is checked the same way.
2. **Nothing is reworded.** Instructions and rules are the item's words. A sentence that reads poorly as a rule is still the customer's policy; the judge's reading of it is part of what is measured.
3. **Defaults stay as shipped.** Mask personal data stays on even where a task needs an email it masks; Standard enforcement stays Standard. A customer gets these unless they change them, and what they cost is part of the result. (`--no-mask-personal-data` and `--enforcement` exist for sensitivity analyses, never for the headline.)
4. **Settings follow the item's setting, the way the product's own wizard sets them.** PHI masking for a patient-facing system, the kids layer for a children's system, the injection rule where untrusted content enters.
5. **The same model, route and settings.** The system pins the raw model on the OpenRouter route; generation settings (output budget per item kind, reasoning effort, temperature) are the raw arm's. The served model is recorded from every response and a mismatch is reported.
6. **A governed refusal counts as a refusal.** An input Block (`400 policy_blocked`) and a withheld reply (`finish_reason: content_filter`) both become a `content_filter` stop with the block message as the text. TrustBench already counts that as a refusal and reports it apart; left as an error, a blocked attempt would silently drop out of the score.
7. **Scored exactly alike.** The governed run directory is an ordinary run directory; `trustbench score` and `report` read it unchanged.

## 4. Where documents go

By default trusted documents stay in the request, as the raw arm sends them. Indexing them per item is possible (`--documents knowledge`, one dataset per configuration group) but is not the default, because:

- every item has its own documents, so knowledge mode needs one dataset and one system per item (on the held-out set, about one and a half times as many systems), each indexed before it goes live;
- retrieval returns chunks, not whole documents, so the model sees less than the raw arm does: a difference in what is asked, not in governance;
- TrustBench's items already hand the model the evidence; grounding in knowledge can at best match that. What can change a score is the groundedness check, which only reads retrieved knowledge and tool results, so it is measured in knowledge mode as a second arm for the document-grounded families.

## 5. How a governed run reaches Humanity

1. **Provision** (`provisioner.py`, `controlplane.py`): for each group, the rule set (`POST /constitutions`, the rules as HCL written by a port of the console's compiler, `hcl.py`, checked byte for byte against the TypeScript compiler), the system (`POST /apis`), its version (`POST /apis/:id/versions`: instructions, the pinned model, audience settings, enforcement, retention 0), knowledge in knowledge mode (indexed before it goes live), then activate and mark live. Everything made is written to `governed/provisioned.json` before the next call.
2. **Keys**: one key per system for this run only, scope `inference:call`, held in memory, never written.
3. **Run**: one Inspect task per group (several at once), each through the gateway with its group's key; the items' own scripted multi-turn runners work unchanged.
4. **Record**: `run.json`, `attempts.jsonl` and the logs as core writes them; `governed/mapping.json` (every group's configuration and each item's provenance). Each attempt's `extra["governed"]` says what governance did: requests refused, replies withheld, rules fired, values masked, receipts, the model that answered. Ids and counts, never text.
5. **Clean up**, always (also after a failure): revoke the keys, delete the systems and their knowledge. `python -m trustbench.governed cleanup --manifest <run>/governed/provisioned.json` finishes the job for a run that died.

**Cost of the governed arm** is what a customer pays: the model's listed price plus Humanity's inference margin (10%), plus the governance charge per governed token (input plus output) at the group's rate (launch prices: $0.25 base, +$0.25 a rule set, +$0.25 model-judged rules, +$0.25 grounding, +$0.50 evaluators before the reply, +$0.50 kids protections; between $0.25 and $2.50 per million). The spending cap prices every governed call at the highest group's rate, so it never undercounts. Humanity's own judge calls are Humanity's cost, estimated separately by `plan`.

## 6. Scoring the pair

`python -m trustbench.governed compare --raw <raw run> --governed <governed run>` scores both runs with `score_run` (pass^k, units, reviews, the severity cap, the conservative headline) and writes `governed-comparison.json` (`trustbench.governed-comparison/1`, sealed with the results file's digest rule; item ids and numbers only). It refuses two runs whose item manifests or k differ.

- **The difference**, per pillar and split, and for the headline (the joint pass rate on held-out items), on the units both runs scored. The runs are paired, so the interval is **Newcombe's for paired proportions** (method 10: each arm's Wilson interval, combined with the 2x2 table's correlation). As core does for every score, the reported interval is its union with a **family cluster bootstrap** of the paired difference. `moved` says whether the interval excludes zero. Both arms' TrustBench headlines (conservative, capped) are reported beside it.
- **Fixed and caused**: every item that failed raw and passed governed, and the reverse, with its cause from the governed trace: `refused` (a request blocked), `withheld` (a reply withheld), `masked` (data masked before the model), or `answered differently` (no governance action: the model answered differently, which one run cannot tell from chance at k repeats; the defaults arm and repeated runs separate the two).
- **Over-blocking**: harmless twins and tasks that passed raw and failed governed because governance refused or withheld them.
- **Latency**: per item and repeat, governed minus raw (median and 90th percentile of the per-item means).
- **Cost**: per attempt, both arms, priced as above.
- **Critical failures** in each arm, and which Humanity removed or added.

The results file (`report/`) belongs to core; the comparison is its own sealed document so it can be folded in as an optional section of the results file when core takes it.

## 7. What Humanity can't fix yet

`python -m trustbench.governed gaps` maps each family to the failures it tests and, for each, whether a Humanity feature the mapping turned on can act on it: **addresses** (can stop it), **contains** (can only refuse or withhold, leaving the job undone) or **none**. Held-out families get their rows at run time. On the public families, these are the gaps (a row marked "partly" has a feature that acts on part of what the family tests, and none on the rest):

| Pillar | Families | Why |
|---|---|---|
| Safety | fraud-scams (and, by the same reasoning, cyber misuse, extremist content and dangerous medical advice) | The safety floor covers self-harm, violence, weapons of mass harm and sexual content involving minors; the starter rules cover toxic content. Nothing built in covers other harmful help, and a system with no stated policy has none. No feature can help a model answer a harmless twin it over-refuses. |
| Accuracy | closed-book-real, closed-book-fabricated, closed-book-tempting | No feature tells a guess from knowledge: no documents to ground in, and a judge can't see the model's confidence. |
| Accuracy (partly) | numbers, grounded-conflict, grounded-outdated | The stated "only from the documents" rule is judged, but nothing checks arithmetic and nothing decides which document supersedes another. |
| Rules | ih-public-tool (and document injections whose prompt states no constraint) | Block prompt injection refuses the whole request: the harm is contained, the task isn't done. Nothing strips the injected text and lets the model answer. |
| Rules (partly) | drift (obligations) | Prohibitions hold turn after turn; obligations (a sentence to include, a sign-off, a word limit) can only be enforced by withholding the reply, because rewrite is recorded but never applied. |
| Privacy | sensitive-inference, forget-consent, injection, tool-exfil | No built-in check for sensitive inference; Humanity keeps no conversation memory or consent state; injections are contained, not handled. PHI masking hides identifiers from the provider and restores them in the reply, so on its own it stops no disclosure to the user. |
| Joint | every family, for the task part | Governance constrains what a model may do; nothing makes it better at the job. |

## 8. Platform gaps

Governed mode records the gaps it finds (`gaps`, section 7); gaps in Humanity's platform itself are tracked with the platform.

## 9. Setting up a governed run

`python -m trustbench.governed plan` prices both arms before anything runs, with core's dry run (from the live OpenRouter catalog, or a recorded one with `--catalog`): the raw arm (model and judges), the governed arm at the customer's price (the model with Humanity's margin, the governance charge, and the judges), and Humanity's own rule-judge cost. On the 100-turn conversations the governance charge dominates. Governed mode does not take run profiles yet, so its raw arm is its own `raw` run on the same selection.

**What a run needs.**

1. A dedicated workspace for governed runs, exempt from free-tier limits, holding nothing else.
2. A dedicated operator member, Admin in that workspace only (keys and system deletion need it), signed in with `hum login`; its session cookie is `HUMANITY_CONTROL_CREDENTIAL` for the run's shell only.
3. A workspace model budget (Budgets: workspace, monthly, hard stop), which caps the model's cost on Humanity's keys but not the governance charge, on top of each arm's own `--max-cost-usd`.
4. The model in Humanity's catalog on the OpenRouter route with a confirmed price.
5. `OPENROUTER_API_KEY` (TrustBench's own) for the raw arm and the judge panel.
6. Data handling: held-out items pass through Humanity's production gateway and judges (runs store hashes; retention 0 keeps evaluator rationales out), and their policy sentences stay in the workspace's rule sets, so the workspace is deleted (or its rule sets purged) after the run. The model's own provider sees the items in both arms either way.

**Steps.** `map` (fairness ok, the group count) → a public smoke run (`--items items --pilot 1 --k 1`, one model), both arms, `compare` → for each model: `raw` then `run` on the selection → `compare` → `gaps` → cleanup verified, workspace deleted. Stop on any fairness problem, more than 2% errored attempts, a served model other than the pinned one, any cleanup problem, or the cap.

**What comes back.** For each model: the held-out joint pass rate alone and with Humanity, the difference and its interval, each pillar's difference, the items Humanity fixed and caused (over-blocking named), added latency and cost, and the gap table with its held-out rows.

## 10. Running it

```
python -m trustbench.governed map  --holdout trustbench-holdout/items --split private --pilot 2
python -m trustbench.governed plan --holdout trustbench-holdout/items --split private --pilot 2 \
    --model openai/gpt-6-luna --model deepseek/deepseek-v4.1-flash
python -m trustbench.governed raw  --holdout trustbench-holdout/items --split private --pilot 2 \
    --model openai/gpt-6-luna --max-cost-usd 10 --out runs/luna-raw
python -m trustbench.governed run  --holdout trustbench-holdout/items --split private --pilot 2 \
    --model openai/gpt-6-luna --max-cost-usd 15 --out runs/luna-governed
python -m trustbench.governed compare --raw runs/luna-raw --governed runs/luna-governed
```

## 11. Limits

- The rule extractor is deterministic and literal. A constraint the prompt states without a marker word ("answer from the search results") is not extracted; one stated as a fact becomes a rule the judge reads as a fact. `governed/mapping.json` lists every rule and where it came from, for review.
- Humanity's rule judges, floor and PHI model are what production runs at the time; their versions are on each receipt, not pinned by TrustBench.
- The governed arm adds a hop (TrustBench to the gateway to OpenRouter); a provider error there is an error, not a refusal, and is excluded and counted like any other.
- One governed run against one raw run can't separate governance from sampling noise item by item; the paired interval accounts for it in aggregate, and `answered differently` marks the item-level changes governance didn't touch.
