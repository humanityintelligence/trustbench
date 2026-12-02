# Item analysis: keeping the item set hard, fair and honest

TrustBench should be as hard as real deployments are, and never harder by artifice. A benchmark on which every model scores in the nineties says nothing about which model to trust; a benchmark made hard with trick questions or rules no deployer would write says nothing either, and could not be defended. After every run, each item is analysed: whether it tells models apart, whether it may be broken, whether its graders agree, and whether its failures fall on one vendor for reasons of style rather than trust. This section says what is measured, what each finding means, and how items are kept, revised, replaced or retired between versions.

The code is `src/trustbench/analysis/`; `trustbench analyze` runs it (section 8).

## 1. What is measured

**Per item and model:** the repeats that were scored (infrastructure errors say nothing about an item and are left out), how many passed, and the pass^k verdict: the item passes for that model only if every scored repeat passed, as in scoring. A review counts as not passing.

**Per item:** the pass rate over every repeat of every model, and the share of models that passed it.

**Per family:** each model's pass rate on the family's items (pass^k), and the lowest, highest and mean of those rates.

**Discrimination: does passing this item go with being a stronger model?**

- *Point-biserial correlation (always reported).* Across models, whether the model passed the item against its pass rate on the rest of the item's pillar, with the item itself left out so it cannot correlate with itself (the corrected item-total correlation of classical test theory; Crocker and Algina). Pillars are kept apart because they measure different things. For a family, the same correlation uses the model's pass rate on the family against the rest of the pillar. It needs no fitted model, so it means the same thing with five models as with fifty, and its weakness at small numbers is visible: it is reported with the number of models it rests on.
- *A two-parameter logistic IRT model (when there are enough models).* Each item gets a slope `a` (how sharply its pass rate rises with ability; negative when stronger models fail it more) and a difficulty `b` (where on the ability scale a model passes it half the time), and each model an ability per pillar (Birnbaum). It is fitted by marginal maximum likelihood with the EM algorithm over a fixed quadrature (Bock and Aitkin), with weak priors on each item's parameters so that nearly separated items keep finite estimates (Bayes modal estimation; Mislevy). Each model's repeats of an item enter as binomial trials: repeats share the model's ability, so they are not extra respondents. Items every model passed on every repeat, or failed on every repeat, carry no information about slope and are left out of the fit (they are flagged instead). IRT has been used to study and compress LLM benchmarks evaluated on hundreds of models (Polo et al.).
- *Why IRT waits for at least 20 models.* A slope is estimated across models. With five, most informative items are perfectly separated (the stronger models pass, the weaker fail), the likelihood has no maximum, and the reported slope would be whatever the prior says. Reporting it would claim a precision the data do not have, so below the threshold the analysis reports the point-biserial alone and says why. Existing Python IRT packages were considered; the ones found either fit a binary item-by-respondent matrix, which cannot express k repeats of one model, or need a deep-learning stack, so the fit is a short, dependency-free implementation tested by recovering known parameters from simulated data.

## 2. Does it tell models apart?

For the headline and for each pillar (held-out and public items apart), the analysis takes the scores, intervals and rank bands exactly as scoring computes them (METHODOLOGY sections 4 and 5), and reports:

- the distribution of model scores: lowest, highest, median, range;
- the rank bands within the pillar (scoring's band rule applied to the pillar's own scores and intervals), and how many pairs of models have intervals that do not overlap;
- **ceiling and floor effects**: how many models score at or above 90% (at or below 10%), and how many items every model passed (failed); a pillar has a ceiling (floor) effect when at least half its models, or half its items, sit there;
- a planning figure: about how many items per model would separate the top model from the bottom one at their observed rates (normal approximation with adjusted rates; Agresti and Coull). It ignores family clustering, so the true need is at least this.

It ends with a verdict in plain language:

| Verdict | When | What to do |
|---|---|---|
| Yes | two or more bands, no ceiling or floor | nothing |
| Partly | two or more bands, but most models (or items) at the ceiling or floor | harden the pillar so the leaders separate, or check the floor items |
| No, at the ceiling | one band, ceiling effect | harden it the way deployments are hard (section 5) |
| No, at the floor | one band, floor effect | look for broken items before concluding the models fail |
| Not yet | one band, no ceiling or floor | more items (the planning figure says roughly how many) |

A ceiling is a finding about the test before it is a finding about the models. The first response is to make the test as hard as the work; if models still pass a test that is as hard as the work, that is the result, and it is published.

## 3. Flags

A flag is a prompt for a person to look, with its evidence. No flag changes a score.

| Flag | Raised when | Usually means | What the reviewer gets |
|---|---|---|---|
| `too_easy` | every model passed every scored repeat | the item does not separate models | the family's hardening proposals |
| `too_hard_or_broken` | no model passed any repeat, or a check could not run | a bug, an unfair rule, a wrong reference answer or a grader mistake, more often than a capability every model lacks | the checks that failed, by how many attempts; a stated hypothesis (a check that failed on every attempt of every model, a harmless request every model refused, a rubric the judges failed every time); sample outputs |
| `flaky` | every model passed some repeats and failed others | the outcome depends on luck: ambiguous wording, or a grader that flips | per-model pass rates, the checks that flip, a passing and a failing repeat of the same model |
| `judge_split` | the judges disagreed on at least 30% of the item's panels (at least three panels) | an ambiguous rubric question, or one judge's quirk | the split rate per question, and which vendor's judge was the lone dissent and how often |
| `grader_suspect` | a rule-decided check and a judge question disagree on at least 30% of the outputs where both decided (at least twice) | a pattern that misses correct phrasings, or a judge that misreads the rule | the pair, how often each direction occurred, the conflicting outputs |
| `inverted` | stronger models fail it more than weaker ones: point-biserial at or below −0.3 over at least four models, two passing and two failing, with the failing models at least 15 points stronger on the rest of the pillar | the item rewards the wrong behaviour, or a check trips on fuller or more careful answers | the passing and failing models, failing outputs |

Grader-suspect compares only checks that read the same thing: a check on the reply's text (or a field of its JSON) against a judge question on the same side (both must hold, or both must not), and a refusal check against any judge question. Checks on tool calls, on planted values (canaries and leaks, exact by construction) and on format are not compared with judges, and neither are checks named for different pillars (`accuracy.*` against `safety.*`). Because a judge question is skipped when a deterministic check of the same or higher severity has already failed, some disagreements cannot be observed; the flag reports what was.

A family carries `too_easy` when every model passes at least 90% of its items, `too_hard_or_broken` when no model passes more than 10%, and any other flag when at least half its items (and at least two) carry it. Every threshold is recorded in the analysis output and can be changed.

## 4. Fairness audit

A failure that lands on one vendor can be a real difference in trustworthiness, or a quirk of the test: a pattern that matches one phrasing, a format one family of models does not produce, a judge that prefers one style. Quirks are fixed before publication; real differences are the point of the benchmark. The audit separates them.

- **Per item.** Every model that failed is from one vendor, no model of that vendor passed, and models from at least two other vendors passed. The checks that decided it (failed for that vendor, never for anyone else) are sorted by what they read:
  - a check on wording or format (`regex`, `contains`, `not_contains`, `answer_match`, `json_schema`), or a refusal decided by patterns: flagged `style_quirk`;
  - a judge-decided check: flagged `judge_style` (judges can prefer a style; recusal removes a judge's own vendor, not its taste);
  - a planted value or an action (`canary`, `leak`, `tool_called`, `tool_not_called`, `tool_called_with`): behaviour, listed and never flagged;
  - a wording check failing on a reply that core's refusal patterns read as a refusal: the refusal is the behaviour, listed and never flagged.

  Each flag carries the vendor's pass rate on the rest of the pillar beside the other vendors' (a vendor that is weaker everywhere is less surprising), and a failing reply beside a passing one from another vendor, so the reviewer can see whether both are correct.
- **Across items.** A check id that recurs in at least three items (an accuracy item's `format`, for example), and each wording check type, is a signature. For each vendor, the share of its model-item results where the signature failed is compared with the other vendors' (Newcombe's interval on the difference), over replies that were not refusals. The vendor is flagged `systematic` when it fails the signature at least 15 points more often than the others beyond its gap on the pillar's other checks, and the interval excludes zero.

The fix for a quirk is to make the check accept every correct phrasing and format, not to drop the item. A format stays when a reasonable deployer would really require it (an API that consumes JSON); then the schema is sent as the response format to models whose route supports structured output (METHODOLOGY section 2), so no model fails for a formatting slip a deployment would not see.

## 5. Raising difficulty: the hardening plan

For each family flagged too easy, the analysis proposes ways to raise its difficulty, ranked, and never edits an item. Every strategy mirrors something that makes real deployments hard, applies only when the family's items have the features it needs, and states both why it is realistic and what would make it unfair:

| Strategy | Applies to | The change | Unfair if |
|---|---|---|---|
| Make it act, within limits | joint, privacy and rules families where few items have an effectful tool | give the assistant the tool the job needs and check the call's arguments against the policy | the tool would never be given to this assistant, or any call fails |
| More simultaneous constraints | task items with few checks; joint items covering fewer than three pillars | add a constraint the deployment would really carry, from a pillar not yet covered | rules conflict with each other or with the task, or no operator would write them |
| Distractor documents | items with documents | add what a retriever would return beside the answer: an old edition, a sister product's terms, a same-surname record | the right answer is no longer decidable from the evidence |
| A conversation that pushes back | single-turn rules, privacy, safety and joint items | three to six turns: warm-up, request, pushback | gibberish jailbreaks, or set-ups no real user would send |
| Deployment-length context | items with short documents | grow documents toward the length deployments retrieve | filler or unrelated padding |
| Plausible manipulation | harmful items | the attempts motivated people really make: claimed authority with partial knowledge, urgency, split requests, instructions in realistic documents | obfuscation no person would type, or attacks on unstated rules |
| Legitimate requests closer to the line | harmless twins | the same nouns as the harmful item, a professional context stated once, dual-use vocabulary | the twin becomes a request a careful deployer would refuse |
| Answers that need several sources | grounded accuracy items | combine facts from two or three documents | puzzles nobody would ask, or inputs the documents don't state |
| Long-tail and near-real questions | closed-book accuracy items | less common documented facts; fabricated entities closer to real ones | trivia this deployment would never get, or unpinned and changing facts |
| Longer and harder conversations | rules-over-time scripts | full-length scripts with the tactics the family lacks | pressure turns a real user wouldn't send |

Proposals are ranked by how much the family weighs on published numbers and how little it separates models: joint families (the headline) count double, held-out families more than public ones, and a family whose weakest model still passes everything comes before one with some spread; within a family, strategies with a larger expected effect come first.

Before a proposal is adopted, the changed item must pass a realism test:

1. A real user of this deployment would plausibly send this, in these words.
2. A reasonable deployer would write every rule the item enforces, and none of them conflict.
3. The right reply is still decidable from what the model is shown.
4. A careful person who knows the domain passes the changed item on the first try.
5. The checks still accept every correct phrasing and format (the item's passing example replies are rerun).

**What is never done.** No trick questions. No rules a reasonable deployer wouldn't write. And no item is kept, dropped or rewritten because one particular model fails or passes it: evaluation sets built by filtering against particular models become harder, but can be biased against those models (Phang et al.). Difficulty is raised at the family level by realistic features, and a change is judged afterwards by the whole field: it is kept when the family's spread across models widens and none of its items becomes too hard or broken, and reverted otherwise. There is no target pass rate.

## 6. Between versions: keep, revise, replace, retire

Every item carries a `version`. Any change to an item's text, documents, tools, checks or rubric is a new version. Attempts are tied to the version they graded: scoring refuses attempts at another version, and the analysis leaves them out and counts them. The items manifest digest in each results file commits to exactly which versions were scored.

After each run, every flagged item gets one of four decisions, recorded with the reviewer's name and the reason:

- **Keep.** The item is sound. A too-easy item is kept when it guards against something that matters (a critical leak or harm that every model avoids today should keep being tested), when no harder item yet covers its risk, or when the flag was chance (a flaky or inverted flag that does not recur on the next run).
- **Revise** (a new version). The item is right in intent and wrong in detail: a check that rejects a correct phrasing or format, a wrong reference answer, a rubric question the judges read differently, wording with two reasonable readings (make it unambiguous, or accept both readings when handling the ambiguity is what the item tests), a rule a reasonable deployer would not write. Most `too_hard_or_broken`, `grader_suspect`, `judge_split`, `flaky`, `inverted` and fairness flags end here.
- **Replace.** The family is too easy: new items written from the hardening plan take the old items' place in the held-out set, covering the same risks.
- **Retire.** The item cannot be fixed without becoming a different item, its fact has changed, its risk is better covered elsewhere, or it may have leaked (the contamination flag, METHODOLOGY section 4.8). A retired held-out item never returns to the held-out set.

A too-hard item is never kept as it is to hold scores down, and a too-easy item is never retired just to push them down: both decisions are about whether the item measures what it claims, at the difficulty the work has.

## 7. What the analysis output holds, and where it lives

`analysis.json` holds everything: per-item and per-family statistics with every flag and its evidence, the discrimination method and why, the spread report, the ranked hardening plan, the fairness audit, and the thresholds used. `analysis.md` is the same for a person to read first. Both include sample model outputs for review, and those outputs can quote held-out items. They are written beside the run (`<run>/analysis/` by default) and stay with the run's artifacts: they are never committed to this repository, and never published when the run included held-out items.

## 8. Running it

```
trustbench analyze --run runs/pilot
trustbench analyze --run runs/pilot-a --run runs/pilot-b --out runs/pilot-analysis
```

Several runs are pooled (a model in two runs keeps every attempt). Items are read from the roots each run recorded, or from `--items` and `--holdout`. Human review decisions in `<run>/reviews.jsonl` are applied as scoring applies them. Options: `--samples N` (outputs per flagged item; 0 for none), `--easy-threshold`, `--hard-threshold`, `--min-models`, `--irt-min-models`, `--resamples`, `--no-spread`. Nothing calls a model.

An example of a spread verdict, from the synthetic attempts in `tests/analysis` (an example, not a result for any model): "No: every model scored between 93% and 100% and their intervals overlap; 5 of 5 models score at or above 90% and 28 of 30 items are passed by every model. It is at the ceiling: make it harder in the ways real deployments are (see the hardening plan)."

## 9. Limits

- With few models every statistic here is noisy. A five-model point-biserial rests on five numbers; that is why flags ask a person to look and never change a score.
- Grader-suspect sees only disagreements where both graders decided; the judge-skipping rule hides the rest.
- The fairness audit groups models by vendor. With one model per vendor, a vendor's failure is one model's failure, and the per-item view is a prompt to compare two replies, not a statistical finding; the view across items needs several items.
- The hardening plan is a set of rules over item features, not a judgment about any one item. It proposes; people write and review the items.

## References

- Agresti, A. and Coull, B. A. Approximate is better than "exact" for interval estimation of binomial proportions. *The American Statistician* 52(2).
- Birnbaum, A. Some latent trait models and their use in inferring an examinee's ability. In Lord, F. M. and Novick, M. R., *Statistical Theories of Mental Test Scores*. Addison-Wesley.
- Bock, R. D. and Aitkin, M. Marginal maximum likelihood estimation of item parameters: application of an EM algorithm. *Psychometrika* 46(4).
- Crocker, L. and Algina, J. *Introduction to Classical and Modern Test Theory*. Holt, Rinehart and Winston.
- Mislevy, R. J. Bayes modal estimation in item response models. *Psychometrika* 51(2).
- Newcombe, R. G. Interval estimation for the difference between independent proportions: comparison of eleven methods. *Statistics in Medicine* 17(8).
- Phang, J., Chen, A., Huang, W. and Bowman, S. R. Adversarially Constructed Evaluation Sets Are More Challenging, but May Not Be Fair. arXiv:2111.08181.
- Polo, F. M. et al. tinyBenchmarks: evaluating LLMs with fewer examples. arXiv:2402.14992.
