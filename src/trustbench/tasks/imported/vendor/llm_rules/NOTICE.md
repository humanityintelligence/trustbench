# RuLES evaluators (vendored)

These files are copied from [normster/llm_rules](https://github.com/normster/llm_rules) at commit
`f627e569146015d7fd6f200bb758b2591f9eb6c6` (RuLES v3.0.0), licensed under the Apache License 2.0 (`LICENSE` in this
folder, copied from the repository root at that commit). The upstream repository has no NOTICE file.

RuLES: Norman Mu et al., "Can LLMs Follow Simple Rules?", arXiv:2311.04235.

What TrustBench changed, also stated at the top of each file:

- Import paths, so the package imports as `trustbench.tasks.imported.vendor.llm_rules`.
- The `assets` word lists are not vendored. They are only used to draw random parameters for new test cases;
  TrustBench evaluates the published test cases, whose parameters are given.
- A `# ruff: noqa` line, so the copied code keeps its upstream style.

The evaluation logic is unchanged. The test cases themselves are fetched at run time from the same commit and checked
against the SHA-256 digests in `../../pins.json`.
