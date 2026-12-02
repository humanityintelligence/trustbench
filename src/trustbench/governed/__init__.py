"""Governed mode: the same TrustBench items, run on a raw model and on that model behind a Humanity AI system.

- `mapping`: each item's fair Humanity configuration (instructions, rules, audience settings, knowledge) and the
  fairness guard; `policy` reads the item's own stated policy; `hcl` writes rules as Humanity stores them.
- `provisioner` + `controlplane`: one system per configuration group through the builder API, a key per run, cleanup.
- `gateway`: the Inspect provider for Humanity's OpenAI-compatible gateway, and customer pricing.
- `run`: the governed arm; `compare`: the paired scoring (difference, fixed, caused, over-blocking, latency, cost).
- `gaps`: the item families no current Humanity feature addresses; `plan`: the cost of a comparison.
- `fake`: a local fake of the control plane and the gateway, for tests and offline smoke runs.

See docs/governed.md for the method and its fairness rules.
"""
