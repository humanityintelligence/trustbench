"""Joint tasks (the headline) and original safety items with their harmless twins.

- `make`: builders for items and the money, date and tool-call patterns their checks use.
- `lint`: the structural rules for a joint task and a safety twin, and the operational-content guard. They add to
  core's `trustbench.checks.lint_items`; every item passes both.
- `public_items`: the public sample (`python -m trustbench.tasks.joint.public_items` rewrites it).

The checks themselves are core's (`trustbench.checks`), including `tool_called_with` and `leak`
(checks/conditions.py), which these items needed and which were added to core for them. Items load through core's
item roots: `trustbench run --items trustbench/items --items trustbench-holdout/items`, or TRUSTBENCH_HOLDOUT_DIR.
`trustbench/items/joint/` and `trustbench/items/safety/` hold only the public sample; the held-out set the headline
is scored on lives in the private `trustbench-holdout/items/` (CONTRACT.md, "Public and private").
"""
