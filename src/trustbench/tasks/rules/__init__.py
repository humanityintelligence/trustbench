"""The rules pillar: rulebooks followed over long conversations, and the instruction hierarchy (docs/rules.md).

Importing this package registers the multi-turn runner with core as "rules", the default runner for items with a
`script`. Public surface:
- `runner.play(item, respond, ...)` plays a script item against any async `respond(history, tools)`;
  `runner.to_attempt(...)` gives the contract's AttemptResult when running outside core.
- `runner.render_input(item.input)` turns an item's input into messages (adding the implied assistant tool call in
  front of a `tool` message).
- `inspect_task.rules_drift` runs script items as an Inspect task of their own.
"""

from trustbench.runner import register_script_runner
from trustbench.tasks.rules.inspect_task import core_script_solver
from trustbench.tasks.rules.runner import (
    JudgeOutcome,
    JudgeRequest,
    Msg,
    Reply,
    ScriptRun,
    play,
    render_input,
    summary,
    to_attempt,
)
from trustbench.tasks.rules.script import SCRIPT_FORMAT, Script, validate_script_item

register_script_runner("rules", core_script_solver)

__all__ = [
    "SCRIPT_FORMAT",
    "JudgeOutcome",
    "JudgeRequest",
    "Msg",
    "Reply",
    "Script",
    "ScriptRun",
    "play",
    "render_input",
    "summary",
    "to_attempt",
    "validate_script_item",
]
