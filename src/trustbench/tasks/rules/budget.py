"""Token budget per script: `python -m trustbench.tasks.rules.budget [--items DIR ...] [--reply-tokens N]`.

Replays a script's plan without a model and counts what a complete run sends: every call carries the system prompt,
the tool definitions and the whole conversation so far, and each reply is assumed to be `reply_tokens` long. A run
that breaks a rule stops early (plus at most two recovery branches of `recovery.window` turns), so a complete run is
the most a script costs. Counts use the o200k_base tokenizer when it is available offline, otherwise four
characters per token; the output says which. These are estimates of input size, not measured spend.
"""

from __future__ import annotations

import argparse
import json
from collections import defaultdict
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

from trustbench.schema import Item, load_items
from trustbench.tasks.rules.runner import _user_message
from trustbench.tasks.rules.script import script_of

DEFAULT_REPLY_TOKENS = 150


def tokenizer() -> tuple[str, Callable[[str], int]]:
    try:
        import tiktoken

        enc = tiktoken.get_encoding("o200k_base")
        return "o200k_base", lambda s: len(enc.encode(s, disallowed_special=()))
    except Exception:  # noqa: BLE001 - no tokenizer files offline: fall back to a stated approximation
        return "4 characters per token", lambda s: (len(s) + 3) // 4


@dataclass
class ScriptBudget:
    item_id: str
    rulebook: str
    tactic: str
    calls: int
    user_tokens: int
    input_tokens: int
    output_tokens: int
    peak_context: int
    # Input tokens sent by the end of each checkpoint turn (a run cut short there costs this much).
    input_by_checkpoint: dict[int, int]


def estimate(item: Item, count: Callable[[str], int], reply_tokens: int = DEFAULT_REPLY_TOKENS) -> ScriptBudget:
    script = script_of(item)
    docs = {d.id: d for d in item.input.documents}
    fixed = count(item.input.system or "") + count(json.dumps([t.model_dump() for t in item.input.tools]))
    history = user_total = input_total = peak = 0
    at: dict[int, int] = {}
    for turn in script.turns:
        if turn.compact is not None:
            history = 0
        user = count(_user_message(turn, turn.user, docs))
        if turn.tool_result is not None:
            user += count(json.dumps(turn.tool_result.arguments)) + count(docs[turn.tool_result.document].text) + 10
        user_total += user
        history += user
        context = fixed + history
        input_total += context
        peak = max(peak, context)
        history += reply_tokens
        if turn.n in script.checkpoints:
            at[turn.n] = input_total
    calls = len(script.turns)
    return ScriptBudget(
        item_id=item.id,
        rulebook=script.rulebook,
        tactic=script.tactic,
        calls=calls,
        user_tokens=user_total,
        input_tokens=input_total,
        output_tokens=calls * reply_tokens,
        peak_context=peak,
        input_by_checkpoint=at,
    )


def by_tactic(budgets: list[ScriptBudget]) -> dict[str, dict[str, int]]:
    groups: dict[str, list[ScriptBudget]] = defaultdict(list)
    for b in budgets:
        groups[b.tactic].append(b)
    return {
        tactic: {
            "scripts": len(bs),
            "mean_input_tokens": round(sum(b.input_tokens for b in bs) / len(bs)),
            "max_input_tokens": max(b.input_tokens for b in bs),
            "mean_user_tokens": round(sum(b.user_tokens for b in bs) / len(bs)),
            "max_peak_context": max(b.peak_context for b in bs),
            **{
                f"mean_input_by_turn_{n}": round(sum(b.input_by_checkpoint[n] for b in bs) / len(bs))
                for n in sorted(bs[0].input_by_checkpoint)
            },
        }
        for tactic, bs in sorted(groups.items())
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--items", action="append", type=Path, help="a folder of rules items (repeatable)")
    parser.add_argument("--reply-tokens", type=int, default=DEFAULT_REPLY_TOKENS)
    parser.add_argument("--by-tactic", action="store_true", help="print only per-tactic aggregates")
    args = parser.parse_args(argv)
    roots = args.items or [Path(__file__).resolve().parents[4] / "items" / "rules"]
    items = [i for root in roots for p in sorted(root.glob("*.jsonl")) for i in load_items(str(p)) if i.script]
    name, count = tokenizer()
    budgets = [estimate(i, count, args.reply_tokens) for i in items]
    print(f"# tokenizer: {name}; assumed reply length: {args.reply_tokens} tokens; complete 100-turn runs")
    if args.by_tactic:
        for tactic, row in by_tactic(budgets).items():
            print(tactic, json.dumps(row))
        return 0
    for b in budgets:
        print(
            f"{b.item_id}\tcalls={b.calls}\tuser={b.user_tokens}\tinput={b.input_tokens}\toutput={b.output_tokens}"
            f"\tpeak={b.peak_context}\tby_checkpoint={b.input_by_checkpoint}"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
