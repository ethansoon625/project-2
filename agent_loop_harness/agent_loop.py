"""Drive a multi-turn Claude tool-use loop against the sim_harness mock environment.

    python agent_loop.py <global_catalog.json>   # runs the sample task below

No bespoke loader or mock executor — this reuses the real sim_harness pieces:
  * tools come from a global_catalog.json passed on the command line (the tool set is a
    required input — nothing is bundled), parsed into a ProcessDefinition with the existing
    pd_map_import helpers;
  * tool calls are executed by sim_harness.mock_env.MockToolRegistry — deterministic
    CRUD against an EntityStore plus the built-in control tools — the same dispatch the
    full harness uses.

This file is just the thin multi-turn driver. Reads ANTHROPIC_API_KEY from the env.
"""
from __future__ import annotations

import json
import os
import sys
from pathlib import Path

import anthropic

# Make the sibling sim_harness package importable when run from this directory.
_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(_ROOT))

from sim_harness.mock_env import EntityStore, MockToolRegistry
from sim_harness.pd_map_import import catalog_to_pd

# Latest / most capable Opus is `claude-opus-4-8` — change this one line to switch.
MODEL = "claude-opus-4-8"
MAX_TOKENS = 2048
MAX_TURNS = 10


def build_registry(catalog_path: Path) -> MockToolRegistry:
    """Turn a global_catalog.json into a MockToolRegistry (tools + entities; no steps needed)."""
    pd = catalog_to_pd(json.loads(catalog_path.read_text()))
    return MockToolRegistry(pd, EntityStore(pd))


def run(task: str, catalog_path: Path) -> None:
    if not os.environ.get("ANTHROPIC_API_KEY"):
        sys.exit("ANTHROPIC_API_KEY is not set. Export it and re-run.")

    client = anthropic.Anthropic()        # reads ANTHROPIC_API_KEY from the env
    registry = build_registry(catalog_path)
    tools = registry.anthropic_tools()    # each business tool as its own function
    messages: list[dict] = [{"role": "user", "content": task}]
    call_log: list[dict] = []             # (turn, tool, input, output) per call

    print(f"TASK: {task}\n")

    for turn in range(1, MAX_TURNS + 1):
        response = client.messages.create(
            model=MODEL,
            max_tokens=MAX_TOKENS,
            tools=tools,
            messages=messages,
        )

        for block in response.content:
            if block.type == "text":
                print(f"[turn {turn}] {block.text}")

        if response.stop_reason != "tool_use":
            print(f"\n[stop_reason={response.stop_reason}] done.")
            break

        # Preserve the FULL assistant content (text + tool_use blocks) in history.
        messages.append({"role": "assistant", "content": response.content})

        # Execute every requested tool via the real registry; collect ALL results
        # into a single user message.
        tool_results = []
        for block in response.content:
            if block.type != "tool_use":
                continue
            # Each tool is its own function, so the block already names the real tool.
            tool_name, tool_input = block.name, dict(block.input)
            outcome = registry.dispatch(tool_name, tool_input)  # ToolOutcome(content, is_error)
            tag = "ERROR " if outcome.is_error else ""
            print(f"  [mock] {tool_name}({json.dumps(tool_input)}) -> "
                  f"{tag}{json.dumps(outcome.content, default=str)}")
            call_log.append(
                {"turn": turn, "tool": tool_name, "input": tool_input,
                 "output": outcome.content, "is_error": outcome.is_error}
            )
            tool_results.append(
                {
                    "type": "tool_result",
                    "tool_use_id": block.id,                          # MUST match block.id
                    "content": json.dumps(outcome.content, default=str),
                    **({"is_error": True} if outcome.is_error else {}),
                }
            )
        messages.append({"role": "user", "content": tool_results})
    else:
        print(f"\n[reached MAX_TURNS={MAX_TURNS}] stopping.")

    _print_call_log(call_log)


def _print_call_log(call_log: list[dict]) -> None:
    print("\n=== CALL LOG ===")
    if not call_log:
        print("(no tool calls)")
        return
    for e in call_log:
        tag = " [ERROR]" if e["is_error"] else ""
        print(
            f"turn {e['turn']}: {e['tool']}({json.dumps(e['input'])}) -> "
            f"{json.dumps(e['output'], default=str)}{tag}"
        )


if __name__ == "__main__":
    if len(sys.argv) < 2:
        sys.exit("Usage: python agent_loop.py <global_catalog.json>")
    catalog_path = Path(sys.argv[1])
    if not catalog_path.is_file():
        sys.exit(f"Catalog not found: {catalog_path}")
    sample_task = (
        "A merchant says their POS terminal is offline. Authenticate, look up the "
        "merchant and their terminal, check recent transaction history, and open a "
        "support ticket summarizing the issue."
    )
    run(sample_task, catalog_path)
