"""Run one scenario with the real Anthropic client and print a full tool-call trace.

Usage:
    python scripts/inspect_run.py
    python scripts/inspect_run.py --pd tests/fixtures/refund_pd.json --scenario 0
    python scripts/inspect_run.py --n-exceptions 0   # happy path only, no LLM scenarios
"""

import argparse
import json
import sys
from pathlib import Path

# Make sure the project root is on the path regardless of where the script is invoked.
sys.path.insert(0, str(Path(__file__).parent.parent))

from dotenv import load_dotenv

from sim_harness import llm
from sim_harness.agent_runner import run_scenario
from sim_harness.scenario_builder import build_scenarios
from sim_harness.schema import ProcessDefinition

load_dotenv()

parser = argparse.ArgumentParser(description="Run one scenario and print a detailed tool-call trace.")
parser.add_argument("--pd", default="tests/fixtures/refund_pd.json",
                    help="Path to a ProcessDefinition JSON file (default: refund fixture)")
parser.add_argument("--scenario", type=int, default=0,
                    help="Index of the scenario to run (default: 0 = happy path)")
parser.add_argument("--n-exceptions", type=int, default=1,
                    help="Number of exception scenarios to generate (default: 1)")
args = parser.parse_args()

pd_path = Path(args.pd)
if not pd_path.exists():
    print(f"Error: PD file not found: {pd_path}", file=sys.stderr)
    sys.exit(1)

pd = ProcessDefinition.model_validate(json.loads(pd_path.read_text()))
client = llm.get_client()

print(f"\nProcess: {pd.name} ({pd.domain})")
print(f"Building scenarios (n_exceptions={args.n_exceptions})...")
scenarios = build_scenarios(pd, n_exceptions=args.n_exceptions, client=client)

if args.scenario >= len(scenarios):
    print(f"Error: only {len(scenarios)} scenario(s) available (index {args.scenario} requested).",
          file=sys.stderr)
    sys.exit(1)

sc = scenarios[args.scenario]
print(f"\nScenario [{args.scenario}]: {sc.name} ({sc.type})")
print(f"Goal: {sc.goal_prompt}")
if sc.injected_failures:
    for f in sc.injected_failures:
        print(f"  Injected failure: {f.tool} → {f.mode}: {f.message}")
print()
print("=" * 70)


def on_event(ev) -> None:
    if ev.kind == "assistant_text" and ev.text:
        # Truncate long reasoning to keep output readable
        text = ev.text.replace("\n", " ")
        print(f"[Agent ] {text[:200]}{'...' if len(text) > 200 else ''}")
    elif ev.kind == "tool_call":
        args_str = json.dumps(ev.tool_input or {})
        print(f"[Call  ] {ev.tool_name}  {args_str}")
    elif ev.kind == "tool_result":
        flag = " ERROR" if ev.is_error else ""
        result_str = json.dumps(ev.tool_result, default=str)
        print(f"[Result{flag}] {ev.tool_name}  {result_str}")
    elif ev.kind == "stop":
        print(f"[Stop  ] {ev.text}")
    elif ev.kind == "error":
        print(f"[Error ] {ev.text}")


trace, store = run_scenario(pd, sc, client=client, on_event=on_event)

print("=" * 70)
print(f"\nSummary")
print(f"  Turns:        {trace.turns}")
print(f"  Stop reason:  {trace.stop_reason or 'unknown'}")
print(f"  Tools called: {trace.called_tool_names()}")
if trace.error:
    print(f"  Run error:    {trace.error}")
if trace.final_text:
    print(f"  Final text:   {trace.final_text[:300]}{'...' if len(trace.final_text) > 300 else ''}")
