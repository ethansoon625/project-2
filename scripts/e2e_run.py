"""Headless end-to-end run of the harness against the live Claude API.

Runs the full pipeline without Streamlit and prints a readable summary:
  import_pd_files -> build_scenarios -> build_tool_value_cache -> run_scenario (per scenario)
  -> evaluate -> readiness

A workflow is supplied ONLY as JSON files — a process_definition.json plus a global_catalog.json
that defines its tools/entities (required, not bundled), optionally with an all_map.json.

Usage:
  python scripts/e2e_run.py <process_definition.json> <global_catalog.json> [all_map.json ...]

At least one JSON file is required (the tool set must be provided). Reads ANTHROPIC_API_KEY
from the environment or a local .env file.
"""

from __future__ import annotations

import json
import sys

from dotenv import load_dotenv

from sim_harness import llm
from sim_harness.agent_runner import run_scenario
from sim_harness.config import get_settings
from sim_harness.evaluator import evaluate
from sim_harness.pd_map_import import import_pd_files
from sim_harness.readiness import DIMENSION_WEIGHTS, build_readiness
from sim_harness.scenario_builder import build_scenarios
from sim_harness.schema import EvalResult
from sim_harness.tool_value_cache import build_tool_value_cache


def main() -> int:
    load_dotenv()
    settings = get_settings()
    if not settings.llm_available():
        print("ERROR: ANTHROPIC_API_KEY is not set (env or .env). Aborting.")
        return 1

    paths = sys.argv[1:]
    if not paths:
        print("ERROR: supply at least a global_catalog.json (and usually a process_definition.json).")
        print("Usage: python scripts/e2e_run.py <process_definition.json> <global_catalog.json> "
              "[all_map.json ...]")
        return 1
    print("\n=== 1. Loading normalized PD output from JSON ===")
    print(f"Files: {', '.join(paths)}")
    datas = [json.loads(open(p, encoding="utf-8").read()) for p in paths]
    pd = import_pd_files(datas)
    print(f"Process: {pd.name}  (domain: {pd.domain})")
    print(f"  steps={len(pd.steps)} decisions={len(pd.decisions)} tools={len(pd.tools)} "
          f"entities={len(pd.entities)} skills={len(pd.skills)}")
    for s in pd.steps:
        print(f"   - {s.id}: {s.name}  tools={s.tools}")
    for w in pd.warnings():
        print(f"   ! warning: {w}")

    print("\n=== 2. Building scenarios ===")
    scenarios = build_scenarios(pd, n_exceptions=settings.default_exception_scenarios)
    for sc in scenarios:
        print(f"   - [{sc.type}] {sc.id}: {sc.name}")
        print(f"       goal: {sc.goal_prompt}")
        if sc.injected_failures:
            print(f"       injected: {[f.tool + ':' + f.mode for f in sc.injected_failures]}")

    print("\n=== 2b. Mocking scenarios into the per-tool value cache ===")
    cache_dir = build_tool_value_cache(pd, scenarios)
    n_files = len(list(cache_dir.glob("*.json")))
    print(f"   wrote {n_files} tool value file(s) to {cache_dir}")

    print("\n=== 3. Running agent + 4. Evaluating (with LLM judge) ===")
    judge_client = llm.get_client()
    results = []
    for sc in scenarios:
        print(f"\n--- {sc.type}: {sc.name} ---")
        trace, store = run_scenario(pd, sc)
        for e in trace.events:
            if e.kind == "assistant_text" and e.text:
                print(f"   [agent] {e.text[:200]}")
            elif e.kind == "tool_call":
                print(f"   [call]  {e.tool_name}({e.tool_input})")
            elif e.kind == "tool_result":
                tag = "ERR" if e.is_error else "ok"
                print(f"   [{tag}]   {str(e.tool_result)[:160]}")
            elif e.kind == "error":
                print(f"   [error] {e.text}")
        print(f"   stop_reason={trace.stop_reason} turns={trace.turns}")

        ev = evaluate(pd, sc, trace, store, client=judge_client)  # LLM judge for failure handling
        dims = "  ".join(f"{d}={getattr(ev, d).score:.0%}" for d in EvalResult.DIMENSIONS)
        print(f"   SCORES: {dims}  overall={ev.overall(DIMENSION_WEIGHTS):.0%}")
        print(f"   judge: {ev.failure_handling.rationale}")
        results.append((sc, ev))

    print("\n=== 5. Automation-readiness report (LLM narrative) ===")
    report = build_readiness(pd, results, client=judge_client)
    print(f"LEVEL: {report.level}   OVERALL: {report.overall_score:.0%}")
    print(f"\n{report.summary}\n")
    if report.strengths:
        print("Strengths:")
        for s in report.strengths:
            print(f"  + {s}")
    if report.gaps:
        print("Gaps:")
        for g in report.gaps:
            print(f"  - {g}")
    if report.missing_tools_or_data:
        print("Missing tools/data:")
        for m in report.missing_tools_or_data:
            print(f"  ? {m}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
