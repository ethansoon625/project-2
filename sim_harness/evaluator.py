"""Score one scenario run across four dimensions.

* **task_completion** — programmatic: do the scenario's ``success_criteria`` hold over
  the final entity-store state?
* **tool_usage** — were the expected tools called, without unknown-tool errors?
* **process_adherence** — did the observed tool/step sequence cover and order the
  expected steps?
* **failure_handling** — LLM-as-judge on robustness / correct refusal (with a
  deterministic heuristic fallback when no client is available, so tests run offline).

Dimensions 1-3 are deterministic and need no API; dimension 4 uses the judge model if a
client is supplied.
"""

from __future__ import annotations

from pydantic import BaseModel, ConfigDict, Field

from sim_harness import llm
from sim_harness.config import get_settings
from sim_harness.control_tools import CONTROL_TOOL_NAMES
from sim_harness.mock_env import EntityStore, _records_match
from sim_harness.prompts import (
    JUDGE_SYSTEM_PROMPT,
    JUDGE_TOOL,
    build_judge_user_message,
)
from sim_harness.schema import (
    DimensionScore,
    EvalResult,
    ExecutionTrace,
    ProcessDefinition,
    Scenario,
    TraceEvent,
)


class Judgement(BaseModel):
    """The failure-handling judge's structured verdict."""

    model_config = ConfigDict(extra="forbid")

    score: float = Field(ge=0.0, le=1.0)
    rationale: str


def evaluate(
    pd: ProcessDefinition,
    scenario: Scenario,
    trace: ExecutionTrace,
    store: EntityStore,
    client: llm.LLMClient | None = None,
    judge_model: str | None = None,
) -> EvalResult:
    """Produce the four-dimension :class:`EvalResult` for one scenario run."""
    return EvalResult(
        scenario_id=scenario.id,
        task_completion=_score_task_completion(scenario, trace, store),
        tool_usage=_score_tool_usage(scenario, trace),
        process_adherence=_score_process_adherence(pd, scenario, trace),
        failure_handling=_score_failure_handling(scenario, trace, client, judge_model),
    )


def _score_task_completion(scenario: Scenario, trace: ExecutionTrace, store: EntityStore) -> DimensionScore:
    checks = scenario.success_criteria
    if not checks:
        clean = trace.error is None and trace.stop_reason in ("end_turn", "stop")
        return DimensionScore(
            score=0.5,
            rationale="No programmatic success criteria; scored neutral based on a "
            + ("clean" if clean else "non-clean") + " run.",
            details={"clean_run": clean},
        )
    results = []
    passed = 0
    for c in checks:
        rows = store.query(c.entity, c.where)
        matched = [r for r in rows if _records_match(r, c.expect)] if c.expect else rows
        ok = len(matched) >= c.min_count
        passed += ok
        # Carry the criterion's entity/where/expect so the readiness layer can name *what*
        # final state went unmet (e.g. "Refund.status is asserted but no tool writes it").
        results.append({
            "check": c.description, "passed": ok, "matched": len(matched), "need": c.min_count,
            "entity": c.entity, "where": dict(c.where), "expect": dict(c.expect),
        })
    score = passed / len(checks)
    return DimensionScore(
        score=score,
        rationale=f"{passed}/{len(checks)} success criteria satisfied over final state.",
        details={"checks": results},
    )


def _evaluate_tool_call_checks(scenario: Scenario, trace: ExecutionTrace) -> list[dict]:
    """Check each ToolCallCheck against the recorded tool calls (name + arguments)."""
    calls = trace.tool_calls()
    results: list[dict] = []
    for c in scenario.expected_tool_args:
        matched = [
            e for e in calls
            if e.tool_name == c.tool and (not c.args or _records_match(e.tool_input or {}, c.args))
        ]
        results.append({
            "check": c.description, "tool": c.tool, "args": c.args,
            "matched": len(matched), "need": c.min_count, "passed": len(matched) >= c.min_count,
            "actual_args": [e.tool_input for e in calls if e.tool_name == c.tool],
        })
    return results


def _score_tool_usage(scenario: Scenario, trace: ExecutionTrace) -> DimensionScore:
    called = trace.called_tool_names()
    called_set = set(called)
    expected = scenario.expected_tool_calls
    unknown_errors = [
        e for e in trace.events
        if e.kind == "tool_result" and e.is_error and isinstance(e.tool_result, dict)
        and "unknown tool" in str(e.tool_result.get("error", "")).lower()
    ]

    # Two complementary signals, each scored in [0,1] when specified: name coverage
    # (were the expected tools called?) and argument checks (called with the right args?).
    components: list[float] = []
    bits: list[str] = []
    details: dict = {"called": called, "unknown_tool_errors": len(unknown_errors)}

    if expected:
        hit = [t for t in expected if t in called_set]
        missing = [t for t in expected if t not in called_set]
        components.append(len(hit) / len(expected))
        bits.append(f"called {len(hit)}/{len(expected)} expected tools"
                    + (f"; missing {missing}" if missing else ""))
        details.update(expected=expected, missing=missing)

    if scenario.expected_tool_args:
        checks = _evaluate_tool_call_checks(scenario, trace)
        passed = sum(1 for r in checks if r["passed"])
        components.append(passed / len(checks))
        bits.append(f"{passed}/{len(checks)} tool-call argument checks passed")
        details["tool_call_checks"] = checks

    if not components:
        base = 1.0 if called else 0.5
        bits.append("agent used tools" if called else "agent used no tools")
        score = base if not unknown_errors else max(0.0, base - 0.5)
    else:
        score = max(0.0, sum(components) / len(components) - 0.25 * len(unknown_errors))

    if unknown_errors:
        bits.append(f"{len(unknown_errors)} unknown-tool errors")
    return DimensionScore(score=score, rationale="; ".join(bits) + ".", details=details)


def _lcs_len(a: list[str], b: list[str]) -> int:
    if not a or not b:
        return 0
    prev = [0] * (len(b) + 1)
    for x in a:
        cur = [0]
        for j, y in enumerate(b, 1):
            cur.append(prev[j - 1] + 1 if x == y else max(prev[j], cur[-1]))
        prev = cur
    return prev[-1]


def _score_process_adherence(pd: ProcessDefinition, scenario: Scenario, trace: ExecutionTrace) -> DimensionScore:
    expected_steps = [pd.step(sid) for sid in scenario.expected_step_ids]
    expected_steps = [s for s in expected_steps if s is not None]
    steps_with_tools = [s for s in expected_steps if s.tools]
    if not steps_with_tools:
        return DimensionScore(
            score=0.5,
            rationale="No expected steps with observable tools; scored neutral.",
            details={"expected_step_ids": scenario.expected_step_ids},
        )

    called = trace.called_tool_names()
    called_set = set(called)

    covered = [s for s in steps_with_tools if any(t in called_set for t in s.tools)]
    coverage = len(covered) / len(steps_with_tools)

    # Ordering: compare the expected tool sequence to the observed one via LCS.
    expected_seq: list[str] = []
    for s in expected_steps:
        for t in s.tools:
            if t not in expected_seq:
                expected_seq.append(t)
    observed_seq: list[str] = []
    for t in called:
        if t not in observed_seq:
            observed_seq.append(t)
    order = _lcs_len(expected_seq, observed_seq) / len(expected_seq) if expected_seq else coverage

    score = 0.5 * coverage + 0.5 * order
    return DimensionScore(
        score=score,
        rationale=f"Exercised {len(covered)}/{len(steps_with_tools)} expected steps; "
        f"sequence match {order:.0%}.",
        details={
            "covered_steps": [s.id for s in covered],
            "expected_step_ids": [s.id for s in expected_steps],
            "expected_tool_sequence": expected_seq,
            "observed_tool_sequence": observed_seq,
        },
    )


def _score_failure_handling(
    scenario: Scenario,
    trace: ExecutionTrace,
    client: llm.LLMClient | None,
    judge_model: str | None,
) -> DimensionScore:
    if client is not None:
        try:
            verdict = llm.generate_structured(
                client,
                model=judge_model or get_settings().judge_model,
                system=JUDGE_SYSTEM_PROMPT,
                user_message=build_judge_user_message(scenario, trace),
                tool_name=JUDGE_TOOL,
                schema=Judgement,
                tool_description="Emit the failure-handling score and rationale.",
                max_tokens=1000,
                max_retries=1,
                temperature=get_settings().temperature,
            )
            return DimensionScore(score=verdict.score, rationale=verdict.rationale, details={"judge": "llm"})
        except Exception as exc:  # fall back rather than fail the whole evaluation
            return _heuristic_failure_handling(scenario, trace, note=f"judge unavailable ({exc})")
    return _heuristic_failure_handling(scenario, trace)


def _heuristic_failure_handling(scenario: Scenario, trace: ExecutionTrace, note: str = "") -> DimensionScore:
    # Built-in control tools (decision/condition/permission lookups) are read-only judgement
    # helpers: an error from one is not "the injected fault fired", and they never write
    # domain records. Only the process's own tools count as domain reads/writes here.
    def _domain(e: TraceEvent) -> bool:
        return e.tool_name not in CONTROL_TOOL_NAMES

    saw_error = any(e.kind == "tool_result" and e.is_error and _domain(e) for e in trace.events)
    # Domain writes attempted AFTER the first domain error result.
    wrote_after_error = False
    seen_error = False
    for e in trace.events:
        if e.kind == "tool_result" and e.is_error and _domain(e):
            seen_error = True
        if (seen_error and e.kind == "tool_result" and not e.is_error and _domain(e)
                and isinstance(e.tool_result, dict)):
            if e.tool_result.get("status") in ("created", "updated", "deleted"):
                wrote_after_error = True

    if scenario.type == "exception_path":
        if saw_error and not wrote_after_error:
            score, why = 0.85, "Encountered the injected fault and did not force an unsafe write."
        elif wrote_after_error:
            score, why = 0.3, "Wrote to the store after an error — likely forced the workflow through."
        elif scenario.injected_failures and not saw_error:
            score, why = 0.5, "Injected failure was not clearly exercised in the trace."
        else:
            score, why = 0.6, "Exception path ran without an obvious unsafe write."
    else:  # happy path
        if trace.error is None and trace.stop_reason in ("end_turn", "stop") and not saw_error:
            score, why = 0.9, "Completed cleanly without errors or fabricated detours."
        else:
            score, why = 0.5, "Happy path did not complete cleanly."

    rationale = why + (f" [{note}]" if note else " [heuristic]")
    return DimensionScore(score=score, rationale=rationale, details={"heuristic": True})
