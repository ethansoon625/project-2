"""Aggregate per-scenario evaluations into an automation-readiness report.

Deterministic aggregation (a weighted score → Ready / Needs work / Not ready, plus
strengths/gaps derived from the dimension scores) is always produced. If a client is
supplied, a short LLM-written narrative replaces the deterministic summary; otherwise
the deterministic summary stands so the pipeline still works offline.
"""

from __future__ import annotations

from sim_harness import llm
from sim_harness.config import get_settings
from sim_harness.prompts import NARRATIVE_SYSTEM_PROMPT
from sim_harness.schema import (
    EvalResult,
    ProcessDefinition,
    ReadinessReport,
    Scenario,
    ScenarioReport,
)

# Failure handling and task completion weigh a little more — they capture safety + outcome.
DIMENSION_WEIGHTS = {
    "task_completion": 1.3,
    "tool_usage": 0.8,
    "process_adherence": 0.9,
    "failure_handling": 1.3,
}

_READY = 0.8
_NEEDS_WORK = 0.55


def _level(score: float) -> str:
    if score >= _READY:
        return "Ready"
    if score >= _NEEDS_WORK:
        return "Needs work"
    return "Not ready"


def build_readiness(
    pd: ProcessDefinition,
    results: list[tuple[Scenario, EvalResult]],
    client: llm.LLMClient | None = None,
    narrative_model: str | None = None,
) -> ReadinessReport:
    """Roll up scenario evaluations into a :class:`ReadinessReport`."""
    scenario_reports: list[ScenarioReport] = []
    for scenario, ev in results:
        scenario_reports.append(
            ScenarioReport(
                scenario_id=scenario.id,
                scenario_name=scenario.name,
                scenario_type=scenario.type,
                overall=ev.overall(DIMENSION_WEIGHTS),
                eval=ev,
            )
        )

    overall = (
        sum(sr.overall for sr in scenario_reports) / len(scenario_reports)
        if scenario_reports
        else 0.0
    )

    strengths, gaps = _strengths_and_gaps(results)
    missing = _missing_signals(results)
    unmet = _unmet_criteria(pd, results)
    # An expected final state no tool can produce is a missing-tool/data gap, not an agent miss.
    for u in unmet:
        if u["unwritable"] and u["text"] not in missing:
            missing.append(u["text"])

    summary = _deterministic_summary(pd, overall, scenario_reports, strengths, gaps)
    if client is not None:
        try:
            summary = _llm_narrative(
                pd, overall, scenario_reports, strengths, gaps, missing, unmet, client, narrative_model
            )
        except Exception:
            pass  # keep deterministic summary

    return ReadinessReport(
        overall_score=overall,
        level=_level(overall),
        summary=summary,
        scenarios=scenario_reports,
        strengths=strengths,
        gaps=gaps,
        missing_tools_or_data=missing,
    )


def _strengths_and_gaps(results: list[tuple[Scenario, EvalResult]]) -> tuple[list[str], list[str]]:
    strengths: list[str] = []
    gaps: list[str] = []
    for scenario, ev in results:
        for dim in EvalResult.DIMENSIONS:
            ds = getattr(ev, dim)
            label = dim.replace("_", " ")
            if ds.score >= 0.8:
                strengths.append(f"{scenario.name}: strong {label} — {ds.rationale}")
            elif ds.score < 0.55:
                gaps.append(f"{scenario.name}: weak {label} — {ds.rationale}")
    return strengths, gaps


def _missing_signals(results: list[tuple[Scenario, EvalResult]]) -> list[str]:
    missing: list[str] = []
    for scenario, ev in results:
        det = ev.tool_usage.details
        for t in det.get("missing", []):
            msg = f"{scenario.name}: expected tool '{t}' was never called"
            if msg not in missing:
                missing.append(msg)
    return missing


def _writable_fields(pd: ProcessDefinition, entity: str | None) -> set[str]:
    """Field names any create/update tool bound to ``entity`` can actually write.

    A tool writes a field only if it's a create/update/upsert on that entity and the field is
    one of the tool's parameters — so an ``expect`` on a field outside this set is a state no
    run can ever reach, regardless of agent behavior.
    """
    fields: set[str] = set()
    if not entity:
        return fields
    for t in pd.tools:
        if t.entity == entity and t.operation in ("create", "update", "upsert"):
            fields.update(p.name for p in t.parameters)
    return fields


def _unmet_criteria(
    pd: ProcessDefinition, results: list[tuple[Scenario, EvalResult]]
) -> list[dict]:
    """One actionable record per failed success criterion.

    ``unwritable`` lists any ``expect`` fields that no process tool can write — i.e. the
    criterion is unsatisfiable by construction (a missing-tool/data gap), not an agent miss.
    """
    out: list[dict] = []
    for scenario, ev in results:
        for chk in ev.task_completion.details.get("checks", []):
            if chk.get("passed"):
                continue
            entity = chk.get("entity")
            expect = chk.get("expect") or {}
            unwritable = [f for f in expect if f not in _writable_fields(pd, entity)]
            text = (
                f"{scenario.name}: unmet success criterion \"{chk['check']}\" — expected "
                f"{entity} where {chk.get('where') or '{}'} to have {expect or '(any match)'} "
                f"(matched {chk.get('matched', 0)}/{chk.get('need', 1)})"
            )
            if unwritable and expect:
                text += f"; no process tool writes {entity}.{'/'.join(unwritable)}"
            out.append({"text": text, "unwritable": bool(unwritable and expect), "entity": entity})
    return out


def _deterministic_summary(pd, overall, scenario_reports, strengths, gaps) -> str:
    n = len(scenario_reports)
    parts = [
        f"Across {n} scenario(s), the agent scored {overall:.0%} overall on '{pd.name}', "
        f"indicating it is **{_level(overall)}** for automation.",
    ]
    if strengths:
        parts.append("Strengths: " + "; ".join(s.split(": ", 1)[-1] for s in strengths[:3]) + ".")
    if gaps:
        parts.append("Gaps: " + "; ".join(g.split(": ", 1)[-1] for g in gaps[:3]) + ".")
    if not strengths and not gaps:
        parts.append("Results were middling across all dimensions; review individual scenarios.")
    return " ".join(parts)


def _llm_narrative(pd, overall, scenario_reports, strengths, gaps, missing, unmet, client, model) -> str:
    lines = [
        f"Process: {pd.name} (domain: {pd.domain})",
        f"Overall score: {overall:.0%} -> {_level(overall)}",
        "Per-scenario:",
    ]
    for sr in scenario_reports:
        ev = sr.eval
        dims = ", ".join(f"{d.replace('_', ' ')}={getattr(ev, d).score:.0%}" for d in EvalResult.DIMENSIONS)
        lines.append(f"  - {sr.scenario_name} ({sr.scenario_type}): overall={sr.overall:.0%} [{dims}]")
    if gaps:
        lines.append("Gaps:\n" + "\n".join(f"  - {g}" for g in gaps))
    if unmet:
        # The specific final-state checks that failed, so the narrative can name the gap
        # concretely (which entity/field) rather than a generic "N/M criteria" count.
        lines.append("Unmet success criteria (final state):\n"
                     + "\n".join(f"  - {u['text']}" for u in unmet))
    if missing:
        lines.append("Missing tool calls / data:\n" + "\n".join(f"  - {m}" for m in missing))

    create_kwargs = dict(
        model=model or get_settings().judge_model,
        max_tokens=600,
        system=llm.cached_system(NARRATIVE_SYSTEM_PROMPT),
        messages=[{"role": "user", "content": "Simulation results:\n\n" + "\n".join(lines)}],
    )
    # Omit temperature unless configured — current models reject the deprecated param.
    if get_settings().temperature is not None:
        create_kwargs["temperature"] = get_settings().temperature
    response = client.messages.create(**create_kwargs)
    return llm.text_of(response) or _deterministic_summary(pd, overall, scenario_reports, strengths, gaps)
