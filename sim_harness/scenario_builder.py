"""Normalized PD output -> executable simulation scenarios.

Claude proposes a happy-path scenario plus one or more exception-path scenarios
(grounded in the PD's decision points and realistic faults) via a forced tool call.
The result is then reconciled against the PD: references to steps/tools/entities that
don't exist are pruned so the downstream mock env and evaluator never choke on a
hallucinated id.
"""

from __future__ import annotations

from pydantic import BaseModel, ConfigDict, Field

from sim_harness import llm
from sim_harness.config import get_settings
from sim_harness.prompts import (
    EMIT_SCENARIOS_TOOL,
    SCENARIO_SYSTEM_PROMPT,
    build_scenario_user_message,
)
from sim_harness.schema import ProcessDefinition, Scenario


class ScenarioSet(BaseModel):
    """Wrapper so the model emits a list of scenarios via one forced tool call."""

    model_config = ConfigDict(extra="forbid")

    scenarios: list[Scenario] = Field(default_factory=list)


def build_scenarios(
    pd: ProcessDefinition,
    n_exceptions: int | None = None,
    client: llm.LLMClient | None = None,
    api_key: str | None = None,
    model: str | None = None,
) -> list[Scenario]:
    """Generate and PD-reconcile a set of scenarios for the given process.

    Expected tool calls are reconciled against the process's own tools only — the agent is
    offered no built-in control tools, so they are never valid expectations.
    """
    settings = get_settings()
    n = settings.default_exception_scenarios if n_exceptions is None else n_exceptions
    client = client or llm.get_client(api_key)

    result = llm.generate_structured(
        client,
        model=model or settings.pd_model,
        system=SCENARIO_SYSTEM_PROMPT.format(n=n),
        user_message=build_scenario_user_message(pd, n),
        tool_name=EMIT_SCENARIOS_TOOL,
        schema=ScenarioSet,
        tool_description="Emit the happy-path and exception-path simulation scenarios.",
        max_tokens=8000,
        max_retries=settings.pd_max_retries,
        temperature=settings.temperature,
    )
    return [_reconcile(pd, s) for s in result.scenarios]


def _reconcile(pd: ProcessDefinition, scenario: Scenario) -> Scenario:
    """Drop references to PD objects that don't exist, keeping the scenario runnable."""
    step_ids = {s.id for s in pd.steps}
    tool_names = {t.name for t in pd.tools}
    entity_names = {e.name for e in pd.entities}
    # The agent is offered only the process's own tools, so those are the only valid
    # expected calls.
    callable_names = tool_names

    scenario.expected_step_ids = [s for s in scenario.expected_step_ids if s in step_ids]
    scenario.expected_tool_calls = [t for t in scenario.expected_tool_calls if t in callable_names]
    scenario.expected_tool_args = [c for c in scenario.expected_tool_args if c.tool in callable_names]
    # Control tools are always reliable, so a fault injected on one is dropped as a no-op.
    scenario.injected_failures = [
        f for f in scenario.injected_failures if f.tool in tool_names
    ]
    scenario.initial_state = {
        name: recs for name, recs in scenario.initial_state.items() if name in entity_names
    }
    scenario.success_criteria = [
        c for c in scenario.success_criteria if c.entity in entity_names
    ]
    return scenario
