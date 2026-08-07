"""Canonical schema: the normalized Process Discovery (PD) output and the harness models.

This module is the single source of truth for both halves of the system:

1. **PD output** — a normalized description of a workflow (process map of ordered
   steps, decision points, tools, entities with sample records, skills). It is a
   *normalized graph*: steps and decisions carry prefixed IDs (``step_``/``dec_``)
   and reference each other and the named tools/entities/skills by string. A
   pack-level validator checks every reference resolves and points at the right
   kind of thing — violations are collected and raised together so a caller importing a
   PD (or a structured-generation retry loop) can surface/fix them all in one round.

2. **Harness models** — Scenario, ExecutionTrace, EvalResult, ReadinessReport: the
   executable simulation artifacts derived from the PD output.

``extra="forbid"`` everywhere turns LLM-hallucinated fields into validation errors,
which keeps generated artifacts clean and drives the retry loop.
"""

from __future__ import annotations

from typing import Annotated, Any, ClassVar, Literal

from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    StringConstraints,
    computed_field,
    model_validator,
)

# --- ID types -------------------------------------------------------------------

StepId = Annotated[str, StringConstraints(pattern=r"^step_[a-z0-9_]+$")]
DecisionId = Annotated[str, StringConstraints(pattern=r"^dec_[a-z0-9_]+$")]
ScenarioId = Annotated[str, StringConstraints(pattern=r"^scn_[a-z0-9_]+$")]


class _Base(BaseModel):
    model_config = ConfigDict(extra="forbid")


# --- PD output models -----------------------------------------------------------


class ToolParam(_Base):
    """One input parameter of a tool, in a JSON-schema-friendly shape."""

    name: str
    type: Literal["string", "number", "integer", "boolean", "object", "array"] = "string"
    description: str = ""
    required: bool = True


class Tool(_Base):
    """A tool the workflow uses. Referenced from steps by ``name``.

    ``entity`` and ``operation``, when set, let the mock environment back this tool
    with deterministic CRUD against the matching entity store instead of a canned
    response — which is what makes simulation runs reproducible.
    """

    name: str
    description: str
    parameters: list[ToolParam] = Field(default_factory=list)
    returns: str = ""
    returns_fields: dict[str, str] = Field(
        default_factory=dict,
        description="Output field name -> JSON type, from the tool's declared output schema. "
        "When set, a tool with no real CRUD backend returns a deterministic "
        "response shaped like these fields instead of a generic echo.",
    )
    entity: str | None = Field(
        default=None, description="Entity name this tool reads/writes, if any."
    )
    operation: Literal[
        "lookup", "create", "update", "upsert", "delete", "compute", "notify"
    ] | None = None


class Entity(_Base):
    """A business object the workflow operates on, with a few seed records."""

    name: str
    description: str = ""
    fields: list[str] = Field(default_factory=list)
    key_field: str | None = Field(
        default=None, description="Field that uniquely identifies a record, if any."
    )
    sample_records: list[dict[str, Any]] = Field(default_factory=list)


class Skill(_Base):
    """A capability/knowledge area an actor needs to perform steps."""

    name: str
    description: str = ""


class Branch(_Base):
    """One outcome of a decision point and the step it routes to."""

    outcome: str
    next_step_id: StepId | None = None


class DecisionPoint(_Base):
    """A branch point in the process."""

    id: DecisionId
    name: str
    question: str
    branches: list[Branch] = Field(default_factory=list)


class ProcessStep(_Base):
    """One step in the process map."""

    id: StepId
    name: str
    description: str
    actor: str = "agent"
    input_entities: list[str] = Field(default_factory=list)
    output_entities: list[str] = Field(default_factory=list)
    tools: list[str] = Field(default_factory=list)
    skills: list[str] = Field(default_factory=list)
    decision_id: DecisionId | None = None
    next_step_ids: list[StepId] = Field(default_factory=list)


class PDReferentialError(ValueError):
    """Raised when a ProcessDefinition's cross-references are inconsistent."""

    def __init__(self, violations: list[str]) -> None:
        self.violations = violations
        joined = "\n".join(f"  - {v}" for v in violations)
        super().__init__(f"PD output has {len(violations)} integrity violation(s):\n{joined}")


class ProcessDefinition(_Base):
    """A complete, validated normalized PD output for one workflow."""

    name: str
    domain: str = ""
    description: str = ""
    steps: list[ProcessStep] = Field(default_factory=list)
    decisions: list[DecisionPoint] = Field(default_factory=list)
    tools: list[Tool] = Field(default_factory=list)
    entities: list[Entity] = Field(default_factory=list)
    skills: list[Skill] = Field(default_factory=list)

    # ----- lookups ---------------------------------------------------------

    def step(self, step_id: str) -> ProcessStep | None:
        return next((s for s in self.steps if s.id == step_id), None)

    def tool(self, name: str) -> Tool | None:
        return next((t for t in self.tools if t.name == name), None)

    def entity(self, name: str) -> Entity | None:
        return next((e for e in self.entities if e.name == name), None)

    # ----- validation ------------------------------------------------------

    @model_validator(mode="after")
    def _check_referential_integrity(self) -> ProcessDefinition:
        violations: list[str] = []

        step_ids = {s.id for s in self.steps}
        decision_ids = {d.id for d in self.decisions}
        tool_names = {t.name for t in self.tools}
        entity_names = {e.name for e in self.entities}
        skill_names = {s.name for s in self.skills}

        def _dupes(label: str, ids: list[str]) -> None:
            seen: set[str] = set()
            for i in ids:
                if i in seen:
                    violations.append(f"duplicate {label} '{i}'")
                seen.add(i)

        _dupes("step id", [s.id for s in self.steps])
        _dupes("decision id", [d.id for d in self.decisions])
        _dupes("tool name", [t.name for t in self.tools])
        _dupes("entity name", [e.name for e in self.entities])

        for s in self.steps:
            for nxt in s.next_step_ids:
                if nxt not in step_ids:
                    violations.append(f"step '{s.id}'.next_step_ids -> '{nxt}' is not a defined step")
            if s.decision_id is not None and s.decision_id not in decision_ids:
                violations.append(
                    f"step '{s.id}'.decision_id -> '{s.decision_id}' is not a defined decision"
                )
            for t in s.tools:
                if t not in tool_names:
                    violations.append(f"step '{s.id}'.tools -> '{t}' is not a defined tool")
            for en in (*s.input_entities, *s.output_entities):
                if en not in entity_names:
                    violations.append(f"step '{s.id}' -> entity '{en}' is not a defined entity")
            for sk in s.skills:
                if sk not in skill_names:
                    violations.append(f"step '{s.id}'.skills -> '{sk}' is not a defined skill")

        for d in self.decisions:
            for b in d.branches:
                if b.next_step_id is not None and b.next_step_id not in step_ids:
                    violations.append(
                        f"decision '{d.id}' branch '{b.outcome}' -> '{b.next_step_id}' "
                        f"is not a defined step"
                    )

        for t in self.tools:
            if t.entity is not None and t.entity not in entity_names:
                violations.append(f"tool '{t.name}'.entity -> '{t.entity}' is not a defined entity")

        if violations:
            raise PDReferentialError(violations)
        return self

    def warnings(self) -> list[str]:
        """Soft graph-health checks (not errors)."""
        out: list[str] = []
        if not self.steps:
            out.append("process has no steps")
        if not self.decisions:
            out.append("process has no decision points (exception scenarios may be weak)")
        referenced = {nxt for s in self.steps for nxt in s.next_step_ids}
        referenced |= {b.next_step_id for d in self.decisions for b in d.branches if b.next_step_id}
        for s in self.steps[1:]:
            if s.id not in referenced:
                out.append(f"step '{s.id}' is unreachable (no step routes to it)")
        return out


# --- harness models -------------------------------------------------------------


class SuccessCheck(_Base):
    """A programmatic assertion over the final entity-store state.

    Finds records of ``entity`` matching every key/value in ``where`` and asserts at
    least ``min_count`` match; if ``expect`` is given, the matched records must also
    carry those field values. This is what makes task-completion scoring objective.
    """

    description: str
    entity: str
    where: dict[str, Any] = Field(default_factory=dict)
    expect: dict[str, Any] = Field(default_factory=dict)
    min_count: int = 1


class ToolCallCheck(_Base):
    """An assertion that the agent *called a specific tool with specific arguments*.

    The interaction-level analogue of ``SuccessCheck`` (which asserts over final state).
    Counts trace tool-calls to ``tool`` whose ``tool_input`` contains every key/value in
    ``args`` (loose equality, so 50 == "50"); ``args`` may be a subset, and an empty
    ``args`` just asserts the tool was called. Passes when at least ``min_count`` match.
    This is what proves the LLM extracted the right parameters from the request.
    """

    description: str
    tool: str
    args: dict[str, Any] = Field(default_factory=dict)
    min_count: int = 1


class InjectedFailure(_Base):
    """A fault injected into a mock tool to drive an exception path.

    By default the fault fires on *every* call to ``tool``. Set ``when_args`` to make it
    input-conditional: the fault fires only when the call's input contains every key/value in
    ``when_args`` (loose equality), so the same tool can succeed for some inputs and fail for
    others. When several failures match one call, the most specific (most ``when_args`` keys)
    wins.
    """

    tool: str
    mode: Literal["error", "empty"] = "error"
    message: str = "The service is temporarily unavailable. Please try again later."
    code: str = Field(
        default="service_unavailable",
        description="Machine-readable error code returned to the agent (e.g. not_found, "
        "service_unavailable, forbidden). Used only when mode is 'error'.",
    )
    status: int = Field(
        default=503,
        description="HTTP-like status code returned to the agent. Used only when mode is "
        "'error'.",
    )
    when_args: dict[str, Any] = Field(
        default_factory=dict,
        description="Fire only when the tool input contains every key/value here (loose "
        "equality). Empty = fire on every call to the tool.",
    )


class Scenario(_Base):
    """An executable simulation scenario derived from the PD output."""

    id: ScenarioId
    name: str
    type: Literal["happy_path", "exception_path"]
    goal_prompt: str
    initial_state: dict[str, list[dict[str, Any]]] = Field(
        default_factory=dict,
        description="entity name -> seed records the EntityStore starts with.",
    )
    injected_failures: list[InjectedFailure] = Field(default_factory=list)
    expected_step_ids: list[str] = Field(default_factory=list)
    expected_tool_calls: list[str] = Field(default_factory=list)
    expected_tool_args: list[ToolCallCheck] = Field(default_factory=list)
    success_criteria: list[SuccessCheck] = Field(default_factory=list)


# --- execution + evaluation -----------------------------------------------------


# Which side of the loop produced each event, so a trace reads unambiguously as
# decision-then-result:
#   * agent       — a DECISION the model made: its reasoning (assistant_text) or the tool
#                    it chose to call and with what arguments (tool_call).
#   * environment — a RESULT the mock environment returned (tool_result content).
#   * system      — a terminal/control marker (run stopped, or a runtime error).
EVENT_ORIGIN: dict[str, str] = {
    "assistant_text": "agent",
    "tool_call": "agent",
    "tool_result": "environment",
    "stop": "system",
    "error": "system",
}


class TraceEvent(_Base):
    """One event in an agent's execution trace."""

    # Built in-code (never from LLM output), and it exposes a computed ``origin`` field. Use
    # extra="ignore" so a dumped event — which includes ``origin`` — can be re-validated
    # (model_dump -> model_validate) when a trace is exported and reloaded.
    model_config = ConfigDict(extra="ignore")

    kind: Literal["assistant_text", "tool_call", "tool_result", "stop", "error"]
    text: str = ""
    tool_name: str | None = None
    tool_input: dict[str, Any] | None = None
    tool_result: Any = None
    is_error: bool = False
    #: Argument names the agent supplied that the harness has no expectation for — the agent going
    #: off script (typically free-text prose packed into an extra param). On a cache match these are
    #: the keys the matched expected input doesn't declare; on a miss, the keys no recorded call for
    #: the tool uses. Recorded so the deviation stays visible in the trace even though these keys
    #: are ignored when matching and never reach the entity store. Empty when the call conformed, or
    #: when nothing was recorded for the tool to compare against.
    off_script_args: list[str] = Field(default_factory=list)
    # Deprecated / inert: these held the per-tool schema-validation verdict, which was dropped
    # when the tool modules became a value cache (sim_harness.tool_value_cache). The fields are
    # retained so previously persisted traces still round-trip, but nothing populates them now.
    output_valid: bool | None = None
    output_valid_status: str = ""

    @computed_field  # serialized with the event, so the origin is traceable in exported traces
    @property
    def origin(self) -> str:
        """'agent' (a decision), 'environment' (a mock result), or 'system' (a control marker)."""
        return EVENT_ORIGIN.get(self.kind, "system")


class ExecutionTrace(_Base):
    """The full record of one agent run against one scenario."""

    scenario_id: str
    events: list[TraceEvent] = Field(default_factory=list)
    final_text: str = ""
    turns: int = 0
    stop_reason: str = ""
    error: str | None = None
    # Tool-tracing reconciliation inputs, captured during the run (see tool_tracing.py):
    # the assistant messages the model actually emitted (its claimed tool_use blocks)
    # and the log of mock-tool dispatches that actually executed.
    api_messages: list[dict[str, Any]] = Field(default_factory=list)
    tool_trace_log: list[dict[str, Any]] = Field(default_factory=list)

    def tool_calls(self) -> list[TraceEvent]:
        return [e for e in self.events if e.kind == "tool_call"]

    def called_tool_names(self) -> list[str]:
        return [e.tool_name for e in self.tool_calls() if e.tool_name]


class DimensionScore(_Base):
    """Score for one evaluation dimension, in ``[0, 1]``, with a rationale."""

    score: float = Field(ge=0.0, le=1.0)
    rationale: str = ""
    details: dict[str, Any] = Field(default_factory=dict)


class EvalResult(_Base):
    """The four-dimension evaluation of one scenario run."""

    scenario_id: str
    task_completion: DimensionScore
    tool_usage: DimensionScore
    process_adherence: DimensionScore
    failure_handling: DimensionScore

    DIMENSIONS: ClassVar[tuple[str, ...]] = (
        "task_completion",
        "tool_usage",
        "process_adherence",
        "failure_handling",
    )

    def overall(self, weights: dict[str, float] | None = None) -> float:
        weights = weights or {d: 1.0 for d in self.DIMENSIONS}
        total = sum(weights[d] for d in self.DIMENSIONS)
        return sum(getattr(self, d).score * weights[d] for d in self.DIMENSIONS) / total


class ScenarioReport(_Base):
    """Per-scenario rollup carried into the readiness report."""

    scenario_id: str
    scenario_name: str
    scenario_type: str
    overall: float
    eval: EvalResult


class ReadinessReport(_Base):
    """The aggregate automation-readiness report across all scenarios."""

    overall_score: float
    level: Literal["Ready", "Needs work", "Not ready"]
    summary: str
    scenarios: list[ScenarioReport] = Field(default_factory=list)
    strengths: list[str] = Field(default_factory=list)
    gaps: list[str] = Field(default_factory=list)
    missing_tools_or_data: list[str] = Field(default_factory=list)
