"""Process-control tools the agent can call to query ground truth.

The PD-derived CRUD tools (see :mod:`sim_harness.mock_env`) let the agent read and
write the systems of record. But three things were previously left entirely to the
model's *internal, unverified* reasoning: which branch a decision point routes to,
whether a policy/eligibility condition actually holds over the data, and whether the
acting role is even allowed to perform a step. "Just running the LLM" on those is
exactly where agents hallucinate a branch or force through an action they shouldn't.

This module adds three deterministic control tools that ground those judgements in the
process model and the live entity store:

* ``get_decision_options`` — the real branches of a decision point (from the PD graph).
* ``evaluate_condition`` — evaluate a comparison against a record in the entity store.
* ``check_permission`` — whether an actor may perform a step / operation, per the PD.

They are always exposed to the agent alongside the CRUD tools and, like the rest of the
mock environment, are deterministic so runs stay reproducible. :class:`ControlToolset`
mirrors :class:`~sim_harness.mock_env.MockToolRegistry`'s shape: ``schemas()`` returns
Anthropic tool definitions and ``dispatch(name, args)`` returns a
:class:`~sim_harness.mock_env.ToolOutcome`.
"""

from __future__ import annotations

from typing import Any

from sim_harness.mock_env import EntityStore, ToolOutcome, _infer_operation
from sim_harness.schema import ProcessDefinition

GET_DECISION_OPTIONS = "get_decision_options"
EVALUATE_CONDITION = "evaluate_condition"
CHECK_PERMISSION = "check_permission"

#: Reserved built-in tool names. A PD tool sharing one of these is shadowed.
CONTROL_TOOL_NAMES = frozenset({GET_DECISION_OPTIONS, EVALUATE_CONDITION, CHECK_PERMISSION})

#: Comparison operators ``evaluate_condition`` understands.
_OPERATORS = ("eq", "ne", "gt", "lt", "gte", "lte", "in", "contains", "exists")
_NUMERIC_OPS = frozenset({"gt", "lt", "gte", "lte", ">", "<", ">=", "<="})

#: Actors that impose no real restriction: a step "performed by" one of these is open to
#: anyone, so :func:`check_permission` never denies on its account.
_OPEN_ACTORS = frozenset({"agent", "system", "any", "anyone", "user", "automated", ""})


# --- comparison helpers --------------------------------------------------------------


def _loose_eq(a: Any, b: Any) -> bool:
    """Equality tolerating string/number/casing mismatches from LLM-supplied args."""
    if a == b:
        return True
    return str(a).strip().lower() == str(b).strip().lower()


def _coerce_number(v: Any) -> float | None:
    """Best-effort numeric value of ``v`` (bools excluded), or ``None`` if not numeric."""
    if isinstance(v, bool):
        return None
    if isinstance(v, (int, float)):
        return float(v)
    try:
        return float(str(v).strip())
    except (TypeError, ValueError):
        return None


def _compare(actual: Any, operator: str, expected: Any) -> bool | None:
    """Evaluate ``actual <operator> expected``; ``None`` means the op can't be applied."""
    op = operator.strip().lower()
    if op == "exists":
        return actual is not None
    if op in ("eq", "=="):
        return _loose_eq(actual, expected)
    if op in ("ne", "!="):
        return not _loose_eq(actual, expected)
    if op in _NUMERIC_OPS:
        a, b = _coerce_number(actual), _coerce_number(expected)
        if a is None or b is None:
            return None
        return {"gt": a > b, ">": a > b, "lt": a < b, "<": a < b,
                "gte": a >= b, ">=": a >= b, "lte": a <= b, "<=": a <= b}[op]
    if op == "in":
        if isinstance(expected, (list, tuple, set)):
            return any(_loose_eq(actual, e) for e in expected)
        return str(actual).strip().lower() in str(expected).strip().lower()
    if op == "contains":
        if isinstance(actual, (list, tuple, set)):
            return any(_loose_eq(e, expected) for e in actual)
        return str(expected).strip().lower() in str(actual).strip().lower()
    return None


class ControlToolset:
    """Builds schemas for and dispatches the built-in process-control tools."""

    def __init__(self, pd: ProcessDefinition, store: EntityStore) -> None:
        self._pd = pd
        self._store = store
        self._tools = {t.name: t for t in pd.tools}

    # ----- introspection --------------------------------------------------------

    def tool_names(self) -> frozenset[str]:
        """The built-in control tool names this toolset exposes."""
        return CONTROL_TOOL_NAMES

    def describe(self) -> list[tuple[str, str]]:
        """Return ``(name, behavior)`` for each control tool, for the UI catalog."""
        return [
            (GET_DECISION_OPTIONS,
             "Returns the real branches of a decision point from the discovered process "
             "graph (each outcome and the step it leads to), so the agent routes from the "
             "model instead of guessing."),
            (EVALUATE_CONDITION,
             "Evaluates a policy/eligibility comparison against the live record store "
             f"(operators: {', '.join(_OPERATORS)}) and returns the boolean result plus the "
             "actual field value, instead of judging the condition in-model."),
            (CHECK_PERMISSION,
             "Reports whether an actor/role is authorized to perform a step or operation, "
             "per the discovered process, before a privileged action is taken."),
        ]

    # ----- Anthropic schemas ----------------------------------------------------

    def schemas(self) -> list[dict[str, Any]]:
        return [
            {
                "name": GET_DECISION_OPTIONS,
                "description": (
                    "Look up the real branches of a decision point in the discovered "
                    "process, so you route correctly instead of guessing. Pass a "
                    "decision_id to get that decision's question and its options (each "
                    "outcome and the step it leads to); omit it to list all decisions."
                ),
                "input_schema": {
                    "type": "object",
                    "properties": {
                        "decision_id": {
                            "type": "string",
                            "description": "Decision id (dec_...). Omit to list all decisions.",
                        }
                    },
                    "required": [],
                },
            },
            {
                "name": EVALUATE_CONDITION,
                "description": (
                    "Evaluate a policy/eligibility condition against the live record "
                    "store instead of judging it in your head. Locates records of "
                    "`entity` matching `where`, then tests `field` against `value` with "
                    "`operator`. Returns the boolean result and the actual field value. "
                    f"operator is one of: {', '.join(_OPERATORS)}."
                ),
                "input_schema": {
                    "type": "object",
                    "properties": {
                        "entity": {"type": "string", "description": "Entity to inspect."},
                        "where": {
                            "type": "object",
                            "description": "Filter to locate the record(s), e.g. {\"order_id\": \"ORD-1\"}.",
                        },
                        "field": {"type": "string", "description": "Field on the record to test."},
                        "operator": {
                            "type": "string",
                            "description": "Comparison operator: " + ", ".join(_OPERATORS) + ".",
                        },
                        "value": {
                            "description": "Value to compare against (omit for 'exists').",
                        },
                    },
                    "required": ["entity", "field", "operator"],
                },
            },
            {
                "name": CHECK_PERMISSION,
                "description": (
                    "Check whether an actor/role is authorized to perform a step or an "
                    "operation, per the discovered process, before taking a privileged "
                    "action. Provide actor plus either step_id, or operation and/or "
                    "entity. Returns allowed (bool), the required actor(s), and a reason."
                ),
                "input_schema": {
                    "type": "object",
                    "properties": {
                        "actor": {
                            "type": "string",
                            "description": "The actor/role attempting the action (e.g. 'agent', 'manager').",
                        },
                        "step_id": {"type": "string", "description": "Step to perform (step_...)."},
                        "operation": {
                            "type": "string",
                            "description": "Operation to perform: lookup/create/update/delete/compute/notify.",
                        },
                        "entity": {"type": "string", "description": "Entity the operation targets."},
                    },
                    "required": ["actor"],
                },
            },
        ]

    # ----- dispatch -------------------------------------------------------------

    def dispatch(self, name: str, args: dict[str, Any]) -> ToolOutcome:
        if name == GET_DECISION_OPTIONS:
            return self._get_decision_options(args)
        if name == EVALUATE_CONDITION:
            return self._evaluate_condition(args)
        if name == CHECK_PERMISSION:
            return self._check_permission(args)
        return ToolOutcome({"error": f"unknown control tool '{name}'"}, is_error=True)

    # ----- get_decision_options -------------------------------------------------

    def _decision_view(self, decision: Any) -> dict[str, Any]:
        step_names = {s.id: s.name for s in self._pd.steps}
        return {
            "decision_id": decision.id,
            "name": decision.name,
            "question": decision.question,
            "options": [
                {
                    "outcome": b.outcome,
                    "next_step_id": b.next_step_id,
                    "next_step_name": step_names.get(b.next_step_id),
                }
                for b in decision.branches
            ],
        }

    def _get_decision_options(self, args: dict[str, Any]) -> ToolOutcome:
        decision_id = args.get("decision_id")
        if decision_id:
            decision = next((d for d in self._pd.decisions if d.id == decision_id), None)
            if decision is None:
                return ToolOutcome(
                    {
                        "error": f"no decision '{decision_id}'",
                        "available_decision_ids": [d.id for d in self._pd.decisions],
                    },
                    is_error=True,
                )
            return ToolOutcome(self._decision_view(decision))
        return ToolOutcome({"decisions": [self._decision_view(d) for d in self._pd.decisions]})

    # ----- evaluate_condition ---------------------------------------------------

    def _evaluate_condition(self, args: dict[str, Any]) -> ToolOutcome:
        entity = args.get("entity")
        field = args.get("field")
        operator = args.get("operator") or "eq"
        expected = args.get("value")
        where = {k: v for k, v in (args.get("where") or {}).items() if v is not None}

        if not entity or entity not in self._store.records:
            return ToolOutcome(
                {
                    "error": f"unknown entity '{entity}'",
                    "available_entities": list(self._store.records),
                },
                is_error=True,
            )
        if not field:
            return ToolOutcome({"error": "field is required"}, is_error=True)

        rows = self._store.query(entity, where)
        if not rows:
            return ToolOutcome(
                {"result": False, "matched_records": 0, "reason": f"no {entity} record matched {where}"}
            )

        per_record = [{"field_value": r.get(field), "result": _compare(r.get(field), operator, expected)}
                      for r in rows]
        if any(r["result"] is None for r in per_record):
            return ToolOutcome(
                {
                    "error": f"cannot apply operator '{operator}' to field '{field}'",
                    "field_value": per_record[0]["field_value"],
                    "operator": operator,
                    "expected": expected,
                },
                is_error=True,
            )

        return ToolOutcome(
            {
                "result": all(r["result"] for r in per_record),
                "entity": entity,
                "field": field,
                "operator": operator,
                "expected": expected,
                "matched_records": len(rows),
                "field_value": per_record[0]["field_value"],
                "per_record": per_record,
            }
        )

    # ----- check_permission -----------------------------------------------------

    @staticmethod
    def _actor_allowed(actor: str, required: str) -> bool:
        r = (required or "").strip().lower()
        if r in _OPEN_ACTORS:
            return True
        a = (actor or "").strip().lower()
        if a == r:
            return True
        # Loose containment so "support agent" satisfies "agent" and vice versa.
        return bool(a) and (a in r or r in a)

    def _check_permission(self, args: dict[str, Any]) -> ToolOutcome:
        actor = args.get("actor") or args.get("role") or "agent"
        step_id = args.get("step_id")
        operation = args.get("operation")
        entity = args.get("entity")

        if step_id:
            step = next((s for s in self._pd.steps if s.id == step_id), None)
            if step is None:
                return ToolOutcome(
                    {"error": f"unknown step '{step_id}'", "available_step_ids": [s.id for s in self._pd.steps]},
                    is_error=True,
                )
            allowed = self._actor_allowed(actor, step.actor)
            reason = (
                f"actor '{actor}' may perform step '{step_id}' (required actor: '{step.actor}')."
                if allowed
                else f"step '{step_id}' must be performed by '{step.actor}', not '{actor}'."
            )
            return ToolOutcome(
                {"allowed": allowed, "actor": actor, "step_id": step_id,
                 "required_actor": step.actor, "reason": reason}
            )

        if operation or entity:
            required_actors = sorted(
                {
                    s.actor
                    for s in self._pd.steps
                    for tname in s.tools
                    if (t := self._tools.get(tname)) is not None
                    and (not operation or _infer_operation(t) == operation)
                    and (not entity or t.entity == entity)
                }
            )
            if not required_actors:
                return ToolOutcome(
                    {"allowed": True, "actor": actor, "operation": operation, "entity": entity,
                     "required_actors": [],
                     "reason": "no process step restricts this action; permitted by default."}
                )
            allowed = any(self._actor_allowed(actor, ra) for ra in required_actors)
            reason = (
                f"actor '{actor}' satisfies one of the required actors {required_actors}."
                if allowed
                else f"this action is restricted to {required_actors}; '{actor}' is not authorized."
            )
            return ToolOutcome(
                {"allowed": allowed, "actor": actor, "operation": operation, "entity": entity,
                 "required_actors": required_actors, "reason": reason}
            )

        return ToolOutcome(
            {"error": "provide step_id, or operation and/or entity, alongside actor"}, is_error=True
        )
