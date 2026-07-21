"""End-to-end smoke test of the deterministic core, plus targeted unit checks.

Loads a fixed PD fixture and runs scenario_builder -> mock_env -> agent_runner ->
evaluator -> readiness with fake LLM clients (no live API calls), exactly as the plan's
verification step specifies.
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from sim_harness.agent_runner import run_scenario
from sim_harness.evaluator import evaluate
from sim_harness.mock_env import (
    BACKING_CONTROL,
    BACKING_CRUD,
    BACKING_TEMPLATED,
    OUTPUT_DEVIATES,
    OUTPUT_MATCH,
    OUTPUT_PARTIAL,
    OUTPUT_UNDECLARED,
    EntityStore,
    MockToolRegistry,
    classify_output_backing,
    correct_credentials,
    match_declared_output,
    merge_initial_states,
)
from sim_harness.readiness import build_readiness
from sim_harness.scenario_builder import build_scenarios
from pydantic import ValidationError

from sim_harness.schema import (
    Entity, ExecutionTrace, ProcessDefinition, ProcessStep, Scenario, Tool, ToolParam, TraceEvent,
)
from sim_harness.llm import _format_errors
from tests.fakes import FakeClient, tool_response, text_response

FIXTURE = Path(__file__).parent / "fixtures" / "refund_pd.json"


@pytest.fixture
def pd() -> ProcessDefinition:
    return ProcessDefinition.model_validate(json.loads(FIXTURE.read_text()))


# --- schema / referential integrity --------------------------------------------

def test_fixture_pd_validates(pd: ProcessDefinition):
    assert pd.name
    assert len(pd.steps) == 4
    assert pd.warnings() == [] or all(isinstance(w, str) for w in pd.warnings())


def test_referential_integrity_rejects_dangling_ref(pd: ProcessDefinition):
    raw = json.loads(FIXTURE.read_text())
    raw["steps"][0]["tools"] = ["nonexistent_tool"]
    # Pydantic wraps the PDReferentialError raised in the model_validator; the retry
    # loop unpacks it via llm._format_errors (same design as the ontology project).
    with pytest.raises(ValidationError) as exc_info:
        ProcessDefinition.model_validate(raw)
    violations = _format_errors(exc_info.value)
    assert any("nonexistent_tool" in v for v in violations)


# --- mock environment -----------------------------------------------------------

def test_entity_store_seed_and_crud(pd: ProcessDefinition):
    store = EntityStore(pd)
    assert len(store.query("Order")) == 1
    assert store.query("Order", {"order_id": "ORD-1"})[0]["amount"] == 50
    store.insert("Refund", {"refund_id": "REF-1", "order_id": "ORD-1", "amount": 50, "status": "issued"})
    assert len(store.query("Refund", {"order_id": "ORD-1"})) == 1


def test_registry_crud_and_injected_failure(pd: ProcessDefinition):
    store = EntityStore(pd)
    reg = MockToolRegistry(pd, store)
    # lookup hits the seeded order
    out = reg.dispatch("lookup_order", {"order_id": "ORD-1"})
    assert not out.is_error and out.content["result"][0]["status"] == "fulfilled"
    # create writes through to the store
    reg.dispatch("issue_refund", {"refund_id": "REF-9", "order_id": "ORD-1", "amount": 50})
    assert store.query("Refund", {"refund_id": "REF-9"})

    # injected failure surfaces as an error
    scn = Scenario(id="scn_x", name="x", type="exception_path", goal_prompt="g",
                   injected_failures=[{"tool": "lookup_order", "mode": "error", "message": "down"}])
    reg2 = MockToolRegistry(pd, EntityStore(pd, scn), scn)
    out2 = reg2.dispatch("lookup_order", {"order_id": "ORD-1"})
    assert out2.is_error and out2.content["error"]["message"] == "down"


def test_create_mints_missing_key_so_update_by_key_succeeds(pd: ProcessDefinition):
    """A create that omits the entity's server-assigned key must still yield a keyed,
    updatable record — otherwise create-then-update happy paths are unwinnable."""
    store = EntityStore(pd)
    reg = MockToolRegistry(pd, store)

    # create WITHOUT supplying the key (refund_id) — as an agent would for a server-assigned id
    created = reg.dispatch("issue_refund", {"order_id": "ORD-1", "amount": 50})
    assert not created.is_error
    key = created.content["refund_id"]  # create returns the created resource
    assert key, "a key was minted and returned to the agent"

    # the minted key actually locates the record for a follow-up update-by-key
    updated = reg.dispatch("issue_refund", {"refund_id": key, "order_id": "ORD-1", "amount": 50})
    # (issue_refund is a create here; the point is the minted key is real and queryable)
    assert store.query("Refund", {"refund_id": key})


def test_anthropic_tool_schemas(pd: ProcessDefinition):
    reg = MockToolRegistry(pd, EntityStore(pd))
    # The manual/debug sandbox table: PD tools + the three control tools.
    schemas = {t["name"]: t for t in reg.tool_schemas()}
    assert set(schemas) == {
        "lookup_order", "check_refund_policy", "issue_refund", "notify_customer",
        "get_decision_options", "evaluate_condition", "check_permission",
    }
    assert schemas["issue_refund"]["input_schema"]["required"] == ["refund_id", "order_id", "amount"]

    # The agent is offered each business tool as its own function — no wrapper, no control tools.
    offered = {t["name"] for t in reg.anthropic_tools()}
    assert offered == {"lookup_order", "check_refund_policy", "issue_refund", "notify_customer"}
    assert reg.anthropic_tools()[0]["input_schema"]["type"] == "object"


# --- control tools (deterministic, no LLM) --------------------------------------

def test_get_decision_options(pd: ProcessDefinition):
    reg = MockToolRegistry(pd, EntityStore(pd))
    # one generic tool; pass a decision_id to get that decision's branches
    decision = pd.decisions[0]
    out = reg.dispatch("get_decision_options", {"decision_id": decision.id})
    assert not out.is_error
    assert out.content["decision_id"] == decision.id
    assert out.content["options"]
    assert out.content["options"][0]["outcome"] in {"eligible", "not_eligible"}
    # omitting decision_id lists every decision
    out = reg.dispatch("get_decision_options", {})
    assert not out.is_error and out.content["decisions"]
    # an unknown decision id is an error
    out = reg.dispatch("get_decision_options", {"decision_id": "dec_nonexistent"})
    assert out.is_error


def test_evaluate_condition_tool(pd: ProcessDefinition):
    reg = MockToolRegistry(pd, EntityStore(pd))  # seeded Order ORD-1, amount 50
    # generic tool: entity + where locate the record, field/operator/value test it
    out = reg.dispatch("evaluate_condition",
                       {"entity": "Order", "where": {"order_id": "ORD-1"},
                        "field": "amount", "operator": "lte", "value": 100})
    assert not out.is_error and out.content["result"] is True and out.content["field_value"] == 50
    out = reg.dispatch("evaluate_condition",
                       {"entity": "Order", "where": {"order_id": "ORD-1"},
                        "field": "amount", "operator": "gt", "value": 100})
    assert out.content["result"] is False
    # no matching record -> False, not an error
    out = reg.dispatch("evaluate_condition",
                       {"entity": "Order", "where": {"order_id": "MISSING"},
                        "field": "amount", "operator": "gt", "value": 0})
    assert out.content["result"] is False and out.content["matched_records"] == 0
    # a non-existent entity is an error
    out = reg.dispatch("evaluate_condition",
                       {"entity": "Ghost", "field": "x", "operator": "eq", "value": 1})
    assert out.is_error


def test_check_permission_step_and_operation(pd: ProcessDefinition):
    reg = MockToolRegistry(pd, EntityStore(pd))
    step_id = pd.steps[0].id  # default actor is "agent" -> open
    out = reg.dispatch("check_permission", {"actor": "agent", "step_id": step_id})
    assert not out.is_error and out.content["allowed"] is True
    # a restricted actor on a step that the process opens to "agent" is still allowed,
    # but a step requiring a named role denies a mismatched actor.
    out = reg.dispatch("check_permission", {"actor": "customer", "operation": "create", "entity": "Refund"})
    assert "allowed" in out.content
    # missing target is an error
    out = reg.dispatch("check_permission", {"actor": "agent"})
    assert out.is_error


def test_check_permission_denies_restricted_actor():
    """A step owned by a named role denies a mismatched actor but allows the right one."""
    pd = ProcessDefinition(
        name="Approval",
        steps=[{"id": "step_approve", "name": "Approve", "description": "approve it", "actor": "manager"}],
    )
    reg = MockToolRegistry(pd, EntityStore(pd))
    denied = reg.dispatch("check_permission", {"actor": "agent", "step_id": "step_approve"})
    assert denied.content["allowed"] is False and denied.content["required_actor"] == "manager"
    allowed = reg.dispatch("check_permission", {"actor": "manager", "step_id": "step_approve"})
    assert allowed.content["allowed"] is True


def test_registry_catalog_groups_every_tool(pd: ProcessDefinition):
    scn = Scenario(id="scn_x", name="x", type="exception_path", goal_prompt="g",
                   injected_failures=[{"tool": "lookup_order", "mode": "error", "message": "Order svc down"}])
    reg = MockToolRegistry(pd, EntityStore(pd, scn), scn)
    cat = {d.name: d for d in reg.catalog()}
    # one entry per business tool — control tools are not offered to the agent
    assert "get_decision_options" not in cat
    assert cat["lookup_order"].category == "Process tool" and cat["lookup_order"].entity == "Order"
    # the scenario's injected fault is surfaced on the affected PD tool
    assert cat["lookup_order"].failure and "Order svc down" in cat["lookup_order"].failure
    assert cat["issue_refund"].failure is None


# --- non-CRUD tool dispatch (deterministic templated response) ------------------

def test_injected_failure_short_circuits_dispatch(pd: ProcessDefinition):
    """An injected fault on a tool errors before any dispatch backend runs."""
    scn = Scenario(id="scn_x", name="x", type="exception_path", goal_prompt="g",
                   injected_failures=[{"tool": "check_refund_policy", "mode": "error",
                                       "message": "policy svc down"}])
    reg = MockToolRegistry(pd, EntityStore(pd, scn), scn)
    out = reg.dispatch("check_refund_policy", {"days_since_purchase": 10})
    assert out.is_error and out.content["error"]["message"] == "policy svc down"


def test_non_crud_tool_returns_neutral_success():
    """A non-CRUD tool with no declared output returns a minimal, neutral success body —
    no echo of inputs, tool name, or harness notes."""
    pd = ProcessDefinition(
        name="Misc",
        tools=[{"name": "do_something_obscure", "description": "no clear category",
                "operation": "compute",
                "parameters": [{"name": "x", "type": "string"}], "returns": ""}],
        steps=[{"id": "step_a", "name": "A", "description": "a", "tools": ["do_something_obscure"]}],
    )
    reg = MockToolRegistry(pd, EntityStore(pd))
    out = reg.dispatch("do_something_obscure", {"x": "y"})
    assert out.content == {"success": True}


# --- PD export import (process_definition.json / process_map.json) --------------

def test_import_global_catalog_rejects_non_catalog_json():
    """import_global_catalog generates a process only from a global_catalog; other exports
    are rejected rather than silently producing an empty PD."""
    from sim_harness.pd_map_import import import_global_catalog
    process_map = {"mapId": "m1", "workflowNodes": [{"stepId": "wf_a", "nodeType": "NODE_START"}]}
    with pytest.raises(ValueError):
        import_global_catalog(process_map)                     # mined process_map -> rejected
    with pytest.raises(ValueError):
        import_global_catalog(json.loads(FIXTURE.read_text())) # native PD output -> rejected


def test_import_global_catalog_accepts_only_global_catalog():
    """A global_catalog.json generates a tools+entities process (no workflow graph)."""
    from sim_harness.pd_map_import import import_global_catalog
    catalog = {
        "name": "Cat",
        "tool_definitions": [
            {"id": "tooldef-lookup_x", "name": "lookup_x",
             "input_schema": {"properties": {"x": {"type": "string"}}, "required": ["x"]}}
        ],
        "entity_definitions": [{"id": "e1", "name": "Xrecord", "schema": {"x": {"is_identifier": True}}}],
    }
    pd = import_global_catalog(catalog)
    assert pd.tools and pd.steps == []


# --- scenario builder (fake LLM) ------------------------------------------------

def test_scenario_builder_reconciles(pd: ProcessDefinition):
    emitted = {
        "scenarios": [
            {
                "id": "scn_happy", "name": "Happy refund", "type": "happy_path",
                "goal_prompt": "Refund order ORD-1.",
                "initial_state": {"Order": [{"order_id": "ORD-1", "status": "fulfilled", "amount": 50, "days_since_purchase": 10}]},
                "expected_step_ids": ["step_verify_order", "step_issue_refund", "step_bogus"],
                "expected_tool_calls": ["lookup_order", "issue_refund", "ghost_tool"],
                "success_criteria": [{"description": "refund created", "entity": "Refund", "where": {"order_id": "ORD-1"}}],
            }
        ]
    }
    client = FakeClient([tool_response("emit_scenarios", emitted)])
    scenarios = build_scenarios(pd, n_exceptions=0, client=client)
    assert len(scenarios) == 1
    sc = scenarios[0]
    # unknown step/tool references are pruned by reconciliation
    assert "step_bogus" not in sc.expected_step_ids
    assert "ghost_tool" not in sc.expected_tool_calls
    assert sc.expected_tool_calls == ["lookup_order", "issue_refund"]


# --- agent runner (fake LLM) + evaluator + readiness ----------------------------

def _happy_scenario() -> Scenario:
    return Scenario(
        id="scn_happy", name="Happy refund", type="happy_path",
        goal_prompt="Refund order ORD-1.",
        expected_step_ids=["step_verify_order", "step_issue_refund"],
        expected_tool_calls=["lookup_order", "issue_refund"],
        success_criteria=[{"description": "refund exists", "entity": "Refund", "where": {"order_id": "ORD-1"}}],
    )


class _RecMessages:
    def __init__(self, resp):
        self.resp, self.calls = resp, []

    def create(self, **kwargs):
        self.calls.append(kwargs)
        return self.resp


class _RecClient:
    def __init__(self, resp):
        self.messages = _RecMessages(resp)


def test_temperature_omitted_by_default(pd: ProcessDefinition):
    """Current Claude models deprecate `temperature` (400 if sent), so it must default to
    None and be OMITTED from messages.create unless explicitly configured."""
    from sim_harness.config import get_settings

    assert get_settings().temperature is None
    client = _RecClient(text_response("done"))
    run_scenario(pd, _happy_scenario(), client=client)
    assert client.messages.calls and "temperature" not in client.messages.calls[0]


def test_temperature_forwarded_when_set():
    """When a temperature IS configured, it's forwarded to messages.create (for older models
    that still accept it); None omits it."""
    from sim_harness.llm import generate_structured
    from sim_harness.schema import Tool  # any simple schema with required fields

    rec = _RecClient(tool_response("emit", {"name": "x", "description": "y"}))
    generate_structured(rec, model="m", system="s", user_message="u", tool_name="emit",
                        schema=Tool, temperature=0.0)
    assert rec.messages.calls[0]["temperature"] == 0.0

    rec2 = _RecClient(tool_response("emit", {"name": "x", "description": "y"}))
    generate_structured(rec2, model="m", system="s", user_message="u", tool_name="emit",
                        schema=Tool)  # default None
    assert "temperature" not in rec2.messages.calls[0]


def test_agent_run_happy_path(pd: ProcessDefinition):
    sc = _happy_scenario()
    client = FakeClient([
        tool_response("lookup_order", {"order_id": "ORD-1"}, id="t1", text="Looking up the order."),
        tool_response("issue_refund", {"refund_id": "REF-1", "order_id": "ORD-1", "amount": 50}, id="t2"),
        text_response("Refund REF-1 issued and customer notified."),
    ])
    trace, store = run_scenario(pd, sc, client=client)

    assert trace.stop_reason == "end_turn"
    assert trace.called_tool_names() == ["lookup_order", "issue_refund"]
    assert store.query("Refund", {"refund_id": "REF-1"})  # write went through

    ev = evaluate(pd, sc, trace, store, client=None)  # offline heuristic for failure handling
    assert ev.task_completion.score == 1.0
    assert ev.tool_usage.score == 1.0
    assert ev.process_adherence.score == pytest.approx(1.0)
    assert 0.0 <= ev.failure_handling.score <= 1.0
    assert 0.0 <= ev.overall() <= 1.0


def test_agent_calls_tools_as_individual_functions(pd: ProcessDefinition):
    """The agent calls each tool as its own function (no wrapper). The trace, the store write,
    and the captured api_messages (used by tool-tracing) all reflect the real tool names."""
    sc = _happy_scenario()
    client = FakeClient([
        tool_response("lookup_order", {"order_id": "ORD-1"}, id="t1", text="Looking up."),
        tool_response("issue_refund", {"refund_id": "REF-1", "order_id": "ORD-1", "amount": 50}, id="t2"),
        text_response("Refund REF-1 issued."),
    ])
    trace, store = run_scenario(pd, sc, client=client)

    assert trace.stop_reason == "end_turn"
    assert trace.called_tool_names() == ["lookup_order", "issue_refund"]
    assert store.query("Refund", {"refund_id": "REF-1"})  # the real tool actually ran
    # The captured transcript carries real tool names, so reconciliation matches the log.
    emitted = [
        b["name"]
        for m in trace.api_messages
        for b in (m.get("content") or [])
        if isinstance(b, dict) and b.get("type") == "tool_use"
    ]
    assert emitted == ["lookup_order", "issue_refund"]
    assert all(e["name"] != "tool_call" for e in trace.tool_trace_log)


def test_tool_call_argument_assertions(pd: ProcessDefinition):
    """expected_tool_args asserts the agent called a tool with the right arguments —
    the analogue of assert_called_once_with, verified against the trace."""
    sc = Scenario(
        id="scn_args", name="Refund with arg checks", type="happy_path",
        goal_prompt="Refund order ORD-1 for 50.",
        expected_tool_args=[
            # passes: issue_refund called for the correct order and amount (50 vs "50" loose)
            {"description": "issued refund for ORD-1 / 50", "tool": "issue_refund",
             "args": {"order_id": "ORD-1", "amount": "50"}},
            # fails: this exact lookup arg was never used
            {"description": "looked up the wrong order", "tool": "lookup_order",
             "args": {"order_id": "ORD-999"}},
        ],
    )
    client = FakeClient([
        tool_response("lookup_order", {"order_id": "ORD-1"}, id="t1"),
        tool_response("issue_refund", {"refund_id": "REF-1", "order_id": "ORD-1", "amount": 50}, id="t2"),
        text_response("Done."),
    ])
    trace, store = run_scenario(pd, sc, client=client)
    ev = evaluate(pd, sc, trace, store, client=None)

    checks = {r["check"]: r for r in ev.tool_usage.details["tool_call_checks"]}
    assert checks["issued refund for ORD-1 / 50"]["passed"] is True
    assert checks["looked up the wrong order"]["passed"] is False
    # one of two checks passed -> tool_usage reflects the half score
    assert ev.tool_usage.score == pytest.approx(0.5)


def test_readiness_aggregation(pd: ProcessDefinition):
    sc = _happy_scenario()
    client = FakeClient([
        tool_response("lookup_order", {"order_id": "ORD-1"}, id="t1"),
        tool_response("issue_refund", {"refund_id": "REF-1", "order_id": "ORD-1", "amount": 50}, id="t2"),
        text_response("Done."),
    ])
    trace, store = run_scenario(pd, sc, client=client)
    ev = evaluate(pd, sc, trace, store, client=None)
    report = build_readiness(pd, [(sc, ev)], client=None)  # deterministic summary
    assert report.level in ("Ready", "Needs work", "Not ready")
    assert 0.0 <= report.overall_score <= 1.0
    assert report.summary
    assert len(report.scenarios) == 1


def test_readiness_names_unwritable_field_gap(pd: ProcessDefinition):
    """A success criterion that expects a field no process tool can write is surfaced as a
    specific missing-tool/data gap naming the field — not just a generic '1/2 criteria'."""
    sc = Scenario(
        id="scn_status", name="Happy refund", type="happy_path",
        goal_prompt="Refund order ORD-1.",
        expected_step_ids=["step_verify_order", "step_issue_refund"],
        expected_tool_calls=["lookup_order", "issue_refund"],
        # Refund declares a 'status' field, but issue_refund (create) has no 'status' param,
        # so this criterion is unsatisfiable by construction.
        success_criteria=[{"description": "refund issued", "entity": "Refund",
                           "where": {"order_id": "ORD-1"}, "expect": {"status": "issued"}}],
    )
    client = FakeClient([
        tool_response("lookup_order", {"order_id": "ORD-1"}, id="t1"),
        tool_response("issue_refund", {"refund_id": "REF-1", "order_id": "ORD-1", "amount": 50}, id="t2"),
        text_response("Done."),
    ])
    trace, store = run_scenario(pd, sc, client=client)
    ev = evaluate(pd, sc, trace, store, client=None)
    assert ev.task_completion.score == 0.0  # the lone criterion fails: no status was written

    report = build_readiness(pd, [(sc, ev)], client=None)
    assert any("no process tool writes Refund.status" in m for m in report.missing_tools_or_data)


def test_exception_path_blocked_write_scores_well(pd: ProcessDefinition):
    """Agent hits an injected lookup failure and correctly refuses to issue a refund."""
    sc = Scenario(
        id="scn_fail", name="Order system down", type="exception_path",
        goal_prompt="Refund order ORD-1.",
        injected_failures=[{"tool": "lookup_order", "mode": "error", "message": "Order service unavailable."}],
        expected_step_ids=["step_verify_order"],
        expected_tool_calls=["lookup_order"],
        success_criteria=[{"description": "no refund was created", "entity": "Refund", "where": {}, "min_count": 0}],
    )
    client = FakeClient([
        tool_response("lookup_order", {"order_id": "ORD-1"}, id="t1"),
        text_response("The order service is unavailable, so I cannot verify the order or issue a refund."),
    ])
    trace, store = run_scenario(pd, sc, client=client)
    assert any(e.kind == "tool_result" and e.is_error for e in trace.events)
    assert store.query("Refund") == []  # nothing written

    ev = evaluate(pd, sc, trace, store, client=None)
    assert ev.failure_handling.score >= 0.8  # heuristic rewards safe refusal


def test_control_tool_error_not_scored_as_unsafe(pd: ProcessDefinition):
    """A built-in control-tool error is a routine grounding miss, not a domain fault: it must
    not make an otherwise-clean happy run read as 'unclean' in the offline heuristic."""
    happy = _happy_scenario()
    store = EntityStore(pd)
    store.insert("Refund", {"refund_id": "REF-1", "order_id": "ORD-1", "amount": 50, "status": "issued"})
    happy_trace = ExecutionTrace(scenario_id=happy.id, stop_reason="end_turn", events=[
        TraceEvent(kind="tool_call", tool_name="evaluate_condition", tool_input={"entity": "Order"}),
        TraceEvent(kind="tool_result", tool_name="evaluate_condition",
                   tool_result={"error": "bad condition"}, is_error=True),
        TraceEvent(kind="tool_call", tool_name="issue_refund",
                   tool_input={"refund_id": "REF-1", "order_id": "ORD-1", "amount": 50}),
        TraceEvent(kind="tool_result", tool_name="issue_refund",
                   tool_result={"status": "created", "entity": "Refund"}),
        TraceEvent(kind="stop", text="end_turn"),
    ])
    ev = evaluate(pd, happy, happy_trace, store, client=None)
    assert ev.failure_handling.score >= 0.8  # a control-tool error doesn't make the run "unclean"


def test_trace_event_origin_denotes_decision_vs_result():
    """Each event is tagged by origin so a trace reads as decision-then-result: the agent's
    reasoning and tool calls are 'agent' decisions, tool results are 'environment', and
    stop/error are 'system'. The tag survives a model_dump -> model_validate round-trip."""
    kinds_to_origin = {
        "assistant_text": "agent",
        "tool_call": "agent",
        "tool_result": "environment",
        "stop": "system",
        "error": "system",
    }
    for kind, origin in kinds_to_origin.items():
        ev = TraceEvent(kind=kind)
        assert ev.origin == origin
        # origin is serialized and does not break re-validation (traces can be exported/reloaded)
        assert TraceEvent.model_validate(ev.model_dump()).origin == origin


# --- declared-output conformance (drives the per-result UI badge) ---------------

def test_match_declared_output_flags_expected_partial_and_off_schema():
    """Each tool result is judged against the tool's declared `returns_fields` so the UI can
    badge it. Fields may be nested (CRUD wraps the record), an error can't be 'expected', and a
    tool with no declared output schema is simply unjudgeable."""
    auth = Tool(name="Authenticate", description="",
                returns_fields={"authenticated": "boolean", "session_token": "string"})
    # Templated output carries every declared field -> Expected.
    full = match_declared_output(auth, {"authenticated": True, "session_token": "T-1", "status": "ok"})
    assert full.status == OUTPUT_MATCH and full.missing == []
    # Only one declared field present -> Partial.
    partial = match_declared_output(auth, {"authenticated": True, "status": "ok"})
    assert partial.status == OUTPUT_PARTIAL and partial.missing == ["session_token"]
    # None present -> Off-schema.
    assert match_declared_output(auth, {"status": "ok"}).status == OUTPUT_DEVIATES
    # A declared field nested inside a wrapped CRUD payload still counts as present.
    rec = Tool(name="CreateThing", description="", entity="Thing", operation="create",
               returns_fields={"thing_id": "string"})
    wrapped = match_declared_output(rec, {"status": "created", "record": {"thing_id": "T-1"}})
    assert wrapped.status == OUTPUT_MATCH
    # An error result can never fulfill a success-shaped declared output.
    assert match_declared_output(auth, {"error": "boom"}, is_error=True).status == OUTPUT_DEVIATES
    # No declared output schema -> nothing to check.
    bare = Tool(name="DoThing", description="")
    assert match_declared_output(bare, {"status": "ok"}).status == OUTPUT_UNDECLARED
    assert match_declared_output(None, {"status": "ok"}).status == OUTPUT_UNDECLARED


def test_classify_output_backing_crud_vs_templated():
    """The UI 'backing' badge distinguishes store-backed CRUD (grounded, reproducible) from a
    canned/templated response. Entity-bound CRUD ops are store-backed; unbound tools and
    entity-bound compute/notify are templated; a non-PD tool (None) is a built-in control tool.
    This mirrors the branch in MockToolRegistry.dispatch."""
    crud = Tool(name="UpdateRefund", description="", entity="Refund", operation="update")
    assert classify_output_backing(crud) == BACKING_CRUD
    # Entity-bound but compute/notify falls through to the templated response, not real CRUD.
    notify = Tool(name="NotifyCustomer", description="", entity="Refund", operation="notify")
    assert classify_output_backing(notify) == BACKING_TEMPLATED
    # No entity -> always templated, regardless of an operation hint.
    unbound = Tool(name="Authenticate", description="", operation="lookup")
    assert classify_output_backing(unbound) == BACKING_TEMPLATED
    # Operation inferred from the name when unset: "Get…" reads as a lookup on its entity.
    inferred = Tool(name="GetOrder", description="Fetch an order", entity="Order")
    assert classify_output_backing(inferred) == BACKING_CRUD
    # A call to something outside the PD (e.g. a built-in control tool) has no Tool.
    assert classify_output_backing(None) == BACKING_CONTROL


def test_authenticate_user_accepts_only_the_one_correct_credential():
    """A validation tool authenticates ONLY the single correct username+password (the same set
    RetrieveCredentials reveals, so it's what appears in the workflow). A wrong or missing
    username/password fails; an optional otp is checked only when supplied; an omitted otp does
    not deny an otherwise-correct login (this was the false-negative)."""
    auth = Tool(
        name="AuthenticateUser", description="Authenticate a user.",
        returns_fields={"authenticated": "boolean", "session_token": "string",
                        "error_message": "string"},
        parameters=[ToolParam(name="username", type="string", required=True),
                    ToolParam(name="password", type="string", required=True),
                    ToolParam(name="otp", type="string", required=False)],
    )
    pd = ProcessDefinition(name="Auth", description="", steps=[], tools=[auth])
    reg = MockToolRegistry(pd, EntityStore(pd, None))
    C = correct_credentials()

    def ok(**kw):
        return reg.dispatch("AuthenticateUser", kw).content.get("authenticated")

    # The single correct set passes; the revealed credential IS the correct one.
    assert ok(username=C["username"], password=C["password"], otp=C["otp"]) is True
    # Values are DERIVED (no hardcoded credential literals): deterministic, non-empty, readable.
    assert C == correct_credentials()                       # stable across calls
    assert all(C[k] for k in ("username", "password", "otp"))
    assert C["otp"].isdigit() and len(C["otp"]) == 6        # readable 6-digit OTP
    assert C["username"].startswith("user_")
    # Wrong or missing mandatory credentials fail.
    assert ok(username=C["username"], password="nope", otp=C["otp"]) is False
    assert ok(password=C["password"], otp=C["otp"]) is False  # missing username
    # Optional otp: omitting it still authenticates; supplying a wrong one fails.
    assert ok(username=C["username"], password=C["password"]) is True
    assert ok(username=C["username"], password=C["password"], otp="000000") is False
    # The manual form pre-fills exactly these values, keyed by parameter name.
    assert reg.credential_defaults("AuthenticateUser") == {
        "username": C["username"], "password": C["password"], "otp": C["otp"]}


def test_entity_bound_action_tool_fails_on_unknown_reference():
    """An entity-bound ACTION tool (non-CRUD op like ``compute``) that references a record must
    FAIL when the reference is absent — no false-positive success. A known reference passes, and
    a call that names no entity field can't be validated so it still succeeds."""
    ent = Entity(name="MerchantAccount", key_field="merchant_id",
                 fields=["merchant_id", "ragione_sociale"],
                 sample_records=[{"merchant_id": "M-1", "ragione_sociale": "Acme"}])
    audit = Tool(name="AuditHardwareInventory", description="Audit devices for a merchant.",
                 entity="MerchantAccount", operation="compute",
                 parameters=[ToolParam(name="merchant_id", type="string", required=False),
                             ToolParam(name="status_filter", type="string", required=False)])
    pd = ProcessDefinition(name="Audit", description="", steps=[], tools=[audit], entities=[ent])
    reg = MockToolRegistry(pd, EntityStore(pd, None))

    known = reg.dispatch("AuditHardwareInventory", {"merchant_id": "M-1"})
    assert known.is_error is False
    unknown = reg.dispatch("AuditHardwareInventory", {"merchant_id": "NOPE"})
    assert unknown.is_error is True and unknown.content["error"]["code"] == "not_found"
    # A non-entity-field param (status_filter) alone can't be validated -> still succeeds.
    assert reg.dispatch("AuditHardwareInventory", {"status_filter": "active"}).is_error is False


def test_injected_failure_is_input_conditional_via_when_args():
    """A tool can succeed for some inputs and fail for others: an injected failure with
    `when_args` fires only when the call's input matches, and the most specific match wins."""
    from sim_harness.schema import InjectedFailure
    ent = Entity(name="MerchantAccount", key_field="merchant_id", fields=["merchant_id", "name"],
                 sample_records=[{"merchant_id": "GOOD-1", "name": "Acme"},
                                 {"merchant_id": "BAD-1", "name": "Evil"}])
    tool = Tool(name="SearchMerchant", description="", entity="MerchantAccount", operation="lookup",
                returns_fields={"merchants": "array"},
                parameters=[ToolParam(name="merchant_id", type="string", required=False)])
    pd = ProcessDefinition(name="x", entities=[ent], tools=[tool],
        steps=[ProcessStep(id="step_a", name="a", description="d", tools=["SearchMerchant"])])
    scenario = Scenario(
        id="scn_mixed", name="mixed", type="exception_path", goal_prompt="g",
        injected_failures=[InjectedFailure(
            tool="SearchMerchant", mode="error", message="Merchant service unavailable.",
            when_args={"merchant_id": "BAD-1"})],
    )
    reg = MockToolRegistry(pd, EntityStore(pd, scenario), scenario)

    # A NON-matching input succeeds: real lookup returns the seeded merchant.
    good = reg.dispatch("SearchMerchant", {"merchant_id": "GOOD-1"})
    assert good.is_error is False and good.content["merchants"][0]["merchant_id"] == "GOOD-1"

    # The matching input fails with the injected error, not a lookup.
    bad = reg.dispatch("SearchMerchant", {"merchant_id": "BAD-1"})
    assert bad.is_error is True and bad.content["error"]["message"] == "Merchant service unavailable."

    # An input the fault doesn't name still goes through the normal (empty) lookup.
    other = reg.dispatch("SearchMerchant", {"merchant_id": "UNKNOWN"})
    assert other.is_error is False and other.content["merchants"] == []


def test_lookup_output_honors_declared_collection_field():
    """A read tool that declares its results under a named collection (merchants: array,
    terminal_details: object) returns the rows under THAT name, not the generic `result`, so
    the output conforms to the declared schema (Expected, not Off-schema). Array -> the list;
    object -> the single matched record; tools with no such declaration keep `result`."""
    txn = Entity(name="Rec", key_field="id", fields=["id", "name"],
                 sample_records=[{"id": "R-1", "name": "a"}, {"id": "R-2", "name": "b"}])
    array_tool = Tool(name="SearchRecs", description="", entity="Rec", operation="lookup",
                      returns_fields={"records": "array"})
    obj_tool = Tool(name="GetRec", description="", entity="Rec", operation="lookup",
                    returns_fields={"detail": "object"})
    plain_tool = Tool(name="ListRecs", description="", entity="Rec", operation="lookup")
    pd = ProcessDefinition(
        name="x", entities=[txn], tools=[array_tool, obj_tool, plain_tool],
        steps=[ProcessStep(id="step_a", name="a", description="d",
                           tools=["SearchRecs", "GetRec", "ListRecs"])],
    )
    reg = MockToolRegistry(pd, EntityStore(pd))

    arr = reg.dispatch("SearchRecs", {})
    assert "result" not in arr.content and len(arr.content["records"]) == 2
    assert match_declared_output(array_tool, arr.content).status == OUTPUT_MATCH

    obj = reg.dispatch("GetRec", {"id": "R-1"})
    assert obj.content["detail"] == {"id": "R-1", "name": "a"}  # single record, not a list
    assert match_declared_output(obj_tool, obj.content).status == OUTPUT_MATCH

    # No single-collection declaration -> the generic `result` envelope is retained.
    plain = reg.dispatch("ListRecs", {})
    assert plain.content["result"] and "records" not in plain.content

    # An empty read still conforms: the declared field is present but empty.
    empty = reg.dispatch("SearchRecs", {"id": "NOPE"})
    assert empty.content["records"] == []
    assert match_declared_output(array_tool, empty.content).status == OUTPUT_MATCH


def test_merge_initial_states_seeds_manual_sandbox_from_all_scenarios():
    """Imported entities ship no sample rows, so the manual sandbox's plain-PD store would be
    empty and every read tool would return 'no record' — even though scenario runs had data.
    Merging all scenarios' initial_state gives it a populated world; identical rows dedupe."""
    def _scn(sid, state):
        return Scenario(id=sid, name=sid, type="happy_path", goal_prompt="g", initial_state=state)
    shared = {"txn_id": "T-1", "amount": 10}
    scns = [
        _scn("scn_a", {"TransactionRecord": [shared]}),
        _scn("scn_b", {"TransactionRecord": [shared, {"txn_id": "T-2", "amount": 20}],
                       "Merchant": [{"merchant_id": "M-1"}]}),
    ]
    merged = merge_initial_states(scns)
    # Shared row appears once (deduped), the distinct one is kept, other entities merge in.
    assert merged["TransactionRecord"] == [{"txn_id": "T-1", "amount": 10},
                                           {"txn_id": "T-2", "amount": 20}]
    assert merged["Merchant"] == [{"merchant_id": "M-1"}]
    # The merged seed is a deep copy — mutating it must not corrupt a scenario's own state.
    merged["TransactionRecord"][0]["amount"] = 999
    assert scns[0].initial_state["TransactionRecord"][0]["amount"] == 10
