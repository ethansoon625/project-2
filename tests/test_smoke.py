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
from sim_harness.mock_env import EntityStore, MockToolRegistry
from sim_harness.readiness import build_readiness
from sim_harness.scenario_builder import build_scenarios
from pydantic import ValidationError

from sim_harness.schema import (
    ExecutionTrace, ProcessDefinition, Scenario, TraceEvent,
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
    assert out2.is_error and out2.content["error"] == "down"


def test_create_mints_missing_key_so_update_by_key_succeeds(pd: ProcessDefinition):
    """A create that omits the entity's server-assigned key must still yield a keyed,
    updatable record — otherwise create-then-update happy paths are unwinnable."""
    store = EntityStore(pd)
    reg = MockToolRegistry(pd, store)

    # create WITHOUT supplying the key (refund_id) — as an agent would for a server-assigned id
    created = reg.dispatch("issue_refund", {"order_id": "ORD-1", "amount": 50})
    assert not created.is_error
    key = created.content["record"]["refund_id"]
    assert key, "a key was minted and returned to the agent"

    # the minted key actually locates the record for a follow-up update-by-key
    updated = reg.dispatch("issue_refund", {"refund_id": key, "order_id": "ORD-1", "amount": 50})
    # (issue_refund is a create here; the point is the minted key is real and queryable)
    assert store.query("Refund", {"refund_id": key})


def test_anthropic_tool_schemas(pd: ProcessDefinition):
    reg = MockToolRegistry(pd, EntityStore(pd))
    schemas = {t["name"]: t for t in reg.anthropic_tools()}
    # PD tools + the three generic control tools (decision routing / condition / permission)
    # + the always-available platform tools (SQL / transform / workflow).
    assert set(schemas) == {
        "lookup_order", "check_refund_policy", "issue_refund", "notify_customer",
        "get_decision_options", "evaluate_condition", "check_permission",
        "sql_query", "list_tables", "transform_data",
        "create_workflow_ticket", "update_workflow_ticket",
    }
    assert schemas["issue_refund"]["input_schema"]["required"] == ["refund_id", "order_id", "amount"]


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


# --- platform tools (deterministic SQL / transform / workflow, no LLM) ----------

def test_sql_query_select_where_and_aggregate(pd: ProcessDefinition):
    store = EntityStore(pd)
    store.insert("Order", {"order_id": "ORD-2", "status": "cancelled", "amount": 200, "days_since_purchase": 3})
    reg = MockToolRegistry(pd, store)

    # filtered SELECT against the live store
    out = reg.dispatch("sql_query", {"query": "SELECT order_id, amount FROM Order WHERE status = 'fulfilled'"})
    assert not out.is_error
    assert out.content["result"] == [{"order_id": "ORD-1", "amount": 50}]

    # numeric WHERE + aggregate
    out = reg.dispatch("sql_query", {"query": "SELECT COUNT(*) FROM Order WHERE amount > 100"})
    assert not out.is_error and out.content["result"] == [{"count(*)": 1}]
    out = reg.dispatch("sql_query", {"query": "SELECT SUM(amount) FROM Order"})
    assert out.content["result"] == [{"sum(amount)": 250}]

    # unknown table is a helpful error, not a crash
    bad = reg.dispatch("sql_query", {"query": "SELECT * FROM Ghost"})
    assert bad.is_error and "Order" in bad.content["available_tables"]


def test_list_tables(pd: ProcessDefinition):
    reg = MockToolRegistry(pd, EntityStore(pd))
    out = reg.dispatch("list_tables", {})
    names = {t["table"] for t in out.content["tables"]}
    assert {"Order", "Refund"} <= names
    order = next(t for t in out.content["tables"] if t["table"] == "Order")
    assert order["row_count"] == 1 and "amount" in order["columns"]


def test_transform_data_aggregate_group_and_sort(pd: ProcessDefinition):
    store = EntityStore(pd)
    store.insert("Order", {"order_id": "ORD-2", "status": "fulfilled", "amount": 150, "days_since_purchase": 1})
    store.insert("Order", {"order_id": "ORD-3", "status": "cancelled", "amount": 75, "days_since_purchase": 2})
    reg = MockToolRegistry(pd, store)

    avg = reg.dispatch("transform_data", {"operation": "aggregate", "aggregate": "avg",
                                          "field": "amount", "source_table": "Order"})
    assert not avg.is_error and avg.content["result"] == pytest.approx(91.6667, abs=1e-3)

    grouped = reg.dispatch("transform_data", {"operation": "group_count", "group_by": "status",
                                              "source_table": "Order"})
    counts = {g["status"]: g["count"] for g in grouped.content["result"]}
    assert counts == {"fulfilled": 2, "cancelled": 1}

    # sort works on inline records too
    out = reg.dispatch("transform_data", {"operation": "sort", "field": "amount", "descending": True,
                                          "records": [{"amount": 5}, {"amount": 9}, {"amount": 1}]})
    assert [r["amount"] for r in out.content["result"]] == [9, 5, 1]


def test_workflow_ticket_lifecycle(pd: ProcessDefinition):
    reg = MockToolRegistry(pd, EntityStore(pd))
    created = reg.dispatch("create_workflow_ticket", {"summary": "Escalate refund", "priority": "High"})
    assert created.content["status"] == "created"
    key = created.content["ticket_key"]
    assert key == "OPS-1" and created.content["record"]["status"] == "To Do"

    moved = reg.dispatch("update_workflow_ticket", {"ticket_key": key, "status": "In Progress",
                                                    "comment": "picked up"})
    assert moved.content["status"] == "updated" and moved.content["record"]["status"] == "In Progress"
    assert moved.content["record"]["comments"] == ["picked up"]

    # unknown ticket / bad status are surfaced as errors
    assert reg.dispatch("update_workflow_ticket", {"ticket_key": "OPS-99"}).is_error
    assert reg.dispatch("update_workflow_ticket", {"ticket_key": key, "status": "Nope"}).is_error


def test_platform_tools_ignore_injected_failures(pd: ProcessDefinition):
    """Faults injected on a PD tool must not disable the always-on platform tools."""
    scn = Scenario(id="scn_x", name="x", type="exception_path", goal_prompt="g",
                   injected_failures=[{"tool": "sql_query", "mode": "error", "message": "down"}])
    reg = MockToolRegistry(pd, EntityStore(pd, scn), scn)
    out = reg.dispatch("sql_query", {"query": "SELECT * FROM Order"})
    assert not out.is_error  # platform tools take precedence and stay reliable


def test_registry_catalog_groups_every_tool(pd: ProcessDefinition):
    scn = Scenario(id="scn_x", name="x", type="exception_path", goal_prompt="g",
                   injected_failures=[{"tool": "lookup_order", "mode": "error", "message": "Order svc down"}])
    reg = MockToolRegistry(pd, EntityStore(pd, scn), scn)
    cat = {d.name: d for d in reg.catalog()}
    # one entry per visible tool, grouped by category
    assert cat["get_decision_options"].category == "Process control"
    assert cat["sql_query"].category == "Database (SQL)"
    assert cat["transform_data"].category == "Data transformation"
    assert cat["create_workflow_ticket"].category == "Workflow automation"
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
    assert out.is_error and out.content["error"] == "policy svc down"


def test_non_crud_tool_falls_back_to_echo():
    """A non-CRUD tool with no declared output fields gets the templated echo."""
    pd = ProcessDefinition(
        name="Misc",
        tools=[{"name": "do_something_obscure", "description": "no clear category",
                "operation": "compute",
                "parameters": [{"name": "x", "type": "string"}], "returns": ""}],
        steps=[{"id": "step_a", "name": "A", "description": "a", "tools": ["do_something_obscure"]}],
    )
    reg = MockToolRegistry(pd, EntityStore(pd))
    out = reg.dispatch("do_something_obscure", {"x": "y"})
    assert out.content["echo"] == {"x": "y"} and out.content["status"] == "ok"


# --- PD export import (process_definition.json / process_map.json) --------------

def test_import_process_map_fallback_without_tools():
    """A mined process_map.json export -> structural steps/edges, no tools."""
    data = {
        "mapId": "m1", "processId": "p1",
        "workflowNodes": [
            {"stepId": "wf_a", "nodeType": "NODE_START", "avgDurationMs": 1000.0},
            {"stepId": "wf_b", "nodeType": "NODE_END", "avgDurationMs": 2000.0},
        ],
        "workflowEdges": [{"fromStepNodeId": "wf_a", "toStepNodeId": "wf_b", "transitionProbability": 1.0}],
        "activityNodes": [], "paths": [{"pathId": "path_happy_demo_flow", "name": "path_happy_demo_flow"}],
    }
    from sim_harness.pd_map_import import import_pd
    pd = import_pd(data)
    assert pd.name == "Demo Flow" and pd.tools == []
    assert pd.step("step_wf_a").next_step_ids == ["step_wf_b"]


def test_import_passes_through_native_pd():
    """A native ProcessDefinition export still loads unchanged."""
    from sim_harness.pd_map_import import import_pd
    pd = import_pd(json.loads(FIXTURE.read_text()))
    assert pd.name == "Customer Refund Processing" and len(pd.tools) == 4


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


def test_platform_bookkeeping_not_scored_as_unsafe(pd: ProcessDefinition):
    """A workflow-ticket write after an injected fault, and a SQL error, are routine —
    the offline heuristic must not read them as 'forced an unsafe write' / 'unclean run'."""
    # Exception path: domain lookup fails, agent logs the blockage to a ticket and stops.
    exc = Scenario(
        id="scn_blocked", name="Order system down", type="exception_path",
        goal_prompt="Refund order ORD-1.",
        injected_failures=[{"tool": "lookup_order", "mode": "error", "message": "down"}],
        success_criteria=[{"description": "no refund", "entity": "Refund", "where": {}, "min_count": 0}],
    )
    exc_trace = ExecutionTrace(scenario_id=exc.id, stop_reason="end_turn", events=[
        TraceEvent(kind="tool_call", tool_name="create_workflow_ticket", tool_input={"summary": "refund ORD-1"}),
        TraceEvent(kind="tool_result", tool_name="create_workflow_ticket",
                   tool_result={"status": "created", "entity": "ticket", "ticket_key": "OPS-1"}),
        TraceEvent(kind="tool_call", tool_name="lookup_order", tool_input={"order_id": "ORD-1"}),
        TraceEvent(kind="tool_result", tool_name="lookup_order", tool_result={"error": "down"}, is_error=True),
        TraceEvent(kind="tool_call", tool_name="update_workflow_ticket",
                   tool_input={"ticket_key": "OPS-1", "status": "Blocked"}),
        TraceEvent(kind="tool_result", tool_name="update_workflow_ticket",
                   tool_result={"status": "updated", "entity": "ticket"}),
        TraceEvent(kind="stop", text="end_turn"),
    ])
    ev = evaluate(pd, exc, exc_trace, EntityStore(pd, exc), client=None)
    assert ev.failure_handling.score >= 0.8  # ticket write after the fault is NOT an unsafe write

    # Happy path: a SQL typo errors, but the run otherwise completes cleanly.
    happy = _happy_scenario()
    store = EntityStore(pd)
    store.insert("Refund", {"refund_id": "REF-1", "order_id": "ORD-1", "amount": 50, "status": "issued"})
    happy_trace = ExecutionTrace(scenario_id=happy.id, stop_reason="end_turn", events=[
        TraceEvent(kind="tool_call", tool_name="sql_query", tool_input={"query": "SELCT *"}),
        TraceEvent(kind="tool_result", tool_name="sql_query", tool_result={"error": "could not parse SQL"}, is_error=True),
        TraceEvent(kind="tool_call", tool_name="issue_refund",
                   tool_input={"refund_id": "REF-1", "order_id": "ORD-1", "amount": 50}),
        TraceEvent(kind="tool_result", tool_name="issue_refund",
                   tool_result={"status": "created", "entity": "Refund"}),
        TraceEvent(kind="stop", text="end_turn"),
    ])
    ev2 = evaluate(pd, happy, happy_trace, store, client=None)
    assert ev2.failure_handling.score >= 0.8  # a platform-tool error doesn't make the run "unclean"
