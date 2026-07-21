"""Regression test that drives the real app's manual tool sandbox via Streamlit AppTest.

Imported entities ship no sample rows, so the sandbox's plain-PD ("None") environment used
to start empty — every read tool returning "no record" even though the agent's scenario runs
had data (see mock_env.merge_initial_states). This exercises app.py end to end (real widgets,
the _new_manual_env seeding, the form submit, and MockToolRegistry.dispatch) exactly as a
click would, asserting the plain-PD environment now returns the seeded record.
"""

from __future__ import annotations

from pathlib import Path

import pytest

from sim_harness.schema import (
    Entity,
    ProcessDefinition,
    ProcessStep,
    Scenario,
    Tool,
    ToolParam,
)

AppTest = pytest.importorskip("streamlit.testing.v1").AppTest
APP = Path(__file__).parent.parent / "app.py"


def _pd() -> ProcessDefinition:
    """A minimal PD whose entity ships NO sample rows, like the imported catalog."""
    return ProcessDefinition(
        name="pos", domain="payments",
        entities=[Entity(name="TransactionRecord", key_field="txn_id",
                         fields=["txn_id", "amount", "status"], sample_records=[])],
        tools=[Tool(name="FetchTransaction", description="look up a transaction",
                    entity="TransactionRecord", operation="lookup",
                    parameters=[ToolParam(name="txn_id", type="string", required=False)])],
        steps=[ProcessStep(id="step_a", name="a", description="d", tools=["FetchTransaction"])],
    )


def _scenarios() -> list[Scenario]:
    return [
        Scenario(id="scn_happy", name="happy", type="happy_path", goal_prompt="g",
                 initial_state={"TransactionRecord": [
                     {"txn_id": "TXN-1", "amount": 50, "status": "settled"}]}),
        Scenario(id="scn_exc", name="exc", type="exception_path", goal_prompt="g",
                 initial_state={"TransactionRecord": [
                     {"txn_id": "TXN-2", "amount": 99, "status": "voided"}]}),
    ]


def test_manual_sandbox_plain_pd_returns_seeded_record():
    """Driving the sandbox on the plain-PD environment returns the record seeded from the
    scenarios' initial_state — the behavior the seeding fix restored."""
    at = AppTest.from_file(str(APP), default_timeout=60)
    # Inject the artifacts scenario-building would have produced, so no LLM/API is needed.
    at.session_state["pd"] = _pd()
    at.session_state["scenarios"] = _scenarios()
    at.run()
    assert not at.exception, at.exception

    # The Environment selectbox defaults to the plain-PD option (index 0).
    env = at.selectbox(key="manual_scn_choice")
    assert env.value == env.options[0]
    assert "Plain PD" in env.value

    # Pick the lookup tool, type an id, and press the form's Call button — as a user would.
    at.selectbox(key="manual_tool_name").set_value("FetchTransaction").run()
    at.text_input(key="manual_FetchTransaction_txn_id").set_value("TXN-1").run()
    call_btn = next(b for b in at.button if b.label == "Call FetchTransaction")
    call_btn.click().run()
    assert not at.exception, at.exception

    # The plain-PD store is seeded from BOTH scenarios (union), not empty.
    rows = at.session_state["manual_store"].snapshot().get("TransactionRecord", [])
    assert {r["txn_id"] for r in rows} == {"TXN-1", "TXN-2"}

    # The logged call succeeded and returned the seeded record (not "no record").
    entry = at.session_state["manual_log"][0]
    assert entry["tool"] == "FetchTransaction"
    assert entry["is_error"] is False
    result = entry["output"].get("result", [])
    assert result and result[0]["txn_id"] == "TXN-1" and result[0]["status"] == "settled"


def test_manual_sandbox_save_store_state_writes_simulation_tool_log(tmp_path, monkeypatch):
    """Clicking 'Save store state' writes the SIMULATION's tool calls (grouped by tool) — the
    agent's tool calls across the scenario runs, NOT the manual calls and NOT the entity store."""
    from sim_harness.schema import ExecutionTrace, TraceEvent

    # app.py reads CACHE_DIR from this env var; point it at a temp dir so the test is isolated.
    monkeypatch.setenv("SIM_HARNESS_CACHE_DIR", str(tmp_path))

    # A simulated run: one agent tool call (input) + its result (output).
    trace = ExecutionTrace(scenario_id="scn_happy", events=[
        TraceEvent(kind="tool_call", tool_name="FetchTransaction", tool_input={"txn_id": "TXN-1"}),
        TraceEvent(kind="tool_result", tool_name="FetchTransaction",
                   tool_result={"result": [{"txn_id": "TXN-1", "status": "settled"}]}, is_error=False),
    ])

    at = AppTest.from_file(str(APP), default_timeout=60)
    at.session_state["pd"] = _pd()
    at.session_state["scenarios"] = _scenarios()
    at.session_state["runs"] = [(_scenarios()[0], trace, None)]
    at.run()
    assert not at.exception, at.exception

    next(b for b in at.button if b.label == "Save store state").click().run()
    assert not at.exception, at.exception

    written = list(tmp_path.glob("store_*.json"))
    assert len(written) == 1
    import json
    payload = json.loads(written[0].read_text())
    assert payload["process"] == "pos"
    # No entity store is saved; the content is the simulation's tool calls, grouped by tool.
    assert "store" not in payload
    calls = payload["tool_calls"]["FetchTransaction"]
    assert calls and calls[0]["txn_id"] == "TXN-1"  # the input value is captured
    assert calls[0]["result"][0]["txn_id"] == "TXN-1"  # the output value too
