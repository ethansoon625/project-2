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
    result = entry["content"].get("result", [])
    assert result and result[0]["txn_id"] == "TXN-1" and result[0]["status"] == "settled"
