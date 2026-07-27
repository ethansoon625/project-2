"""Regression tests that drive the real app's manual tool sandbox via Streamlit AppTest.

The sandbox resolves a manual call STRICTLY against the per-tool value files under
``cache/tool_values/`` (see sim_harness.tool_value_cache): an exact recorded input replays its
recorded output, and nothing else resolves. These exercise app.py end to end (real widgets, the
_new_manual_env seeding, the form submit, the strict lookup) exactly as a click would:

* nothing is pre-filled or returned before that folder exists — in particular a validation
  tool's credential fields no longer autofill from live-derived secrets;
* with the folder built, the form offers the recorded input and the call replays its output;
* an edited input is a visible miss rather than a live-mock result.
"""

from __future__ import annotations

import json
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
from sim_harness.tool_value_cache import build_tool_value_cache, default_cache_dir

AppTest = pytest.importorskip("streamlit.testing.v1").AppTest
APP = Path(__file__).parent.parent / "app.py"


def _pd() -> ProcessDefinition:
    """A minimal PD whose entity ships NO sample rows, like the imported catalog.

    ``AuthenticateUser`` is a validation tool (a ``password`` parameter), so it drives the
    credential-autofill assertions.
    """
    return ProcessDefinition(
        name="pos", domain="payments",
        entities=[Entity(name="TransactionRecord", key_field="txn_id",
                         fields=["txn_id", "amount", "status"], sample_records=[])],
        tools=[
            Tool(name="FetchTransaction", description="look up a transaction",
                 entity="TransactionRecord", operation="lookup",
                 parameters=[ToolParam(name="txn_id", type="string", required=False)]),
            Tool(name="AuthenticateUser", description="log the user in",
                 parameters=[ToolParam(name="username", type="string"),
                             ToolParam(name="password", type="string")],
                 returns_fields={"authenticated": "boolean", "session_token": "string"}),
        ],
        steps=[ProcessStep(id="step_a", name="a", description="d",
                           tools=["FetchTransaction", "AuthenticateUser"])],
    )


def _scenarios() -> list[Scenario]:
    """Two scenarios seeding one record each, both referencing the PD's only step.

    ``expected_step_ids`` is what makes ``build_tool_value_cache`` record values for the step's
    tools — without it the scenarios reference no tools and no files are written.
    """
    return [
        Scenario(id="scn_happy", name="happy", type="happy_path", goal_prompt="g",
                 expected_step_ids=["step_a"],
                 initial_state={"TransactionRecord": [
                     {"txn_id": "TXN-1", "amount": 50, "status": "settled"}]}),
        Scenario(id="scn_exc", name="exc", type="exception_path", goal_prompt="g",
                 expected_step_ids=["step_a"],
                 initial_state={"TransactionRecord": [
                     {"txn_id": "TXN-2", "amount": 99, "status": "voided"}]}),
    ]


def _app(monkeypatch, cache_root) -> AppTest:
    """Boot the app with the harness cache pointed at ``cache_root`` and the artifacts that
    scenario-building would have produced, so no LLM/API is needed."""
    monkeypatch.setenv("SIM_HARNESS_CACHE_DIR", str(cache_root))
    at = AppTest.from_file(str(APP), default_timeout=60)
    at.session_state["pd"] = _pd()
    at.session_state["scenarios"] = _scenarios()
    at.run()
    assert not at.exception, at.exception
    return at


def _select_tool(at: AppTest, name: str) -> AppTest:
    at.selectbox(key="manual_tool_name").set_value(name).run()
    assert not at.exception, at.exception
    return at


def _call(at: AppTest, name: str) -> AppTest:
    next(b for b in at.button if b.label == f"Call {name}").click().run()
    assert not at.exception, at.exception
    return at


def test_manual_sandbox_plain_pd_seeds_store_from_every_scenario(tmp_path, monkeypatch):
    """Imported entities ship no sample rows, so the plain-PD ("None") environment seeds the
    store from the union of all scenarios' initial_state (mock_env.merge_initial_states) — the
    behavior the seeding fix restored. Seeding is independent of how calls resolve."""
    at = _app(monkeypatch, tmp_path)

    # The Environment selectbox defaults to the plain-PD option (index 0).
    env = at.selectbox(key="manual_scn_choice")
    assert env.value == env.options[0]
    assert "Plain PD" in env.value

    rows = at.session_state["manual_store"].snapshot().get("TransactionRecord", [])
    assert {r["txn_id"] for r in rows} == {"TXN-1", "TXN-2"}


def test_credential_fields_are_blank_before_the_value_cache_is_built(tmp_path, monkeypatch):
    """A validation tool must NOT pre-fill its credentials from live-derived secrets: with no
    cache/tool_values/ yet there are no recorded values, so the fields stay empty and the form
    says so. (Previously these autofilled from mock_env.credential_value().)"""
    at = _app(monkeypatch, tmp_path)
    _select_tool(at, "AuthenticateUser")

    assert at.text_input(key="manual_AuthenticateUser_username").value == ""
    assert at.text_input(key="manual_AuthenticateUser_password").value == ""
    assert any("No recorded values for this tool yet" in i.value for i in at.info)


def test_uncached_call_records_nothing_and_reports_a_miss(tmp_path, monkeypatch):
    """With nothing recorded, a submitted call resolves to nothing at all — a visible miss, no
    live-mock result and no call-history entry."""
    at = _app(monkeypatch, tmp_path)
    _select_tool(at, "FetchTransaction")
    at.text_input(key="manual_FetchTransaction_txn_id").set_value("TXN-1").run()
    _call(at, "FetchTransaction")

    assert at.session_state["manual_log"] == []
    assert any("No recorded value for" in w.value for w in at.warning)


def test_recorded_input_is_prefilled_and_its_output_replayed(tmp_path, monkeypatch):
    """With the cache built, the form offers the recorded expected input and calling it replays
    that file's recorded output verbatim — the same bytes the process map shows."""
    monkeypatch.setenv("SIM_HARNESS_CACHE_DIR", str(tmp_path))
    build_tool_value_cache(_pd(), _scenarios())
    payload = json.loads((default_cache_dir() / "authenticateuser.json").read_text())
    recorded = payload["expected"][0]

    at = _app(monkeypatch, tmp_path)
    _select_tool(at, "AuthenticateUser")

    # Pre-filled with the recorded credentials (not a live-derived guess).
    assert at.text_input(key="manual_AuthenticateUser_username").value == \
        recorded["input"]["username"]
    assert at.text_input(key="manual_AuthenticateUser_password").value == \
        recorded["input"]["password"]
    assert any("Pre-filled with the recorded expected input" in c.value for c in at.caption)

    _call(at, "AuthenticateUser")
    entry = at.session_state["manual_log"][0]
    assert entry["tool"] == "AuthenticateUser"
    assert entry["is_error"] is False
    # The replayed output is the file's, field for field (the nonce is a tracing addition).
    for field, value in recorded["output"].items():
        assert entry["output"][field] == value


def test_editing_a_prefilled_field_is_a_miss_not_a_live_dispatch(tmp_path, monkeypatch):
    """Only recorded inputs resolve: changing a pre-filled credential yields a miss rather than
    falling through to the live mock's wrong-credential failure."""
    monkeypatch.setenv("SIM_HARNESS_CACHE_DIR", str(tmp_path))
    build_tool_value_cache(_pd(), _scenarios())

    at = _app(monkeypatch, tmp_path)
    _select_tool(at, "AuthenticateUser")
    at.text_input(key="manual_AuthenticateUser_password").set_value("wrong-password").run()
    _call(at, "AuthenticateUser")

    assert at.session_state["manual_log"] == []
    assert any("No recorded value for" in w.value for w in at.warning)


def test_manual_sandbox_save_store_state_writes_simulation_tool_log(tmp_path, monkeypatch):
    """Clicking 'Save store state' writes the SIMULATION's tool calls (grouped by tool) — the
    agent's tool calls across the scenario runs, NOT the manual calls and NOT the entity store."""
    from sim_harness.schema import ExecutionTrace, TraceEvent

    # A simulated run: one agent tool call (input) + its result (output).
    trace = ExecutionTrace(scenario_id="scn_happy", events=[
        TraceEvent(kind="tool_call", tool_name="FetchTransaction", tool_input={"txn_id": "TXN-1"}),
        TraceEvent(kind="tool_result", tool_name="FetchTransaction",
                   tool_result={"result": [{"txn_id": "TXN-1", "status": "settled"}]}, is_error=False),
    ])

    # app.py reads CACHE_DIR from this env var; point it at a temp dir so the test is isolated.
    at = _app(monkeypatch, tmp_path)
    at.session_state["runs"] = [(_scenarios()[0], trace, None)]
    at.run()
    assert not at.exception, at.exception

    next(b for b in at.button if b.label == "Save store state").click().run()
    assert not at.exception, at.exception

    written = list(tmp_path.glob("store_*.json"))
    assert len(written) == 1
    payload = json.loads(written[0].read_text())
    assert payload["process"] == "pos"
    # No entity store is saved; the content is the simulation's tool calls, grouped by tool.
    assert "store" not in payload
    calls = payload["tool_calls"]["FetchTransaction"]
    assert calls and calls[0]["txn_id"] == "TXN-1"  # the input value is captured
    assert calls[0]["result"][0]["txn_id"] == "TXN-1"  # the output value too
