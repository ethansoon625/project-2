from tests.fakes import FakeClient, tool_response, text_response
from sim_harness.agent_runner import run_scenario
from tool_tracing import (
    INVALID,
    ORCHESTRATION_MISS,
    VERIFIED,
    reconcile_steps,
    reconcile_summary,
    step_call_statuses,
    verify_step,
    verify_tool_calls,
)
from tests.test_smoke import pd, _happy_scenario  # noqa: F401


def _assistant(text, *tool_uses):
    """An assistant message dict (text + tool_use blocks) shaped like a captured turn."""
    content = []
    if text:
        content.append({"type": "text", "text": text})
    for tu in tool_uses:
        content.append({"type": "tool_use", **tu})
    return {"role": "assistant", "content": content}


def _logged(name, args, nonce, *, call_id="c", status="success", valid=None):
    return {"name": name, "args": args, "nonce": nonce, "call_id": call_id,
            "timestamp": 0.0, "status": status, "result": {}, "valid": valid}


def test_tracing_captures_and_reconciles(pd):
    sc = _happy_scenario()
    client = FakeClient([
        tool_response("lookup_order", {"order_id": "ORD-1"}, id="t1", text="Looking up."),
        tool_response("issue_refund", {"refund_id": "REF-1", "order_id": "ORD-1", "amount": 50}, id="t2"),
        text_response("Refund REF-1 issued."),
    ])
    trace, store = run_scenario(pd, sc, client=client)

    # tracing inputs captured on the trace
    assert len(trace.tool_trace_log) == 2
    assert [e["name"] for e in trace.tool_trace_log] == ["lookup_order", "issue_refund"]
    assert all(e["nonce"] for e in trace.tool_trace_log)  # internal nonce, log-only
    assert trace.api_messages, "assistant transcript captured"

    # reconciliation (by name+args): both emitted calls really executed -> all verified.
    verification = verify_tool_calls(trace.api_messages, trace.tool_trace_log)
    assert verification["counts"] == {"claimed": 2, "verified": 2, "phantom": 0, "orphan": 0}


def test_tool_results_carry_no_trace_nonce(pd):
    """The content the agent sees is a clean API response — the nonce stays in the log only."""
    sc = _happy_scenario()
    client = FakeClient([
        tool_response("lookup_order", {"order_id": "ORD-1"}, id="t1"),
        tool_response("issue_refund", {"refund_id": "REF-1", "order_id": "ORD-1", "amount": 50}, id="t2"),
        text_response("Done."),
    ])
    trace, _ = run_scenario(pd, sc, client=client)
    for ev in trace.events:
        if ev.kind == "tool_result" and isinstance(ev.tool_result, dict):
            assert "_trace_nonce" not in ev.tool_result
    # the log still records a nonce internally (used only for reconciliation)
    assert all(e["nonce"] for e in trace.tool_trace_log)


def test_phantom_detected_for_unclaimed(pd):
    """A claimed tool that the harness never logged as executed surfaces as phantom."""
    sc = _happy_scenario()
    client = FakeClient([
        tool_response("lookup_order", {"order_id": "ORD-1"}, id="t1"),
        tool_response("issue_refund", {"refund_id": "REF-1", "order_id": "ORD-1", "amount": 50}, id="t2"),
        text_response("Done."),
    ])
    trace, _ = run_scenario(pd, sc, client=client)
    # Inject a claimed-but-unexecuted tool_use into the transcript.
    fake_msgs = trace.api_messages + [
        {"role": "assistant", "content": [
            {"type": "tool_use", "id": "tX", "name": "ghost_tool", "input": {"x": 1}}]}
    ]
    verification = verify_tool_calls(fake_msgs, trace.tool_trace_log)
    assert verification["counts"]["phantom"] == 1
    assert verification["phantom"][0]["name"] == "ghost_tool"


# --- per-step reconciliation (VERIFIED / ORCHESTRATION_MISS, by name+args) ---

def test_verified_when_emitted_call_executed():
    """A call that was emitted and matched a recorded execution -> VERIFIED."""
    api = [_assistant("Looking up.", {"id": "t1", "name": "lookup_order",
                                      "input": {"order_id": "ORD-1"}})]
    log = [_logged("lookup_order", {"order_id": "ORD-1"}, "NONCE-A")]

    statuses = step_call_statuses(api, log, "")
    assert [(s["tool"], s["status"]) for s in statuses] == [("lookup_order", VERIFIED)]
    assert reconcile_summary(api, log, "")["counts"][VERIFIED] == 1


def test_invalid_when_executed_but_failed_schema_validation():
    """A call that executed (matched by name+args) but whose log entry recorded valid=False
    (failed its per-tool JSON schema-module validation) -> INVALID, not VERIFIED."""
    api = [_assistant("Looking up.", {"id": "t1", "name": "lookup_order",
                                      "input": {"order_id": "ORD-1"}})]
    log = [_logged("lookup_order", {"order_id": "ORD-1"}, "NONCE-A", valid=False)]

    statuses = step_call_statuses(api, log, "")
    assert [(s["tool"], s["status"], s["valid"]) for s in statuses] == [
        ("lookup_order", INVALID, False)]
    counts = reconcile_summary(api, log, "")["counts"]
    assert counts[INVALID] == 1 and counts[VERIFIED] == 0


def test_valid_none_stays_verified():
    """A matched execution with no output schema to judge (valid=None) stays VERIFIED."""
    api = [_assistant("Looking up.", {"id": "t1", "name": "lookup_order",
                                      "input": {"order_id": "ORD-1"}})]
    log = [_logged("lookup_order", {"order_id": "ORD-1"}, "NONCE-A", valid=None)]
    assert step_call_statuses(api, log, "")[0]["status"] == VERIFIED


def test_orchestration_miss_when_emitted_but_not_executed():
    """A tool_use block with no matching execution -> ORCHESTRATION_MISS."""
    api = [_assistant("Calling.", {"id": "t1", "name": "lookup_order",
                                   "input": {"order_id": "ORD-1"}})]
    log = []  # registry recorded nothing

    statuses = step_call_statuses(api, log, "")
    assert statuses[0]["status"] == ORCHESTRATION_MISS and statuses[0]["nonce"] is None
    findings = reconcile_summary(api, log, "")["findings"]
    assert any(f["status"] == ORCHESTRATION_MISS for f in findings)


def test_multiple_calls_reported_per_step():
    """One step with an executed call (VERIFIED) and an emitted-but-unexecuted call
    (ORCHESTRATION_MISS) -> two findings."""
    api = [_assistant(
        "Working.",
        {"id": "t1", "name": "lookup_order", "input": {"order_id": "ORD-1"}},
        {"id": "t2", "name": "issue_refund", "input": {"refund_id": "REF-1"}},
    )]
    log = [_logged("lookup_order", {"order_id": "ORD-1"}, "NONCE-A")]  # issue_refund never ran
    counts = reconcile_summary(api, log, "")["counts"]
    assert counts[VERIFIED] == 1
    assert counts[ORCHESTRATION_MISS] == 1


def test_orphan_execution_lands_in_unclaimed_step():
    """A logged execution the model never emitted lands in the trailing 'unclaimed' step."""
    api = [_assistant("Done.")]  # text-only turn, no tool_use blocks
    log = [_logged("lookup_order", {"order_id": "ORD-1"}, "NONCE-A")]
    steps = reconcile_steps(api, log, "")
    assert steps[-1]["step_id"] == "unclaimed"
    # No emitted call in any step -> no per-call verdicts.
    assert not step_call_statuses(api, log, "")


def test_reconciles_a_real_fake_run(pd):
    """End-to-end: a clean run yields one VERIFIED status per executed call."""
    sc = _happy_scenario()
    client = FakeClient([
        tool_response("lookup_order", {"order_id": "ORD-1"}, id="t1", text="Looking up."),
        tool_response("issue_refund",
                      {"refund_id": "REF-1", "order_id": "ORD-1", "amount": 50}, id="t2"),
        text_response("Refund REF-1 issued."),
    ])
    trace, _ = run_scenario(pd, sc, client=client)
    statuses = step_call_statuses(trace.api_messages, trace.tool_trace_log, trace.final_text)
    assert [(s["tool"], s["status"]) for s in statuses] == [
        ("lookup_order", VERIFIED), ("issue_refund", VERIFIED)]
    counts = reconcile_summary(trace.api_messages, trace.tool_trace_log, trace.final_text)["counts"]
    assert counts[VERIFIED] == 2 and counts[ORCHESTRATION_MISS] == 0


def test_nonce_is_short_and_unique(pd):
    """Internal reconciliation nonces are short and unique per run (log-only, never in content)."""
    sc = _happy_scenario()
    client = FakeClient([
        tool_response("lookup_order", {"order_id": "ORD-1"}, id="t1"),
        tool_response("issue_refund", {"refund_id": "REF-1", "order_id": "ORD-1", "amount": 50}, id="t2"),
        text_response("Done."),
    ])
    trace, _ = run_scenario(pd, sc, client=client)
    nonces = [e["nonce"] for e in trace.tool_trace_log]
    assert nonces and all(len(n) == 8 for n in nonces)
    assert len(set(nonces)) == len(nonces)
