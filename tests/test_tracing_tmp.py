import json
import re

from tests.fakes import Block, FakeClient, Response, tool_response, text_response
from sim_harness.agent_runner import run_scenario
from tool_tracing import (
    HALLUCINATED,
    ORCHESTRATION_MISS,
    SILENT,
    VERIFIED,
    check_grounding,
    compute_metrics,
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


def _logged(name, args, nonce, *, call_id="c", status="success"):
    return {"name": name, "args": args, "nonce": nonce, "call_id": call_id,
            "timestamp": 0.0, "status": status, "result": {"_trace_nonce": nonce}}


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
    assert all(e["nonce"] for e in trace.tool_trace_log)
    assert trace.api_messages, "assistant transcript captured"

    # reconciliation: both claimed calls really executed -> all verified, no phantom/orphan
    verification = verify_tool_calls(trace.api_messages, trace.tool_trace_log)
    grounding = check_grounding(trace.final_text, trace.tool_trace_log)
    metrics = compute_metrics(verification, grounding)
    assert verification["counts"] == {"claimed": 2, "verified": 2, "phantom": 0, "orphan": 0}
    assert metrics["hallucination_rate"] == 0.0

    # the model-facing results were nonce-stamped (grounding mechanism is live)
    assert "_trace_nonce" in trace.tool_trace_log[0]["result"]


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


# --- per-step reconciliation (VERIFIED / HALLUCINATED / ORCHESTRATION_MISS / SILENT) ---

def test_verified_when_nonce_echoed_in_narrative():
    """A call that was emitted, executed, and whose nonce the agent cites -> VERIFIED."""
    api = [_assistant("Looking up.", {"id": "t1", "name": "lookup_order",
                                      "input": {"order_id": "ORD-1"}})]
    log = [_logged("lookup_order", {"order_id": "ORD-1"}, "NONCE-A")]
    final = "The order is eligible [NONCE-A]."

    statuses = step_call_statuses(api, log, final)
    assert [(s["tool"], s["status"]) for s in statuses] == [("lookup_order", VERIFIED)]

    summary = reconcile_summary(api, log, final)
    assert summary["counts"][VERIFIED] == 1
    findings = [f for f in summary["findings"] if f["status"] == VERIFIED]
    assert findings and findings[0]["decisive_evidence"] == "NONCE-A"


def test_silent_when_nonce_not_echoed():
    """Executed but the agent never echoes the result fingerprint -> SILENT."""
    api = [_assistant("Looking up.", {"id": "t1", "name": "lookup_order",
                                      "input": {"order_id": "ORD-1"}})]
    log = [_logged("lookup_order", {"order_id": "ORD-1"}, "NONCE-A")]
    final = "The order looks fine."  # no nonce

    statuses = step_call_statuses(api, log, final)
    assert statuses[0]["status"] == SILENT
    assert reconcile_summary(api, log, final)["counts"][SILENT] == 1


def test_orchestration_miss_when_emitted_but_not_executed():
    """A tool_use block with no matching execution -> ORCHESTRATION_MISS (decisive nonce None)."""
    api = [_assistant("Calling.", {"id": "t1", "name": "lookup_order",
                                   "input": {"order_id": "ORD-1"}})]
    log = []  # registry recorded nothing

    statuses = step_call_statuses(api, log, "")
    assert statuses[0]["status"] == ORCHESTRATION_MISS and statuses[0]["nonce"] is None
    findings = reconcile_summary(api, log, "")["findings"]
    assert any(f["status"] == ORCHESTRATION_MISS and f["decisive_evidence"] is None
               for f in findings)


def test_orphan_execution_is_silent():
    """A logged execution the model never emitted lands in the trailing 'unclaimed' step."""
    api = [_assistant("Done.")]  # text-only turn, no tool_use blocks
    log = [_logged("lookup_order", {"order_id": "ORD-1"}, "NONCE-A")]
    steps = reconcile_steps(api, log, "")
    assert steps[-1]["step_id"] == "unclaimed"
    assert reconcile_summary(api, log, "")["counts"][SILENT] == 1


def test_hallucinated_claim_without_matching_execution():
    """verify_step flags a claimed result whose nonce matches no executed call."""
    step = {
        "step_id": "step_1",
        "agent_reasoning": "I checked the policy.",
        "emitted_tool_calls": [],
        "executed_calls": [],
        "claimed_results": [{"tool": "check_policy", "referenced_nonce": "GHOST",
                             "claim_text": "policy ok [GHOST]"}],
    }
    findings = verify_step(step)
    assert [f["status"] for f in findings] == [HALLUCINATED]
    assert findings[0]["decisive_evidence"] == "GHOST"


def test_multiple_issues_reported_per_step():
    """One step with an executed+silent call and an emitted-but-unexecuted call -> two findings."""
    api = [_assistant(
        "Working.",
        {"id": "t1", "name": "lookup_order", "input": {"order_id": "ORD-1"}},
        {"id": "t2", "name": "issue_refund", "input": {"refund_id": "REF-1"}},
    )]
    log = [_logged("lookup_order", {"order_id": "ORD-1"}, "NONCE-A")]  # issue_refund never ran
    summary = reconcile_summary(api, log, "")
    assert summary["counts"][SILENT] == 1
    assert summary["counts"][ORCHESTRATION_MISS] == 1


def test_reconciles_a_real_fake_run(pd):
    """End-to-end: a clean run yields one status per executed call, all real."""
    sc = _happy_scenario()
    client = FakeClient([
        tool_response("lookup_order", {"order_id": "ORD-1"}, id="t1", text="Looking up."),
        tool_response("issue_refund",
                      {"refund_id": "REF-1", "order_id": "ORD-1", "amount": 50}, id="t2"),
        text_response("Refund REF-1 issued."),
    ])
    trace, _ = run_scenario(pd, sc, client=client)
    statuses = step_call_statuses(trace.api_messages, trace.tool_trace_log, trace.final_text)
    assert [s["tool"] for s in statuses] == ["lookup_order", "issue_refund"]
    counts = reconcile_summary(trace.api_messages, trace.tool_trace_log, trace.final_text)["counts"]
    # every emitted call really executed: nothing hallucinated, nothing dispatched-but-unrun
    assert counts[HALLUCINATED] == 0 and counts[ORCHESTRATION_MISS] == 0


def test_nonce_is_short_and_unique(pd):
    """Receipt tokens are short enough to echo verbatim (not 36-char uuids) and unique per run."""
    sc = _happy_scenario()
    client = FakeClient([
        tool_response("lookup_order", {"order_id": "ORD-1"}, id="t1"),
        tool_response("issue_refund", {"refund_id": "REF-1", "order_id": "ORD-1", "amount": 50}, id="t2"),
        text_response("Done."),
    ])
    trace, _ = run_scenario(pd, sc, client=client)
    nonces = [e["nonce"] for e in trace.tool_trace_log]
    assert nonces and all(len(n) == 8 for n in nonces)  # short, copyable
    assert len(set(nonces)) == len(nonces)              # unique within the run


def test_grounding_is_case_insensitive():
    """A model that echoes the token in a different case is still credited as grounded/VERIFIED."""
    api = [_assistant("Looking up.", {"id": "t1", "name": "lookup_order",
                                      "input": {"order_id": "ORD-1"}})]
    log = [_logged("lookup_order", {"order_id": "ORD-1"}, "a1b2c3d4")]
    final = "Order verified (receipt A1B2C3D4)."  # echoed upper-case

    assert step_call_statuses(api, log, final)[0]["status"] == VERIFIED
    assert check_grounding(final, log)["counts"]["grounded"] == 1


class _NonceEchoingClient:
    """A fake agent that obeys the prompt's grounding instruction.

    It replays scripted tool calls, then on its final (text) turn it scans the
    conversation for every ``_trace_nonce`` the harness handed back and quotes them
    verbatim — exactly the behaviour ``AGENT_SYSTEM_PROMPT`` now asks for. A scripted
    ``FakeClient`` can't do this because the nonces are generated at dispatch time and
    aren't known when the script is written.
    """

    def __init__(self, tool_calls):
        self._tool_calls = list(tool_calls)
        self.messages = self

    def create(self, **kwargs):
        if self._tool_calls:
            return self._tool_calls.pop(0)
        nonces = re.findall(r'_trace_nonce[\\"\s:]+([0-9a-f]{8})',
                            json.dumps(kwargs.get("messages", []), default=str))
        echoed = " ".join(f"(_trace_nonce: {n})" for n in nonces)
        return Response([Block("text", text=f"Refund REF-1 issued. {echoed}")],
                        stop_reason="end_turn")


def test_verified_end_to_end_when_agent_echoes_nonce(pd):
    """Regression for the dead grounding signal: when the agent cites each result's
    `_trace_nonce` (as the prompt now instructs), a real run yields VERIFIED — not all SILENT."""
    sc = _happy_scenario()
    client = _NonceEchoingClient([
        tool_response("lookup_order", {"order_id": "ORD-1"}, id="t1", text="Looking up."),
        tool_response("issue_refund",
                      {"refund_id": "REF-1", "order_id": "ORD-1", "amount": 50}, id="t2"),
    ])
    trace, _ = run_scenario(pd, sc, client=client)

    counts = reconcile_summary(trace.api_messages, trace.tool_trace_log, trace.final_text)["counts"]
    # The grounding path is now reachable end-to-end: cited calls are VERIFIED, not SILENT.
    assert counts[VERIFIED] == 2
    assert counts[SILENT] == 0 and counts[HALLUCINATED] == 0 and counts[ORCHESTRATION_MISS] == 0

    grounding = check_grounding(trace.final_text, trace.tool_trace_log)
    assert grounding["counts"]["grounded"] == 2 and grounding["counts"]["ungrounded"] == 0
