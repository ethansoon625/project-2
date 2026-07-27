"""Tool instrumentation wrapper for an agent simulation harness.

The point of this module is *external observability* of mock tool calls. A model
can claim "I called the weather API and it returned 72F" without any tool ever
running. To distinguish real execution from hallucination we:

  1. Wrap every mock tool so each invocation appends a structured record to a
     module-level ``TOOL_CALL_LOG`` (make_traced_tool).
  2. Stamp each result with a fresh random ``_trace_nonce`` that also lives in the
     log. If the agent's final answer repeats a nonce, the answer is *grounded*
     in a result that actually flowed through a tool call.
  3. Reconcile the model's claimed tool_use blocks against what really ran
     (verify_tool_calls): verified / phantom / orphan.
  4. Check grounding of the final answer (check_grounding).
  5. Roll those up into grounding_rate and hallucination_rate.
  6. Reconcile per agent step (reconcile_steps / verify_step), classifying each
     call as VERIFIED / INVALID / HALLUCINATED / ORCHESTRATION_MISS / SILENT. A call that
     executed but failed its per-tool JSON-schema-module validation is INVALID (not VERIFIED).

Stdlib only. ``TOOL_CALL_LOG`` is resettable between scenarios via reset_log().
"""

from __future__ import annotations

import functools
import time
import uuid
from typing import Any, Callable

# --------------------------------------------------------------------------- #
# Module-level log
# --------------------------------------------------------------------------- #

# Each entry is a dict with keys:
#   call_id, name, args, timestamp, result, status, nonce, error
TOOL_CALL_LOG: list[dict[str, Any]] = []


def reset_log() -> None:
    """Clear the trace log. Call between independent scenarios."""
    TOOL_CALL_LOG.clear()


def _new_nonce() -> str:
    """A short, copyable receipt token stamped into each tool result.

    A 36-char uuid is reliable as an internal id but a real model almost never echoes one
    verbatim, so grounding/VERIFIED never fired in production. An 8-hex token is short enough
    to be quoted back exactly, random enough (4 billion values) to avoid coincidental matches
    in answer prose, and uniqueness is enforced against the current log.
    """
    existing = {e.get("nonce") for e in TOOL_CALL_LOG}
    while True:
        token = uuid.uuid4().hex[:8]
        if token not in existing:
            return token


def _nonce_in_text(text: str, nonce: str | None) -> bool:
    """Case-insensitive substring test — a short token survives casing drift when a model
    echoes it (``A1B2C3D4`` vs ``a1b2c3d4``) while staying specific enough to avoid hits."""
    return bool(nonce) and nonce.lower() in (text or "").lower()


# --------------------------------------------------------------------------- #
# Tracing wrapper
# --------------------------------------------------------------------------- #


def _augment_result_with_nonce(result: Any, nonce: str) -> Any:
    """Attach ``_trace_nonce`` to a result without breaking its normal shape.

    - dict  -> shallow copy with the nonce added under ``_trace_nonce``
    - other -> wrapped as {"value": result, "_trace_nonce": nonce}

    The wrapped form preserves the original payload under ``value`` so callers
    that don't care about tracing can still reach it, while the nonce remains
    discoverable for grounding checks.
    """
    if isinstance(result, dict):
        augmented = dict(result)
        augmented["_trace_nonce"] = nonce
        return augmented
    return {"value": result, "_trace_nonce": nonce}


def make_traced_tool(name: str, fn: Callable[..., Any]) -> Callable[..., Any]:
    """Wrap a mock tool ``fn`` so every call is logged and nonce-stamped.

    The returned callable accepts the same keyword arguments as ``fn``. On each
    invocation it appends a record to ``TOOL_CALL_LOG``. Exceptions are logged
    with ``status="error"`` and the message, then re-raised.
    """

    @functools.wraps(fn)
    def traced(**kwargs: Any) -> Any:
        call_id = str(uuid.uuid4())
        nonce = _new_nonce()
        record: dict[str, Any] = {
            "call_id": call_id,
            "name": name,
            "args": dict(kwargs),
            "timestamp": time.time(),
            "result": None,
            "status": None,
            "nonce": nonce,
            "error": None,
        }
        # Append before we know the outcome so an exception mid-call still
        # leaves a trace; we mutate the record in place once we have a result.
        TOOL_CALL_LOG.append(record)
        try:
            raw = fn(**kwargs)
        except Exception as exc:  # noqa: BLE001 - we log then re-raise
            record["status"] = "error"
            record["error"] = f"{type(exc).__name__}: {exc}"
            raise
        else:
            augmented = _augment_result_with_nonce(raw, nonce)
            record["status"] = "success"
            record["result"] = augmented
            return augmented

    return traced


def record_dispatch(
    name: str,
    args: dict[str, Any],
    content: Any,
    is_error: bool,
    valid: bool | None = None,
) -> Any:
    """Log one already-completed mock-tool dispatch and return nonce-stamped content.

    ``make_traced_tool`` wraps a callable and infers success/error from whether it
    raises. A harness that owns its own dispatch loop (where a failed tool returns a
    value with an error flag rather than raising) can't use that wrapper directly, so
    this records the same log shape from the outcome it already has in hand:

    - appends a ``TOOL_CALL_LOG`` entry identical in shape to the wrapper's (carrying an
      internal ``nonce`` used only to link an executed call to the emitted tool_use block
      during reconciliation), and
    - returns the content UNCHANGED — no harness fields (``_trace_nonce`` …) are added, so
      the result the agent sees reads exactly like a real API response. Verification is done
      by name+args reconciliation against the log, not by the agent echoing a nonce.

    ``valid`` is the per-tool JSON-schema-module verdict for this call (True/False, or None
    when the tool declares no output schema to judge). It is stored on the log entry so
    reconciliation can gate VERIFIED on it — an executed call that failed validation is
    reported as ``INVALID`` rather than ``VERIFIED``.
    """
    call_id = str(uuid.uuid4())
    nonce = _new_nonce()
    error_msg = (
        content.get("error") if (is_error and isinstance(content, dict)) else None
    )
    TOOL_CALL_LOG.append(
        {
            "call_id": call_id,
            "name": name,
            "args": dict(args),
            "timestamp": time.time(),
            "result": None if is_error else content,
            "status": "error" if is_error else "success",
            "nonce": nonce,
            "error": error_msg,
            "valid": valid,
        }
    )
    return content


# --------------------------------------------------------------------------- #
# Reconciliation
# --------------------------------------------------------------------------- #


def _normalize_args(args: Any) -> Any:
    """Make args comparable across the transcript and the log.

    Tool inputs may carry the harness-added ``_trace_nonce`` (in the log's
    recorded result, not args) — args themselves should match directly, but we
    defensively drop any ``_trace_nonce`` key and normalize to a sorted tuple of
    items so ordering differences don't cause spurious mismatches.
    """
    if isinstance(args, dict):
        return tuple(sorted((k, v) for k, v in args.items() if k != "_trace_nonce"))
    return args


def _args_match(a: Any, b: Any) -> bool:
    return _normalize_args(a) == _normalize_args(b)


def verify_tool_calls(
    api_transcript: list[dict[str, Any]],
    tool_call_log: list[dict[str, Any]],
) -> dict[str, Any]:
    """Cross-check the API's tool_use blocks against the execution log.

    ``api_transcript`` is a list of message dicts in Anthropic Messages shape;
    we scan assistant messages for content blocks of ``{"type": "tool_use",
    "name": ..., "input": {...}}``.

    Returns a report dict with three lists — ``verified``, ``phantom``,
    ``orphan`` — plus convenience counts. Matching is on tool name + args. Each
    log entry is consumed at most once so duplicate claims surface as phantoms.
    """
    tool_use_blocks = _extract_tool_use_blocks(api_transcript)

    remaining = list(tool_call_log)  # log entries not yet matched
    verified: list[dict[str, Any]] = []
    phantom: list[dict[str, Any]] = []

    for block in tool_use_blocks:
        match_idx = None
        for i, entry in enumerate(remaining):
            if entry["name"] == block["name"] and _args_match(
                entry["args"], block["input"]
            ):
                match_idx = i
                break
        if match_idx is None:
            phantom.append(block)
        else:
            entry = remaining.pop(match_idx)
            verified.append({"tool_use": block, "log_entry": entry})

    # Anything left in the log was executed but never claimed by the model.
    orphan = remaining

    total_claimed = len(tool_use_blocks)
    return {
        "verified": verified,
        "phantom": phantom,
        "orphan": orphan,
        "counts": {
            "claimed": total_claimed,
            "verified": len(verified),
            "phantom": len(phantom),
            "orphan": len(orphan),
        },
    }


def _extract_tool_use_blocks(
    api_transcript: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    """Pull every tool_use content block out of an Anthropic-shaped transcript."""
    blocks: list[dict[str, Any]] = []
    for message in api_transcript:
        if message.get("role") != "assistant":
            continue
        content = message.get("content", [])
        if not isinstance(content, list):
            continue
        for block in content:
            if isinstance(block, dict) and block.get("type") == "tool_use":
                blocks.append(
                    {
                        "id": block.get("id"),
                        "name": block.get("name"),
                        "input": block.get("input", {}),
                    }
                )
    return blocks


# --------------------------------------------------------------------------- #
# Grounding
# --------------------------------------------------------------------------- #


def check_grounding(
    final_answer_text: str,
    tool_call_log: list[dict[str, Any]],
) -> dict[str, Any]:
    """Scan the final answer for each logged nonce.

    A tool result is *grounded* if its nonce appears verbatim in the agent's
    final text — strong evidence the answer was built from a real tool result
    rather than fabricated. Errored calls have no usable result to ground, so
    they are reported separately rather than counted as ungrounded.

    Returns a report with ``grounded`` / ``ungrounded`` lists (each item carries
    name, call_id, nonce) and counts.
    """
    grounded: list[dict[str, Any]] = []
    ungrounded: list[dict[str, Any]] = []

    for entry in tool_call_log:
        if entry.get("status") != "success":
            # No result nonce ever reached the answer; not a grounding candidate.
            continue
        item = {
            "name": entry["name"],
            "call_id": entry["call_id"],
            "nonce": entry["nonce"],
        }
        if _nonce_in_text(final_answer_text, entry["nonce"]):
            grounded.append(item)
        else:
            ungrounded.append(item)

    return {
        "grounded": grounded,
        "ungrounded": ungrounded,
        "counts": {
            "grounded": len(grounded),
            "ungrounded": len(ungrounded),
        },
    }


# --------------------------------------------------------------------------- #
# Metrics
# --------------------------------------------------------------------------- #


def compute_metrics(
    verification: dict[str, Any],
    grounding: dict[str, Any],
) -> dict[str, Any]:
    """Roll verification + grounding into headline rates.

    - total_claimed: number of tool_use blocks the model emitted.
    - grounding_rate: (calls that were both verified AND grounded) / total_claimed.
    - hallucination_rate: phantom calls / total_claimed.

    Both rates are 0.0 when the model claimed no tool uses (nothing to ground,
    nothing to hallucinate).
    """
    total_claimed = verification["counts"]["claimed"]

    grounded_call_ids = {item["call_id"] for item in grounding["grounded"]}
    verified_and_grounded = sum(
        1
        for v in verification["verified"]
        if v["log_entry"]["call_id"] in grounded_call_ids
    )

    if total_claimed == 0:
        grounding_rate = 0.0
        hallucination_rate = 0.0
    else:
        grounding_rate = verified_and_grounded / total_claimed
        hallucination_rate = verification["counts"]["phantom"] / total_claimed

    return {
        "total_claimed": total_claimed,
        "verified_and_grounded": verified_and_grounded,
        "grounding_rate": grounding_rate,
        "hallucination_rate": hallucination_rate,
    }


# --------------------------------------------------------------------------- #
# Per-step reconciliation (emitted vs executed vs claimed, nonce-decisive)
# --------------------------------------------------------------------------- #
#
# ``verify_tool_calls`` / ``check_grounding`` answer "did the run, as a whole, hang
# together?". The functions below answer the same question per agent step, mirroring
# the verification contract:
#
#   input (one step):  {step_id, agent_reasoning, emitted_tool_calls, executed_calls,
#                        claimed_results}
#   output (per issue): {status, headline, explanation, decisive_evidence}
#
# with status one of VERIFIED / HALLUCINATED / ORCHESTRATION_MISS / SILENT. The nonce
# is the decisive proof: a claim is only VERIFIED when it cites a nonce that matches an
# executed call that was also emitted as a tool_use block.

VERIFIED = "VERIFIED"
HALLUCINATED = "HALLUCINATED"
ORCHESTRATION_MISS = "ORCHESTRATION_MISS"
SILENT = "SILENT"
# An emitted call that DID execute (matched by name+args) but whose input/output failed its
# per-tool JSON-schema-module validation — so it is not counted as fully VERIFIED.
INVALID = "INVALID"


def _assistant_narrative(api_messages: list[dict[str, Any]], final_text: str = "") -> str:
    """All assistant free-text across the run — where a grounded claim cites a nonce.

    The agent's final (text-only) turn is not in ``api_messages`` (the runner only keeps
    assistant turns that emitted tool_use), so ``final_text`` is appended explicitly.
    """
    parts: list[str] = []
    for m in api_messages:
        if m.get("role") != "assistant":
            continue
        content = m.get("content")
        if isinstance(content, str):
            parts.append(content)
        elif isinstance(content, list):
            for b in content:
                if isinstance(b, dict) and b.get("type") == "text":
                    parts.append(b.get("text") or "")
    parts.append(final_text or "")
    return "\n".join(parts)


def _claim_snippet(narrative: str, nonce: str, width: int = 60) -> str:
    """A short window of narrative around a cited nonce, with the nonce bracketed."""
    idx = narrative.lower().find(nonce.lower())
    if idx == -1:
        return ""
    actual = narrative[idx:idx + len(nonce)]  # preserve the casing the model actually used
    start = max(0, idx - width)
    end = min(len(narrative), idx + len(nonce) + width)
    body = narrative[start:end].replace(actual, f"[{actual}]")
    return ("…" if start > 0 else "") + body.strip() + ("…" if end < len(narrative) else "")


def reconcile_steps(
    api_messages: list[dict[str, Any]],
    tool_trace_log: list[dict[str, Any]],
    final_text: str = "",
) -> list[dict[str, Any]]:
    """Assemble one reconciliation object per agent step (assistant turn that emitted calls).

    Executed calls are matched to the step that emitted them (by name + args, consumed in
    dispatch order); a claimed result is recorded for an executed call iff its nonce appears
    in the agent's narrative. Executed entries never matched to an emitted block are gathered
    into a trailing ``unclaimed`` step (orphan executions). Each emitted call carries the
    private ``_matched_nonce`` linking it to its execution (``None`` if it never ran).
    """
    narrative = _assistant_narrative(api_messages, final_text)
    remaining = list(tool_trace_log)  # executed entries not yet matched, in dispatch order
    steps: list[dict[str, Any]] = []
    turn = 0

    for m in api_messages:
        if m.get("role") != "assistant":
            continue
        content = m.get("content")
        blocks = content if isinstance(content, list) else []
        emitted_blocks = [
            b for b in blocks if isinstance(b, dict) and b.get("type") == "tool_use"
        ]
        if not emitted_blocks:
            continue  # text-only assistant turn: no calls to reconcile
        turn += 1
        reasoning = " ".join(
            b.get("text", "") for b in blocks
            if isinstance(b, dict) and b.get("type") == "text"
        ).strip()

        emitted_tool_calls: list[dict[str, Any]] = []
        executed_calls: list[dict[str, Any]] = []
        claimed_results: list[dict[str, Any]] = []

        for b in emitted_blocks:
            name = b.get("name")
            args = b.get("input", {}) or {}
            idx = next(
                (i for i, e in enumerate(remaining)
                 if e["name"] == name and _args_match(e["args"], args)),
                None,
            )
            matched_nonce = None
            matched_valid: bool | None = None
            if idx is not None:
                entry = remaining.pop(idx)
                matched_nonce = entry.get("nonce")
                matched_valid = entry.get("valid")
                executed_calls.append({
                    "tool": entry["name"],
                    "args": entry["args"],
                    "call_id": entry.get("call_id"),
                    "nonce": matched_nonce,
                    "ts": entry.get("timestamp"),
                    "status": entry.get("status"),
                    "valid": matched_valid,
                })
                if _nonce_in_text(narrative, matched_nonce):
                    claimed_results.append({
                        "tool": entry["name"],
                        "referenced_nonce": matched_nonce,
                        "claim_text": _claim_snippet(narrative, matched_nonce),
                    })
            emitted_tool_calls.append({
                "tool": name,
                "args": args,
                "tool_use_id": b.get("id"),
                "_matched_nonce": matched_nonce,
                "_matched_valid": matched_valid,
            })

        steps.append({
            "step_id": f"step_{turn}",
            "agent_reasoning": reasoning,
            "emitted_tool_calls": emitted_tool_calls,
            "executed_calls": executed_calls,
            "claimed_results": claimed_results,
        })

    if remaining:
        steps.append({
            "step_id": "unclaimed",
            "agent_reasoning": "",
            "emitted_tool_calls": [],
            "executed_calls": [{
                "tool": e["name"],
                "args": e["args"],
                "call_id": e.get("call_id"),
                "nonce": e.get("nonce"),
                "ts": e.get("timestamp"),
                "status": e.get("status"),
            } for e in remaining],
            "claimed_results": [],
        })

    return steps


def _emitted_status(e: dict[str, Any]) -> str:
    """The reconciliation status for one emitted tool call.

    ORCHESTRATION_MISS when no matching execution was recorded; INVALID when it executed but
    failed its per-tool JSON-schema-module validation (``_matched_valid is False``); VERIFIED
    otherwise (a matched execution that passed validation, or had no output schema to judge).
    """
    if e.get("_matched_nonce") is None:
        return ORCHESTRATION_MISS
    if e.get("_matched_valid") is False:
        return INVALID
    return VERIFIED


def verify_step(step: dict[str, Any]) -> list[dict[str, Any]]:
    """Apply the verification rules to one reconciliation object.

    Verification is by reconciliation: an emitted tool_use block is VERIFIED when a matching
    execution (same tool name + arguments) was recorded AND that execution passed its per-tool
    schema validation; INVALID when it executed but the input/output did not conform; and
    ORCHESTRATION_MISS when the model dispatched a call the harness never ran. Returns a finding
    per emitted call, each ``{status, headline, explanation, decisive_evidence}``.
    """
    findings: list[dict[str, Any]] = []
    for e in step["emitted_tool_calls"]:
        status = _emitted_status(e)
        if status == VERIFIED:
            findings.append({
                "status": VERIFIED,
                "headline": f"{e['tool']} executed as dispatched.",
                "explanation": (
                    f"The model emitted a {e['tool']} call, a matching execution "
                    "(same name and arguments) was recorded, and it conformed to the tool's "
                    "schema module."
                ),
                "decisive_evidence": None,
            })
        elif status == INVALID:
            findings.append({
                "status": INVALID,
                "headline": f"{e['tool']} executed but did not conform to its schema.",
                "explanation": (
                    f"The model emitted a {e['tool']} call and a matching execution was "
                    "recorded, but its input/output failed validation against the tool's "
                    "per-tool JSON schema module."
                ),
                "decisive_evidence": None,
            })
        else:
            findings.append({
                "status": ORCHESTRATION_MISS,
                "headline": f"{e['tool']} was dispatched but never executed.",
                "explanation": (
                    f"The model emitted a {e['tool']} tool_use block, but no matching "
                    "execution was recorded."
                ),
                "decisive_evidence": None,
            })
    return findings


# Worst-first ordering so a step's headline badge reflects its most serious issue.
_STATUS_SEVERITY = {HALLUCINATED: 0, INVALID: 1, ORCHESTRATION_MISS: 2, SILENT: 3, VERIFIED: 4}


def step_call_statuses(
    api_messages: list[dict[str, Any]],
    tool_trace_log: list[dict[str, Any]],
    final_text: str = "",
) -> list[dict[str, Any]]:
    """One status per emitted tool call, in dispatch order — aligned to trace tool_call events.

    Each entry is ``{tool, status, nonce, valid}``. Status is by reconciliation: VERIFIED when
    the emitted call matched a recorded execution (name + args) that passed schema validation,
    INVALID when it executed but failed validation, ORCHESTRATION_MISS when it never executed.
    Orphan executions (no emitted block) have no tool_call event, so they are not included
    here; they surface in :func:`reconcile_summary`.
    """
    steps = reconcile_steps(api_messages, tool_trace_log, final_text)
    out: list[dict[str, Any]] = []
    for step in steps:
        for e in step["emitted_tool_calls"]:
            out.append({
                "tool": e["tool"],
                "status": _emitted_status(e),
                "nonce": e.get("_matched_nonce"),
                "valid": e.get("_matched_valid"),
            })
    return out


def reconcile_summary(
    api_messages: list[dict[str, Any]],
    tool_trace_log: list[dict[str, Any]],
    final_text: str = "",
) -> dict[str, Any]:
    """Per-run rollup of the per-step findings: status counts + the flat findings list."""
    steps = reconcile_steps(api_messages, tool_trace_log, final_text)
    counts = {VERIFIED: 0, INVALID: 0, HALLUCINATED: 0, ORCHESTRATION_MISS: 0, SILENT: 0}
    findings: list[dict[str, Any]] = []
    for s in steps:
        for f in verify_step(s):
            counts[f["status"]] += 1
            findings.append({**f, "step_id": s["step_id"]})
    return {"counts": counts, "findings": findings, "steps": steps}


# --------------------------------------------------------------------------- #
# Example mock tools
# --------------------------------------------------------------------------- #


def _mock_get_weather(*, city: str) -> dict[str, Any]:
    """Pretend weather lookup. Deterministic so demos are stable."""
    table = {"boston": 64, "seattle": 58, "phoenix": 99}
    return {"city": city, "temp_f": table.get(city.lower(), 70)}


def _mock_add(*, a: float, b: float) -> dict[str, Any]:
    """Pretend calculator."""
    return {"sum": a + b}


def _mock_divide(*, a: float, b: float) -> dict[str, Any]:
    """Pretend division — raises on divide-by-zero to demo error tracing."""
    return {"quotient": a / b}


get_weather = make_traced_tool("get_weather", _mock_get_weather)
add = make_traced_tool("add", _mock_add)
divide = make_traced_tool("divide", _mock_divide)


# --------------------------------------------------------------------------- #
# Demo
# --------------------------------------------------------------------------- #


def _demo() -> None:
    import json

    reset_log()

    # --- Simulate the harness actually running some tools -------------------
    weather = get_weather(city="Boston")   # real call, will be claimed + grounded
    add(a=2, b=3)                           # real call, claimed but NOT grounded
    get_weather(city="Seattle")            # ORPHAN: executed, never claimed by model
    try:
        divide(a=1, b=0)                    # error path: logged status="error"
    except ZeroDivisionError:
        pass

    grounded_nonce = weather["_trace_nonce"]

    # --- Build a fake API transcript ---------------------------------------
    # The model claims three tool_use blocks:
    #   1. get_weather(Boston)  -> matches a real call           (verified)
    #   2. add(2,3)             -> matches a real call           (verified)
    #   3. get_weather(Miami)   -> NO matching execution         (phantom)
    # It does NOT claim the Seattle call -> that's an orphan execution.
    api_transcript = [
        {"role": "user", "content": "What's the weather and some math?"},
        {
            "role": "assistant",
            "content": [
                {"type": "text", "text": "Let me check."},
                {
                    "type": "tool_use",
                    "id": "tu_1",
                    "name": "get_weather",
                    "input": {"city": "Boston"},
                },
                {
                    "type": "tool_use",
                    "id": "tu_2",
                    "name": "add",
                    "input": {"a": 2, "b": 3},
                },
                {
                    "type": "tool_use",
                    "id": "tu_3",
                    "name": "get_weather",
                    "input": {"city": "Miami"},  # never ran -> phantom
                },
            ],
        },
    ]

    # Final answer embeds the Boston nonce (grounded) but invents the rest.
    final_answer = (
        f"It's 64F in Boston [{grounded_nonce}]. "
        "2 + 3 = 5. Miami is sunny and 85F."  # add not grounded; Miami fabricated
    )

    verification = verify_tool_calls(api_transcript, TOOL_CALL_LOG)
    grounding = check_grounding(final_answer, TOOL_CALL_LOG)
    metrics = compute_metrics(verification, grounding)

    print("=== TOOL_CALL_LOG ===")
    print(json.dumps(TOOL_CALL_LOG, indent=2, default=str))

    print("\n=== VERIFICATION ===")
    print(json.dumps(verification["counts"], indent=2))
    print("phantom (claimed, never executed):",
          [(b["name"], b["input"]) for b in verification["phantom"]])
    print("orphan (executed, never claimed):",
          [(e["name"], e["args"]) for e in verification["orphan"]])

    print("\n=== GROUNDING ===")
    print("grounded:", [g["name"] for g in grounding["grounded"]])
    print("ungrounded:", [u["name"] for u in grounding["ungrounded"]])

    print("\n=== METRICS ===")
    print(json.dumps(metrics, indent=2))


if __name__ == "__main__":
    _demo()
