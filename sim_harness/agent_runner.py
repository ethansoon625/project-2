"""Run a Claude agent through one scenario, capturing a full execution trace.

A standard Anthropic tool-use loop: the agent is given the process context + the
scenario goal and the mock tools; each ``tool_use`` is dispatched against the
:class:`MockToolRegistry` (which reads/writes the shared :class:`EntityStore`), the
``tool_result`` is appended, and the loop repeats until the model stops or a
max-turn guard trips. Every assistant message, tool call, and tool result is recorded
in an :class:`ExecutionTrace` for display and scoring.
"""

from __future__ import annotations

import json
from typing import Callable

from sim_harness import llm
from sim_harness.config import get_settings
from sim_harness.mock_env import EntityStore, MockToolRegistry
from sim_harness.prompts import AGENT_SYSTEM_PROMPT, build_agent_context
from sim_harness.schema import ExecutionTrace, ProcessDefinition, Scenario, TraceEvent
from sim_harness.tool_value_cache import ToolValueCache, default_cache_dir
from tool_tracing import TOOL_CALL_LOG, record_dispatch, reset_log

MAX_TOKENS = 2000


def run_scenario(
    pd: ProcessDefinition,
    scenario: Scenario,
    client: llm.LLMClient | None = None,
    api_key: str | None = None,
    model: str | None = None,
    max_turns: int | None = None,
    on_event: Callable[[TraceEvent], None] | None = None,
) -> tuple[ExecutionTrace, EntityStore]:
    """Execute ``scenario`` and return its trace plus the resulting entity store.

    ``on_event`` is called for each event as it happens (used by the UI for live
    streaming). The returned store is the final state the evaluator checks. The agent is
    offered the process's own tools, each as its own function.
    """
    settings = get_settings()
    client = client or llm.get_client(api_key)
    model = model or settings.agent_model
    max_turns = settings.agent_max_turns if max_turns is None else max_turns

    store = EntityStore(pd, scenario)
    registry = MockToolRegistry(pd, store, scenario)
    tools = registry.anthropic_tools()
    system = llm.cached_system(AGENT_SYSTEM_PROMPT + "\n\n" + build_agent_context(pd))

    trace = ExecutionTrace(scenario_id=scenario.id)

    def emit(event: TraceEvent) -> None:
        trace.events.append(event)
        if on_event is not None:
            on_event(event)

    # Tool-tracing: TOOL_CALL_LOG is module-global, so clear it for this run and
    # snapshot it onto the trace before returning (the next scenario resets it again).
    reset_log()

    def capture_trace() -> None:
        """Snapshot the tool-tracing inputs onto the trace for per-step verification.

        Tools are individual functions, so assistant ``tool_use`` blocks already carry the
        real tool name/args — downstream reconciliation (which matches the transcript against
        the executed log by name + args) reads them directly.
        """
        trace.api_messages = [m for m in messages if m.get("role") == "assistant"]
        trace.tool_trace_log = [dict(r) for r in TOOL_CALL_LOG]

    messages: list[dict] = [{"role": "user", "content": scenario.goal_prompt}]

    # Per-tool VALUE cache, built from the scenarios ahead of the run (see
    # sim_harness.tool_value_cache.build_tool_value_cache): one JSON file per exercised tool with
    # its expected input/output pairs. On each call we REPLAY a recorded output for an exact
    # expected-input match — so an id like TID-5501 has one visible source — unless this scenario
    # injects a fault on that call (then we let the live mock produce the error). Any other input
    # falls through to the mock. The cache is read-only here; the build step wrote it.
    value_cache = ToolValueCache.load(default_cache_dir())

    try:
        for turn in range(max_turns):
            trace.turns = turn + 1
            create_kwargs = dict(
                model=model, max_tokens=MAX_TOKENS, system=system, tools=tools, messages=messages
            )
            # Omit temperature unless configured — current models reject the deprecated param.
            if settings.temperature is not None:
                create_kwargs["temperature"] = settings.temperature
            response = client.messages.create(**create_kwargs)
            stop_reason = getattr(response, "stop_reason", None) or ""

            text = llm.text_of(response)
            if text:
                emit(TraceEvent(kind="assistant_text", text=text))

            tool_uses = llm.tool_uses_of(response)
            if stop_reason != "tool_use" or not tool_uses:
                trace.final_text = text
                trace.stop_reason = stop_reason or "end_turn"
                emit(TraceEvent(kind="stop", text=trace.stop_reason))
                capture_trace()
                return trace, store

            messages.append({"role": "assistant", "content": llm.serialize_content(response.content)})
            tool_results = []
            for tu in tool_uses:
                # Tools are individual functions, so the tool_use block already names the real
                # tool and carries its arguments — dispatch it directly.
                tool_name, tool_input = tu.name, dict(tu.input)
                emit(TraceEvent(kind="tool_call", tool_name=tool_name, tool_input=tool_input))
                # Value cache: replay the scenario-derived output for an exact expected-input
                # match (so an id like TID-5501 has one visible source). Skip the replay when
                # this scenario injects a fault on the call — the fault is scenario-specific, so
                # let the live mock produce the error rather than serve a cached success. Any
                # other input also falls through to the mock.
                hit = (
                    None
                    if registry.matching_failure(tool_name, tool_input) is not None
                    else value_cache.match_expected(tool_name, tool_input)
                )
                if hit is not None:
                    content, is_error = hit.output, hit.is_error
                else:
                    outcome = registry.dispatch(tool_name, tool_input)
                    content, is_error = outcome.content, outcome.is_error
                emit(
                    TraceEvent(
                        kind="tool_result",
                        tool_name=tool_name,
                        tool_result=content,
                        is_error=is_error,
                    )
                )
                # Log the real dispatch so per-step verification can reconcile emitted-vs-executed
                # calls by name+args. The returned content is what the agent sees (no harness
                # fields added — the nonce stays in the log only).
                sent_content = record_dispatch(
                    tool_name, tool_input, content, is_error,
                )
                tool_results.append(
                    {
                        "type": "tool_result",
                        "tool_use_id": tu.id,
                        "content": json.dumps(sent_content, default=str),
                        **({"is_error": True} if is_error else {}),
                    }
                )
            messages.append({"role": "user", "content": tool_results})

        trace.stop_reason = "max_turns"
        emit(TraceEvent(kind="stop", text="max_turns"))
        capture_trace()
        return trace, store

    except Exception as exc:  # surface SDK/runtime errors into the trace, don't crash the app
        trace.error = f"{type(exc).__name__}: {exc}"
        emit(TraceEvent(kind="error", text=trace.error))
        if not trace.stop_reason:
            trace.stop_reason = "error"
        capture_trace()
        return trace, store
