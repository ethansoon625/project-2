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
from sim_harness.mock_env import TOOL_CALL_NAME, EntityStore, MockToolRegistry
from sim_harness.prompts import (
    AGENT_SYSTEM_PROMPT,
    AGENT_SYSTEM_PROMPT_RESTRICTED,
    build_agent_context,
)
from sim_harness.schema import ExecutionTrace, ProcessDefinition, Scenario, TraceEvent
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
    restrict_to_defined_tools: bool = False,
) -> tuple[ExecutionTrace, EntityStore]:
    """Execute ``scenario`` and return its trace plus the resulting entity store.

    ``on_event`` is called for each event as it happens (used by the UI for live
    streaming). The returned store is the final state the evaluator checks. When
    ``restrict_to_defined_tools`` is True the agent is offered ONLY the process's own
    (file-defined) tools — the built-in control tools are withheld.
    """
    settings = get_settings()
    client = client or llm.get_client(api_key)
    model = model or settings.agent_model
    max_turns = settings.agent_max_turns if max_turns is None else max_turns

    store = EntityStore(pd, scenario)
    registry = MockToolRegistry(pd, store, scenario, restrict_to_defined_tools=restrict_to_defined_tools)
    tools = registry.anthropic_tools()
    sys_prompt = AGENT_SYSTEM_PROMPT_RESTRICTED if restrict_to_defined_tools else AGENT_SYSTEM_PROMPT
    context = build_agent_context(pd, include_builtin_tools=not restrict_to_defined_tools)
    system = llm.cached_system(sys_prompt + "\n\n" + context)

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

        Assistant ``tool_use`` blocks are unwrapped from the ``tool_call`` envelope to the
        real tool name/args they invoked, so downstream reconciliation (which matches the
        transcript against the executed log by name + args) sees real tool names — the
        wrapper is a transport detail the tracing layer never has to know about.
        """
        trace.api_messages = [
            _unwrap_assistant_message(m) for m in messages if m.get("role") == "assistant"
        ]
        trace.tool_trace_log = [dict(r) for r in TOOL_CALL_LOG]

    def _unwrap_assistant_message(m: dict) -> dict:
        content = m.get("content")
        if not isinstance(content, list):
            return dict(m)
        blocks = []
        for b in content:
            if isinstance(b, dict) and b.get("type") == "tool_use" and b.get("name") == TOOL_CALL_NAME:
                real_name, real_args = registry.unwrap_call(b.get("name"), b.get("input") or {})
                blocks.append({**b, "name": real_name, "input": real_args})
            else:
                blocks.append(b)
        return {**m, "content": blocks}

    messages: list[dict] = [{"role": "user", "content": scenario.goal_prompt}]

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
                # The agent invokes every tool through the single `tool_call` function; unwrap
                # it to the real tool name + arguments so the trace, dispatch, and tracing log
                # all record the actual tool (not the wrapper).
                tool_name, tool_input = registry.unwrap_call(tu.name, dict(tu.input))
                emit(TraceEvent(kind="tool_call", tool_name=tool_name, tool_input=tool_input))
                outcome = registry.dispatch(tool_name, tool_input)
                emit(
                    TraceEvent(
                        kind="tool_result",
                        tool_name=tool_name,
                        tool_result=outcome.content,
                        is_error=outcome.is_error,
                    )
                )
                # Log the real dispatch and nonce-stamp the content the agent sees, so per-step
                # verification can reconcile claimed-vs-executed and check grounding.
                sent_content = record_dispatch(
                    tool_name, tool_input, outcome.content, outcome.is_error
                )
                tool_results.append(
                    {
                        "type": "tool_result",
                        "tool_use_id": tu.id,
                        "content": json.dumps(sent_content, default=str),
                        **({"is_error": True} if outcome.is_error else {}),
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
