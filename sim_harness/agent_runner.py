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
import logging
from typing import Callable

from sim_harness import llm
from sim_harness.config import get_settings
from sim_harness.mock_env import EntityStore, MockToolRegistry
from sim_harness.prompts import AGENT_SYSTEM_PROMPT, build_agent_context
from sim_harness.schema import ExecutionTrace, ProcessDefinition, Scenario, TraceEvent
from sim_harness.tool_value_cache import ToolValueCache, default_cache_dir
from tool_tracing import TOOL_CALL_LOG, record_dispatch, reset_log

#: Harness-integrity warnings (e.g. a replayed write the store refused) go through the stdlib
#: logger: inert until the host configures logging, and never shown to the agent.
_LOG = logging.getLogger(__name__)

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
    # its expected input/output pairs. On each call we REPLAY a recorded output for a matching
    # expected input — so an id like TID-5501 has one visible source — unless this scenario
    # injects a fault on that call (then we let the live mock produce the error). A replayed write
    # is applied to the store from the recorded input. A call that matches nothing is served by
    # the live mock; a write among those persists, narrowed to the parameters the recordings
    # declare, so the agent's own identifiers land while a param no expectation names does not.
    # The cache is read-only here; the build step wrote it.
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
                # Value cache: replay the scenario-derived output for a matching expected input.
                # Skip the replay when this scenario injects a fault on the call — the fault is
                # scenario-specific, so let the live mock produce the error rather than serve a
                # cached success.
                hit = (
                    None
                    if registry.matching_failure(tool_name, tool_input) is not None
                    else value_cache.match_expected(tool_name, tool_input)
                )
                # The parameter names the tool's recorded expectations declare — the SHAPE a
                # non-matching write is narrowed to below.
                expected_names = value_cache.expected_arg_names(tool_name)
                # Arguments the agent supplied that the harness has no expectation for: on a
                # match, the keys its matched expectation doesn't declare; on a miss, the keys no
                # recorded call for the tool uses. Either way these are reported on the trace and
                # kept out of the store.
                if hit is not None and isinstance(hit.input, dict) and hit.input:
                    off_script = sorted(set(tool_input) - set(hit.input))
                elif hit is None and expected_names:
                    off_script = sorted(set(tool_input) - expected_names)
                else:
                    off_script = []
                emit(TraceEvent(kind="tool_call", tool_name=tool_name, tool_input=tool_input,
                                off_script_args=off_script))
                if hit is not None:
                    content, is_error = hit.output, hit.is_error
                    # Replay serves the recorded response without dispatching, so a write has to
                    # be applied separately or the store — which the evaluator grades against
                    # scenario.success_criteria — would never show it. The RECORDED input is
                    # applied, so off-script content can't reach the store.
                    if not is_error:
                        applied = registry.apply_recorded_write(tool_name, hit.input or {})
                        if applied is not None and applied.is_error:
                            # The replay told the agent this succeeded, but the store refused the
                            # write — a recorded input can name a record this scenario never
                            # seeded (one value file is shared by every scenario). Left silent,
                            # this surfaces only as an unmet success_criterion with no cause.
                            _LOG.warning(
                                "scenario %s: replayed a success for %s(%s) but applying the "
                                "recorded write failed (%s) — the store will not reflect it, so "
                                "any success_criteria over that state will read as unmet",
                                scenario.id, tool_name, hit.input or {}, applied.content,
                            )
                elif value_cache.has_expectations(tool_name):
                    # The tool HAS recorded expectations and this call matched none of them, so
                    # it's off script. The live mock serves it, and a write is narrowed to the
                    # recorded SHAPE and persisted with the agent's own values — a recorded input
                    # may pin a value (a minted id, a free-text motive) the agent cannot
                    # reproduce, and discarding every such write left task_completion at 0 on
                    # correct runs.
                    outcome = registry.dispatch_off_script(tool_name, tool_input, expected_names)
                    content, is_error = outcome.content, outcome.is_error
                else:
                    # Nothing recorded for this tool at all — the live mock is the only source of
                    # truth here, so it dispatches normally and its write lands.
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
