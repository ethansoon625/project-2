"""Browser app for the Agent Simulation Harness for Process Discovery.

Flow: upload a process_definition.json (optionally an all_map.json; tools/entities come from
the bundled global_catalog.json) -> build simulation scenarios -> run an LLM agent (with live
traces) -> evaluate -> automation-readiness report that contrasts the original input with
where the agent can improve. Artifacts are carried between stages in ``st.session_state``.

The Anthropic API key and model selection are read from the backend (env / .env / config);
they are intentionally not exposed in the UI.

Run with:  streamlit run app.py
"""

from __future__ import annotations

import json
import os
import re

import streamlit as st
from dotenv import load_dotenv
from pydantic import ValidationError

from sim_harness import llm
from sim_harness.agent_runner import run_scenario
from sim_harness.config import get_settings
from sim_harness.evaluator import evaluate
from sim_harness.mock_env import EntityStore, MockToolRegistry
from sim_harness.pd_map_import import import_pd_files
from sim_harness.readiness import DIMENSION_WEIGHTS, build_readiness
from sim_harness.scenario_builder import build_scenarios
from sim_harness.schema import (
    EvalResult,
    ExecutionTrace,
    PDReferentialError,
    ToolCallCheck,
    TraceEvent,
)
from tool_tracing import (
    HALLUCINATED,
    ORCHESTRATION_MISS,
    SILENT,
    VERIFIED,
    reconcile_summary,
    step_call_statuses,
)

load_dotenv()
st.set_page_config(page_title="Agent Simulation Harness", layout="wide")

settings = get_settings()
SS = st.session_state
for key in ("input_text", "input_file_id", "pd", "scenarios", "runs", "evals", "readiness",
            "run_traces_html", "run_trace_details"):
    SS.setdefault(key, None)


# --- theme: black & white, Open Sans body + Lora headings -----------------------

st.markdown(
    """
    <style>
    @import url('https://fonts.googleapis.com/css2?family=Open+Sans:wght@400;500;600&family=Lora:wght@500;600;700&display=swap');

    html, body, [class*="css"], .stMarkdown, .stTextArea textarea, .stButton button,
    .stSlider, .stCheckbox, p, span, div, label, input, table, td, th {
        font-family: 'Open Sans', system-ui, sans-serif;
        color: #111111;
    }
    h1, h2, h3, h4, h5, h6, .stMarkdown h1, .stMarkdown h2, .stMarkdown h3 {
        font-family: 'Lora', Georgia, serif !important;
        font-weight: 600;
        color: #000000;
        letter-spacing: 0.2px;
    }
    h1 { font-weight: 700; }

    /* Black & white surfaces */
    .stApp { background-color: #ffffff; }
    section[data-testid="stSidebar"] {
        background-color: #f4f4f4;
        border-right: 1px solid #e0e0e0;
    }
    hr { border-color: #e0e0e0; }

    /* Buttons: solid black, white text */
    .stButton > button {
        background-color: #000000;
        color: #ffffff;
        border: 1px solid #000000;
        border-radius: 2px;
        font-weight: 600;
    }
    .stButton > button:hover { background-color: #2b2b2b; color: #ffffff; border-color: #2b2b2b; }
    .stButton > button:disabled { background-color: #cccccc; color: #777777; border-color: #cccccc; }
    /* Force the button's inner label (a nested <p>) to stay white, overriding the
       global text color above. */
    .stButton > button, .stButton > button *,
    .stButton > button:hover, .stButton > button:hover * { color: #ffffff !important; }
    .stButton > button:disabled, .stButton > button:disabled * { color: #777777 !important; }

    /* Metrics + inputs in grayscale */
    [data-testid="stMetricValue"] { font-family: 'Lora', serif; color: #000000; }
    .stTextArea textarea { border: 1px solid #cccccc; border-radius: 2px; }

    /* Tighten expander/border boxes */
    [data-testid="stExpander"] { border: 1px solid #e0e0e0; border-radius: 2px; }
    </style>
    """,
    unsafe_allow_html=True,
)


def _client() -> llm.LLMClient:
    return llm.get_client(os.environ.get("ANTHROPIC_API_KEY") or None)


# Pictographic emoji, dingbat, and symbol ranges (plus variation selectors and the
# zero-width joiner used to glue emoji sequences). Deliberately excludes plain arrows
# and math/box-drawing so meaningful prose punctuation survives.
_EMOJI_RE = re.compile(
    "["
    "\U0001f000-\U0001faff"  # symbols & pictographs (incl. supplemental / extended)
    "\U00002600-\U000026ff"  # miscellaneous symbols (☀ ⚠ ☑ …)
    "\U00002700-\U000027bf"  # dingbats (✅ ✂ ✈ …)
    "\U00002b00-\U00002bff"  # miscellaneous symbols and arrows (⭐ …)
    "\U0000fe00-\U0000fe0f"  # variation selectors
    "\U0000200d"             # zero-width joiner
    "]+",
    flags=re.UNICODE,
)


def _strip_emojis(text: str | None) -> str:
    """Remove emojis/decorative symbols from LLM-generated text, leaving plain prose."""
    if not text:
        return text or ""
    cleaned = _EMOJI_RE.sub("", text)
    # Tidy up spacing left where an emoji was removed, without touching newlines.
    cleaned = re.sub(r"[ \t]{2,}", " ", cleaned)
    return re.sub(r" +([.,;:!?])", r"\1", cleaned).strip()


def _is_ai_step(step) -> bool:
    """Whether a step is performed by the AI agent (vs. a manual/human actor)."""
    actor = (getattr(step, "actor", "") or "").lower()
    return any(k in actor for k in ("agent", "ai", "bot", "system", "llm", "automat"))


def _collect_improvements(evals, report) -> list[str]:
    """Distill, from the scenario evaluations, concrete places the agent can improve."""
    items: list[str] = []
    for sc, ev in evals:
        for dim in EvalResult.DIMENSIONS:
            ds = getattr(ev, dim)
            if ds.score < 0.8:
                items.append(
                    f"In the *{sc.name}* scenario, improve **{dim.replace('_', ' ')}** "
                    f"(currently {ds.score:.0%}): {ds.rationale}"
                )
    for m in report.missing_tools_or_data:
        items.append(f"Missing capability: {m}")
    return items


def _humanize(name: str) -> str:
    """Turn an identifier like 'lookup_order' into readable text 'lookup order'."""
    return name.replace("_", " ").strip()


def _step_action(step) -> str:
    """A short, plain-English label of what the agent does at a step."""
    if step.tools:
        return ", ".join(_humanize(t) for t in step.tools)
    if step.actor and step.actor.lower() != "agent":
        return f"handled by {step.actor}"
    return ""


def _swimlane_html(pd) -> str:
    """Render the process as a vertical 3-lane swimlane (Agent / Tools / Human)."""

    def h(text: str | None) -> str:
        t = _strip_emojis(text or "")
        return t.replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")

    F = "font-family:'Open Sans',system-ui,sans-serif;"

    def step_box(step, fill, border):
        action = _step_action(step)
        name_h = f'<div style="font-weight:600;font-size:13px">{h(step.name)}</div>'
        action_h = (f'<div style="font-size:11px;color:#555;margin-top:3px">{h(action)}</div>'
                    if action else "")
        return (f'<div style="background:{fill};border:1.5px solid {border};border-radius:7px;'
                f'padding:10px 13px;{F}">{name_h}{action_h}</div>')

    def decision_inset(d):
        step_names = {s.id: s.name for s in pd.steps}
        branches_h = "&nbsp;/&nbsp;".join(
            f"<em>{h(b.outcome)}</em>&nbsp;&#8594;&nbsp;"
            + h(step_names.get(b.next_step_id or "", "end"))
            for b in d.branches
        )
        return (f'<div style="background:#fff8e6;border:1px dashed #cc9900;border-radius:5px;'
                f'padding:6px 10px;margin-top:7px;font-size:11px;{F}">'
                f'<strong>Decision:</strong> {h(d.question)}<br>'
                f'<span style="color:#888">{branches_h}</span></div>')

    def tool_chip(name):
        return (f'<span style="display:inline-block;background:#fffce0;border:1px solid #c9a02c;'
                f'border-radius:5px;padding:4px 9px;margin:3px 2px;font-size:12px;'
                f'font-family:monospace">{h(name)}</span>')

    def hdr(label, bg):
        return (f'<th style="background:{bg};font-weight:700;font-size:13px;text-align:center;'
                f'padding:11px 14px;letter-spacing:0.2px;border-bottom:2px solid #dddddd;{F}">'
                f'{label}</th>')

    AGENT_BG, AGENT_BORDER = "#d8ecff", "#3a7cc7"
    HUMAN_BG, HUMAN_BORDER = "#f0ead6", "#a08060"
    AGENT_CELL = "background:rgba(200,225,255,0.18);padding:10px 12px;vertical-align:top"
    TOOLS_CELL = "background:rgba(255,248,200,0.18);padding:10px 14px;vertical-align:middle;text-align:center"
    HUMAN_CELL = "background:rgba(230,218,190,0.18);padding:10px 12px;vertical-align:top"
    ARROW = "padding:1px 12px;text-align:center;font-size:14px;color:#aaa;background:#fafafa;border-top:1px solid #f0f0f0"

    rows = [
        f'<tr>{hdr("Agent", "rgba(200,225,255,0.55)")}'
        f'{hdr("Tools", "rgba(255,248,200,0.55)")}'
        f'{hdr("Human", "rgba(230,218,190,0.55)")}</tr>'
    ]

    for i, step in enumerate(pd.steps):
        is_agent = _is_ai_step(step)
        decision = (next((d for d in pd.decisions if d.id == step.decision_id), None)
                    if step.decision_id else None)

        fill, border = (AGENT_BG, AGENT_BORDER) if is_agent else (HUMAN_BG, HUMAN_BORDER)
        content = step_box(step, fill, border)
        if decision:
            content += decision_inset(decision)

        tools_h = "".join(tool_chip(t) for t in step.tools)

        if is_agent:
            rows.append(
                f'<tr><td style="{AGENT_CELL}">{content}</td>'
                f'<td style="{TOOLS_CELL}">{tools_h}</td>'
                f'<td style="{HUMAN_CELL}"></td></tr>'
            )
        else:
            rows.append(
                f'<tr><td style="{AGENT_CELL}"></td>'
                f'<td style="{TOOLS_CELL}">{tools_h}</td>'
                f'<td style="{HUMAN_CELL}">{content}</td></tr>'
            )

        if i < len(pd.steps) - 1:
            rows.append(
                f'<tr><td style="{ARROW}">&#8595;</td>'
                f'<td style="{ARROW}"></td>'
                f'<td style="{ARROW}"></td></tr>'
            )

    return (f'<div style="border-radius:8px;overflow:hidden;border:1px solid #dddddd;{F}">'
            f'<table style="border-collapse:collapse;width:100%">'
            + "".join(rows) + "</table></div>")


def _event_card_html(ev: TraceEvent) -> str | None:
    """Render one trace event as an HTML card, or None to skip."""

    def h(text: str | None) -> str:
        t = _strip_emojis(text or "")
        return t.replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")

    F = "font-family:'Open Sans',system-ui,sans-serif;"
    base = f"padding:10px 14px;margin:5px 0;border-radius:6px;font-size:13px;{F}"
    badge = "font-weight:700;font-size:10px;text-transform:uppercase;letter-spacing:0.6px;margin-right:8px"

    if ev.kind == "assistant_text" and ev.text:
        return (f'<div style="{base}background:#edf2ff;border-left:4px solid #3a7cc7">'
                f'<span style="{badge}color:#3a7cc7">Agent</span>{h(ev.text)}</div>')

    if ev.kind == "tool_call":
        return (f'<div style="{base}background:#fff8ee;border-left:4px solid #c07800">'
                f'<span style="{badge}color:#c07800">Action</span>'
                f'<code style="font-size:12px;background:transparent">{h(ev.tool_name)}</code>'
                f' &mdash; {h(_humanize_args(ev.tool_input))}</div>')

    if ev.kind == "tool_result":
        if ev.is_error:
            color, bg, label = "#c03030", "#fff0f0", "Error"
        else:
            color, bg, label = "#1a8a46", "#edfff4", "Result"
        return (f'<div style="{base}background:{bg};border-left:4px solid {color}">'
                f'<span style="{badge}color:{color}">{label}</span>'
                f'<code style="font-size:12px;background:transparent">{h(ev.tool_name or "")}</code>'
                f' &mdash; {h(_humanize_result(ev.tool_result, ev.is_error))}</div>')

    if ev.kind == "stop":
        return (f'<div style="{base}background:#f4f4f4;border-left:4px solid #aaaaaa;color:#666">'
                f'<em>Run finished ({h(ev.text)})</em></div>')

    if ev.kind == "error":
        return (f'<div style="{base}background:#fff0f0;border-left:4px solid #c03030">'
                f'<strong style="color:#c03030">Run error:</strong> {h(ev.text)}</div>')

    return None


def _wrap_trace_html(cards: list[str]) -> str:
    return '<div style="max-width:780px">' + "".join(cards) + "</div>"


def _render_trace_detail(sc_label: str, trace) -> None:
    """Expandable raw tool-call inspector: full JSON inputs and outputs per call."""
    with st.expander(f"Raw tool calls — {sc_label}"):
        called = ", ".join(trace.called_tool_names()) or "none"
        st.caption(
            f"Turns: {trace.turns} · "
            f"Tools called: {called} · "
            f"Stop: {trace.stop_reason or 'unknown'}"
        )
        events = trace.events
        for i, ev in enumerate(events):
            if ev.kind != "tool_call":
                continue
            res = next(
                (e for e in events[i + 1:] if e.kind == "tool_result" and e.tool_name == ev.tool_name),
                None,
            )
            st.markdown(f"**{ev.tool_name}**")
            col_in, col_out = st.columns(2)
            with col_in:
                st.caption("Input")
                st.json(ev.tool_input or {})
            with col_out:
                st.caption("Error" if (res and res.is_error) else "Result")
                st.json(res.tool_result if res else {})


# Per-call verification verdict styling, keyed by tool_tracing status.
_VERIFY_STATUS_STYLE = {
    VERIFIED: {"label": "Verified", "color": "#1a8a46", "bg": "#edfff4"},
    SILENT: {"label": "Silent", "color": "#777777", "bg": "#f4f4f4"},
    ORCHESTRATION_MISS: {"label": "Orchestration miss", "color": "#c07800", "bg": "#fff8ee"},
    HALLUCINATED: {"label": "Hallucinated", "color": "#c03030", "bg": "#fff0f0"},
}


def _verify_rollup_html(counts: dict) -> str:
    """A one-line legend + per-status counts for a run's tool verification."""
    F = "font-family:'Open Sans',system-ui,sans-serif;"
    chips = []
    for status in (VERIFIED, SILENT, ORCHESTRATION_MISS, HALLUCINATED):
        style = _VERIFY_STATUS_STYLE[status]
        n = counts.get(status, 0)
        weight = "700" if (n and status in (HALLUCINATED, ORCHESTRATION_MISS)) else "600"
        chips.append(
            f'<span style="display:inline-block;margin-right:10px;font-size:11px;'
            f'font-weight:{weight};color:{style["color"]};{F}">'
            f'&#9679; {style["label"]}: {n}</span>'
        )
    note = ("Tool verification (nonce-decisive): each call is cross-checked across what the "
            "model emitted, what really executed, and what the agent claimed.")
    return (f'<div style="margin:0 0 8px;{F}">'
            f'<div style="font-size:11px;color:#888;margin-bottom:3px">{note}</div>'
            + "".join(chips) + "</div>")


def _trace_swimlane_html(sc_label: str, trace) -> str:
    """Render an execution trace as a 3-column swimlane: Agent | Tool called | Result.

    Each tool row carries a nonce-decisive verification badge (VERIFIED / SILENT /
    ORCHESTRATION_MISS / HALLUCINATED) from :mod:`tool_tracing`, and a per-run rollup of
    those verdicts sits under the heading — this replaces the old separate sanity-check stage.
    """

    def h(text: str | None) -> str:
        t = _strip_emojis(str(text or ""))
        return t.replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")

    F = "font-family:'Open Sans',system-ui,sans-serif;"

    # Per-call verification: nonce-decisive reconciliation of emitted vs executed vs claimed.
    # `statuses` is one entry per emitted tool call, in dispatch order — aligned 1:1 with the
    # trace's tool_call events, so we can badge each tool row as we walk them.
    statuses = step_call_statuses(
        trace.api_messages, trace.tool_trace_log, trace.final_text or ""
    )
    summary = reconcile_summary(
        trace.api_messages, trace.tool_trace_log, trace.final_text or ""
    )

    # Group events: (assistant_text_ev, tool_call_ev, tool_result_ev, stop_ev)
    grouped: list[tuple] = []
    events = trace.events
    i = 0
    pending_text = None
    while i < len(events):
        ev = events[i]
        if ev.kind == "assistant_text" and ev.text:
            pending_text = ev
            i += 1
        elif ev.kind == "tool_call":
            res = (events[i + 1]
                   if i + 1 < len(events) and events[i + 1].kind == "tool_result"
                   else None)
            grouped.append((pending_text, ev, res, None))
            pending_text = None
            i += 2 if res else 1
        elif ev.kind in ("stop", "error"):
            grouped.append((pending_text, None, None, ev))
            pending_text = None
            i += 1
        else:
            i += 1
    if pending_text:
        grouped.append((pending_text, None, None, None))

    def hdr(label, bg):
        return (f'<th style="background:{bg};font-weight:700;font-size:12px;text-align:center;'
                f'padding:9px 12px;letter-spacing:0.2px;border-bottom:2px solid #dddddd;{F}">'
                f'{label}</th>')

    AGENT_CELL  = f"background:rgba(200,225,255,0.18);padding:9px 12px;vertical-align:top;width:33%"
    TOOL_CELL   = f"background:rgba(255,248,200,0.18);padding:9px 12px;vertical-align:top;width:34%"
    RESULT_CELL = f"background:rgba(200,240,215,0.18);padding:9px 12px;vertical-align:top;width:33%"
    ARROW = "padding:0 12px;text-align:center;font-size:12px;color:#ccc;background:#fafafa;border-top:1px solid #f0f0f0"

    def agent_card(ev):
        if not ev:
            return ""
        return (f'<div style="background:#edf2ff;border-left:3px solid #3a7cc7;border-radius:5px;'
                f'padding:8px 11px;font-size:12px;{F}">{h(ev.text)}</div>')

    def tool_card(ev):
        if not ev:
            return ""
        return (f'<div style="background:#fff8ee;border-left:3px solid #c07800;border-radius:5px;'
                f'padding:8px 11px;font-size:12px;{F}">'
                f'<strong style="font-size:12px">{h(ev.tool_name)}</strong><br>'
                f'<span style="color:#888;font-size:11px">{h(_humanize_args(ev.tool_input))}</span></div>')

    def result_card(ev):
        if not ev:
            return ""
        if ev.is_error:
            color, bg = "#c03030", "#fff0f0"
        else:
            color, bg = "#1a8a46", "#edfff4"
        return (f'<div style="background:{bg};border-left:3px solid {color};border-radius:5px;'
                f'padding:8px 11px;font-size:12px;{F}">'
                f'{h(_humanize_result(ev.tool_result, ev.is_error))}</div>')

    def status_badge(status: str, nonce: str | None) -> str:
        """A small colored chip stating the per-call verification verdict."""
        style = _VERIFY_STATUS_STYLE[status]
        title = (f"decisive nonce {nonce}" if nonce else "no nonce — no execution proof")
        return (f'<span title="{title}" style="display:inline-block;font-weight:700;'
                f'font-size:9px;text-transform:uppercase;letter-spacing:0.5px;border-radius:4px;'
                f'padding:2px 6px;margin-bottom:6px;color:{style["color"]};'
                f'background:{style["bg"]};border:1px solid {style["color"]}33;{F}">'
                f'{style["label"]}</span>')

    def result_use(j: int) -> str:
        """A short footer on a result card showing how the agent used it next."""
        if j + 1 >= len(grouped):
            return ""
        n_text, n_call, _n_res, n_stop = grouped[j + 1]
        bits: list[str] = []
        if n_text and n_text.text:
            t = _strip_emojis(n_text.text)
            bits.append(h(t if len(t) <= 130 else t[:127] + "..."))
        if n_call:
            bits.append(f'then calls <strong>{h(n_call.tool_name)}</strong>')
        elif n_stop and n_stop.kind == "stop":
            bits.append("then finishes")
        if not bits:
            return ""
        return (f'<div style="margin-top:6px;padding-top:5px;border-top:1px dashed #c9ddcf;'
                f'font-size:11px;color:#3a7cc7;{F}">&#8594; Agent uses this: {" ".join(bits)}</div>')

    tbl_rows = [
        f'<tr>{hdr("Agent", "rgba(200,225,255,0.55)")}'
        f'{hdr("Tool called", "rgba(255,248,200,0.55)")}'
        f'{hdr("Result · verification", "rgba(200,240,215,0.55)")}</tr>'
    ]

    call_idx = 0  # advances once per tool row, indexing into `statuses` in dispatch order
    for j, (text_ev, call_ev, res_ev, stop_ev) in enumerate(grouped):
        if stop_ev:
            stop_text = (f'<em style="color:#666">Run finished ({h(stop_ev.text)})</em>'
                         if stop_ev.kind == "stop"
                         else f'<strong style="color:#c03030">Run error:</strong> {h(stop_ev.text)}')
            if text_ev:
                tbl_rows.append(
                    f'<tr><td style="{AGENT_CELL}">{agent_card(text_ev)}</td>'
                    f'<td colspan="2" style="{RESULT_CELL};background:#f4f4f4">{stop_text}</td></tr>'
                )
            else:
                tbl_rows.append(
                    f'<tr><td colspan="3" style="{ARROW};padding:8px 12px;text-align:left">'
                    f'{stop_text}</td></tr>'
                )
        else:
            badge = ""
            if call_ev is not None and call_idx < len(statuses):
                s = statuses[call_idx]
                badge = status_badge(s["status"], s.get("nonce")) + "<br>"
                call_idx += 1
            result_html = badge + result_card(res_ev)
            if res_ev is not None:
                result_html += result_use(j)
            tbl_rows.append(
                f'<tr><td style="{AGENT_CELL}">{agent_card(text_ev)}</td>'
                f'<td style="{TOOL_CELL}">{tool_card(call_ev)}</td>'
                f'<td style="{RESULT_CELL}">{result_html}</td></tr>'
            )
        if j < len(grouped) - 1:
            tbl_rows.append(
                f'<tr><td style="{ARROW}">&#8595;</td>'
                f'<td style="{ARROW}"></td>'
                f'<td style="{ARROW}"></td></tr>'
            )

    heading = (f'<div style="font-weight:700;font-size:14px;margin:18px 0 8px;{F}">'
               f'{h(sc_label)}</div>'
               + _verify_rollup_html(summary["counts"]))
    table = (f'<div style="border-radius:8px;overflow:hidden;border:1px solid #dddddd;">'
             f'<table style="border-collapse:collapse;width:100%">'
             + "".join(tbl_rows) + "</table></div>")
    return heading + table


def _render_steps(pd) -> None:
    for s in pd.steps:
        st.markdown(f"**{_strip_emojis(s.name)}**  ·  performed by {s.actor}")
        st.write(_strip_emojis(s.description))
        bits = []
        if s.tools:
            bits.append(f"Uses {', '.join(s.tools)}.")
        if s.input_entities:
            bits.append(f"Reads {', '.join(s.input_entities)}.")
        if s.output_entities:
            bits.append(f"Produces {', '.join(s.output_entities)}.")
        if s.skills:
            bits.append(f"Requires skill: {', '.join(s.skills)}.")
        if s.decision_id:
            d = next((d for d in pd.decisions if d.id == s.decision_id), None)
            if d:
                bits.append(f"Decision point: {d.question}")
        if bits:
            st.caption(" ".join(bits))
        st.markdown("")


def _render_decisions(pd) -> None:
    if not pd.decisions:
        st.write("None.")
        return
    for d in pd.decisions:
        st.markdown(f"**{d.name}**")
        st.write(d.question)
        for b in d.branches:
            target = next((s.name for s in pd.steps if s.id == b.next_step_id), None)
            st.markdown(f"- If *{b.outcome}*, go to {target or 'the end of the process'}")


def _render_tools(pd) -> None:
    for t in pd.tools:
        st.markdown(f"**{t.name}**")
        st.write(t.description)
        if t.parameters:
            params = ", ".join(
                f"{p.name} ({p.type}{', required' if p.required else ', optional'})"
                for p in t.parameters
            )
            st.caption(f"Inputs: {params}")
        line = []
        if t.returns:
            line.append(f"Returns {t.returns}.")
        if t.entity:
            line.append(f"Operates on the {t.entity} record" + (f" ({t.operation})." if t.operation else "."))
        if line:
            st.caption(" ".join(line))
        st.markdown("")


def _render_entities(pd) -> None:
    for e in pd.entities:
        st.markdown(f"**{e.name}**")
        if e.description:
            st.write(e.description)
        caption = f"Fields: {', '.join(e.fields)}." if e.fields else ""
        if e.key_field:
            caption += f" Identified by {e.key_field}."
        if caption:
            st.caption(caption)
        if e.sample_records:
            st.caption("Sample records:")
            st.table(e.sample_records)
        st.markdown("")


def _render_skills(pd) -> None:
    if not pd.skills:
        st.write("None.")
        return
    for s in pd.skills:
        st.markdown(f"**{s.name}** — {s.description}" if s.description else f"**{s.name}**")


def _humanize_args(args: dict | None) -> str:
    if not args:
        return "no arguments"
    return ", ".join(f"{k} = {v}" for k, v in args.items())


def _humanize_result(result, is_error: bool) -> str:
    """Turn a tool outcome into a plain-English phrase (no JSON)."""
    if is_error:
        msg = result.get("error") if isinstance(result, dict) else result
        return f"failed — {msg}"
    if isinstance(result, dict):
        if "result" in result and isinstance(result["result"], list):
            rows = result["result"]
            if not rows:
                return result.get("note") or "found no matching records"
            return f"returned {len(rows)} record(s)"
        status = result.get("status")
        if status == "created":
            return f"created a {result.get('entity', 'record')}"
        if status == "updated":
            return f"updated {result.get('matched', 1)} {result.get('entity', 'record')}(s)"
        if status == "deleted":
            return f"deleted {result.get('matched', 0)} {result.get('entity', 'record')}(s)"
        if status == "ok":
            return result.get("note") or "completed"
    return str(result)


def _render_scenario_detail(pd, sc) -> None:
    st.markdown(f"**Goal.** {sc.goal_prompt}")
    if sc.expected_step_ids:
        names = [(pd.step(s).name if pd.step(s) else s) for s in sc.expected_step_ids]
        st.markdown("**A correct run should cover these steps:** " + ", ".join(names) + ".")
    if sc.expected_tool_calls:
        st.markdown("**And use these tools:** " + ", ".join(sc.expected_tool_calls) + ".")
    if sc.expected_tool_args:
        st.markdown("**And call tools with these arguments:**")
        for c in sc.expected_tool_args:
            arg_str = ", ".join(f"{k} = {v}" for k, v in c.args.items()) or "any arguments"
            st.markdown(f"- `{c.tool}`({arg_str}) — {c.description}")
    for f in sc.injected_failures:
        mode = "return an error" if f.mode == "error" else "return no data"
        st.markdown(f"**Injected fault.** {f.tool} is forced to {mode}: {f.message}")
    if sc.success_criteria:
        st.markdown("**Success criteria.**")
        for c in sc.success_criteria:
            st.markdown(f"- {c.description}")
    if sc.initial_state:
        seed = ", ".join(f"{len(recs)} {name} record(s)" for name, recs in sc.initial_state.items())
        st.markdown(f"**Seed data.** {seed}.")


# Display order + color + one-line blurb for each tool category in the env preview.
_ENV_CATEGORIES = [
    ("Process control", "#3a7cc7", "Reasoning aids generated from this process."),
    ("Database (SQL)", "#2f6f8f", "Query the simulated record store with SQL."),
    ("Data transformation", "#7a4fb0", "Reshape and summarize records without writing."),
    ("Workflow automation", "#c07800", "Jira-style ticketing for hand-offs and escalations."),
    ("Process tool", "#1a8a46", "Tools defined by this specific process."),
]


def _demo_fail_check(pd) -> ToolCallCheck | None:
    """A deliberately-unsatisfiable tool-call assertion, for demoing the FAIL state.

    Targets a real tool but asserts an argument value the agent will never produce, so
    the check is guaranteed to fail while still looking like a plausible assertion.
    """
    for t in pd.tools:
        if t.parameters:
            return ToolCallCheck(
                description="Demo check (deliberately wrong): expects an argument value that never occurs",
                tool=t.name, args={t.parameters[0].name: "DELIBERATELY-WRONG-VALUE"})
    if pd.tools:
        return ToolCallCheck(
            description="Demo check (deliberately wrong): expects a nonexistent argument",
            tool=pd.tools[0].name, args={"__nonexistent_arg__": "x"})
    return None


def _env_catalog_html(catalog) -> str:
    """Render the full tool catalog, grouped by category, for the environment preview."""

    def h(text: str | None) -> str:
        t = _strip_emojis(str(text or ""))
        return t.replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")

    F = "font-family:'Open Sans',system-ui,sans-serif;"
    groups: dict[str, list] = {}
    for d in catalog:
        groups.setdefault(d.category, []).append(d)

    sections: list[str] = []
    for cat, color, blurb in _ENV_CATEGORIES:
        items = groups.get(cat)
        if not items:
            continue
        cards = []
        for d in items:
            entity_h = (f' <span style="color:#888;font-size:11px">on {h(d.entity)}</span>'
                        if d.entity else "")
            fail_h = (f'<div style="color:#c03030;font-size:11px;margin-top:3px">'
                      f'In this scenario: {h(d.failure)}</div>' if d.failure else "")
            cards.append(
                f'<div style="border:1px solid #e0e0e0;border-left:3px solid {color};'
                f'border-radius:5px;padding:8px 11px;margin:5px 0;{F}">'
                f'<code style="font-size:12px;background:transparent;color:#000">{h(d.name)}</code>'
                f'{entity_h}'
                f'<div style="font-size:12px;color:#444;margin-top:2px">{h(d.behavior)}</div>'
                f'{fail_h}</div>'
            )
        sections.append(
            f'<div style="margin:12px 0 4px">'
            f'<span style="font-weight:700;font-size:13px;color:{color};{F}">{h(cat)}</span>'
            f'<span style="font-size:11px;color:#888;margin-left:8px">{h(blurb)}</span></div>'
            + "".join(cards)
        )
    return f'<div style="max-width:820px;{F}">' + "".join(sections) + "</div>"


key_ok = settings.llm_available()

# --- sidebar: run configuration only (no models, no key) ------------------------

with st.sidebar:
    st.header("Run settings")
    n_exceptions = st.slider("Exception scenarios", 0, 4, settings.default_exception_scenarios)
    restrict_tools = st.checkbox(
        "Only file-defined tools", value=True,
        help="The agent may call ONLY the tools defined in the uploaded files. The built-in "
             "control helpers (get_decision_options, evaluate_condition, check_permission) are "
             "withheld. Turn off to give the agent those built-ins too.")
    use_llm_judge = st.checkbox("LLM judge and narrative", value=True)
    inject_demo_fail = st.checkbox("Add a failing demo assertion (debug)", value=False,
                                   help="Appends one deliberately-wrong tool-call assertion to "
                                        "the first scenario so the FAIL state is visible.")
    st.divider()
    st.caption("Backend status")
    st.write("API: connected" if key_ok else "API: not configured")

st.title("Agent Simulation Harness for Process Discovery")
st.write(
    "Upload a Process Discovery export (JSON), simulate an LLM agent executing it, and "
    "measure how ready the process is for automation."
)

if not key_ok:
    st.error("No Anthropic API key configured on the backend. Set ANTHROPIC_API_KEY in the "
             "environment or a .env file, then restart the app.")
    st.stop()

# --- stage 1: process input -----------------------------------------------------


st.subheader("1. Process input")
st.caption("Drop a `process_definition.json` Process Discovery export (its workflow graph) — "
           "optionally alongside an `all_map.json` for mined statistics. The `global_catalog.json` "
           "is bundled with the harness, so you don't need to upload it: its defined tools and "
           "entities are resolved automatically.")
uploaded = st.file_uploader(
    "Process input",
    type=["json"],
    label_visibility="collapsed",
    accept_multiple_files=True,
    help="Upload a process_definition.json (must contain workflow_steps). Add an all_map.json / "
    "process_map.json for mined stats. The global_catalog is bundled and applied automatically.",
)
_file_id = ",".join(sorted(f.file_id for f in uploaded)) if uploaded else None
if uploaded and _file_id != SS.input_file_id:
    with st.spinner("Loading and converting Process Discovery export"):
        try:
            SS.pd = import_pd_files([json.loads(f.getvalue()) for f in uploaded])
            SS.input_file_id = _file_id
            SS.input_text = ", ".join(f.name for f in uploaded)
            SS.scenarios = SS.runs = SS.evals = SS.readiness = None
            SS.run_traces_html = SS.run_trace_details = None
        except json.JSONDecodeError as exc:
            st.error(f"Could not parse JSON: {exc}")
        except PDReferentialError as exc:
            st.error(f"The converted process failed integrity checks:\n\n{exc}")
        except (ValidationError, ValueError) as exc:
            st.error(f"This isn't a recognized Process Discovery export:\n\n{exc}")

# --- pipeline steps (shared by the per-stage buttons and the end-to-end runner) ---
# Each step does its work, writes its artifact into session_state, and invalidates the
# downstream artifacts. The per-stage buttons run one step; the end-to-end runner chains
# all four, feeding each result into the next.


def _build_scenarios_step(pd):
    scenarios = build_scenarios(
        pd, n_exceptions=n_exceptions, client=_client(),
        restrict_to_defined_tools=restrict_tools,
    )
    if inject_demo_fail and scenarios:
        chk = _demo_fail_check(pd)
        if chk:
            scenarios[0].expected_tool_args.append(chk)
    SS.scenarios = scenarios
    SS.runs = SS.evals = SS.readiness = None
    SS.run_traces_html = SS.run_trace_details = None
    return scenarios


def _run_all_step(pd, scenarios):
    """Run the agent autonomously on every scenario, streaming each run's tool calls live."""
    runs, html_parts, details = [], [], []
    for sc in scenarios:
        label = "Happy path" if sc.type == "happy_path" else "Exception path"
        sc_label = f"{label}: {sc.name}"
        # A live status box streams every tool call/result as it happens and persists
        # (collapsed) once the run finishes — so the tool-calling is visible in real time.
        # One scenario blowing up must not abort the batch (or the downstream stages): on an
        # unexpected error we record an error trace for it and continue with the rest.
        try:
            with st.status(f"Running — {sc_label}", expanded=True) as status:
                stream = st.empty()
                event_cards: list[str] = []

                def on_event(ev: TraceEvent, _ph=stream, _cards=event_cards,
                             _status=status, _lbl=sc_label):
                    if ev.kind == "tool_call":
                        _status.update(label=f"{_lbl} — calling {ev.tool_name}…")
                    card = _event_card_html(ev)
                    if card:
                        _cards.append(card)
                        _ph.markdown(_wrap_trace_html(_cards), unsafe_allow_html=True)

                trace, store = run_scenario(
                    pd, sc, client=_client(), on_event=on_event,
                    restrict_to_defined_tools=restrict_tools,
                )
                status.update(
                    label=f"{sc_label} — {len(trace.tool_calls())} tool call(s), "
                    f"stopped: {trace.stop_reason or 'end_turn'}",
                    state="error" if trace.error else "complete",
                    expanded=False,
                )
        except Exception as exc:
            trace = ExecutionTrace(scenario_id=sc.id)
            trace.error = f"{type(exc).__name__}: {exc}"
            trace.stop_reason = "error"
            store = EntityStore(pd, sc)
            st.error(f"Scenario '{sc.name}' failed to run — continuing with the rest.")
            st.exception(exc)
        html_parts.append(_trace_swimlane_html(sc_label, trace))
        details.append((sc_label, trace))
        runs.append((sc, trace, store))
    SS.runs = runs
    SS.run_traces_html = "\n".join(html_parts)
    SS.run_trace_details = details
    SS.evals = SS.readiness = None
    return runs


def _evaluate_step(pd, runs):
    judge_client = _client() if use_llm_judge else None
    evals = [(sc, evaluate(pd, sc, trace, store, client=judge_client))
             for sc, trace, store in runs]
    SS.evals = evals
    SS.readiness = None
    return evals


def _readiness_step(pd, evals):
    narrative_client = _client() if use_llm_judge else None
    SS.readiness = build_readiness(pd, evals, client=narrative_client)
    return SS.readiness


def _run_entire_harness(pd):
    """Chain every stage end-to-end: scenarios -> live agent runs -> evaluation -> readiness."""
    st.markdown("**Designing simulation scenarios…**")
    with st.spinner("Building scenarios"):
        scenarios = _build_scenarios_step(pd)
    if not scenarios:
        st.error("No scenarios were generated — cannot continue the run.")
        return
    st.markdown(f"**Running the agent on {len(scenarios)} scenario(s)…**")
    runs = _run_all_step(pd, scenarios)
    st.markdown("**Scoring every run…**")
    with st.spinner("Evaluating"):
        evals = _evaluate_step(pd, runs)
    st.markdown("**Aggregating the automation-readiness report…**")
    with st.spinner("Building readiness report"):
        _readiness_step(pd, evals)
    st.success("Full harness run complete — every stage below is populated.")


pd = SS.pd
if pd is not None:
    st.write(f"Process: **{pd.name}** ({pd.domain}) — {len(pd.steps)} steps, "
             f"{len(pd.decisions)} decisions, {len(pd.tools)} tools, "
             f"{len(pd.entities)} entities, {len(pd.skills)} skills")
    for w in pd.warnings():
        st.warning(w)

    st.markdown("**Process map**")
    st.caption("Swimlane view — Agent: steps the AI performs; "
               "Tools: what each step calls; Human: steps a person performs. "
               "Flow runs top to bottom.")
    st.markdown(_swimlane_html(pd), unsafe_allow_html=True)

    c1, c2 = st.columns(2)
    with c1.expander("Step details"):
        _render_steps(pd)
    with c2.expander("Decisions"):
        _render_decisions(pd)
    with c1.expander("Tools"):
        _render_tools(pd)
    with c2.expander("Entities (with sample records)"):
        _render_entities(pd)
    with c2.expander("Skills"):
        _render_skills(pd)

    st.divider()
    st.markdown("**Run the whole harness in one go**")
    st.caption("The agent loop runs through the entire harness end-to-end — it builds the "
               "scenarios, runs the agent live on each, evaluates the runs, and produces the "
               "readiness report, feeding each result into the next with no clicking through. "
               "Every stage below fills in as it goes. (Or run the stages one at a time below.)")
    if st.button("Run entire harness end-to-end", type="primary"):
        try:
            _run_entire_harness(pd)
        except Exception as exc:
            # Friendly message + the full traceback — this is a debug harness, so don't
            # swallow what actually went wrong.
            st.error(f"End-to-end run failed: {exc}")
            st.exception(exc)

# --- stage 2: scenario building -------------------------------------------------

if pd is not None:
    st.subheader("2. Scenarios")
    if st.button("Build scenarios"):
        with st.spinner("Designing simulation scenarios"):
            try:
                _build_scenarios_step(pd)
            except Exception as exc:
                st.error(f"Scenario building failed: {exc}")
                st.exception(exc)

scenarios = SS.scenarios
if scenarios:
    cols = st.columns(min(3, len(scenarios)))
    for i, sc in enumerate(scenarios):
        with cols[i % len(cols)]:
            label = "Happy path" if sc.type == "happy_path" else "Exception path"
            st.markdown(f"**{label} — {sc.id}**")
            st.markdown(f"*{sc.name}*")
            st.caption(sc.goal_prompt)
            with st.expander("details"):
                _render_scenario_detail(pd, sc)

# --- stage 3: simulated environment preview -------------------------------------

if scenarios:
    st.subheader("3. Simulated environment")
    st.caption(
        "The deterministic mock platform the agent runs against: every tool it can call, "
        "what each one does, the seed data each scenario starts with, and any injected faults. "
        "No model calls here — this is exactly what the run in the next step uses."
    )
    preview_reg = MockToolRegistry(pd, EntityStore(pd), restrict_to_defined_tools=restrict_tools)
    st.markdown("**Tools available to the agent**")
    st.markdown(_env_catalog_html(preview_reg.catalog()), unsafe_allow_html=True)

    st.markdown("**Per-scenario seed data and injected faults**")
    for sc in scenarios:
        label = "Happy path" if sc.type == "happy_path" else "Exception path"
        with st.expander(f"{label}: {sc.name}"):
            seeded = {name: recs for name, recs in EntityStore(pd, sc).snapshot().items() if recs}
            if seeded:
                for name, recs in seeded.items():
                    st.caption(f"{name} — {len(recs)} seed record(s)")
                    st.table(recs)
            else:
                st.caption("No seed records — the store starts empty.")
            if sc.injected_failures:
                st.markdown("**Injected faults**")
                for f in sc.injected_failures:
                    mode = "is forced to return an error" if f.mode == "error" else "is forced to return no data"
                    st.markdown(f"- `{f.tool}` {mode}: {f.message}")
            else:
                st.caption("No injected faults — every tool behaves normally.")

# --- stage 4: run simulation ----------------------------------------------------

if scenarios:
    st.subheader("4. Run simulation")
    st.caption("Each agent runs live — watch it call its tools (and see the results) in real time.")
    if st.button("Run agent on all scenarios", type="primary"):
        _run_all_step(pd, scenarios)
    if SS.run_traces_html:
        st.markdown(SS.run_traces_html, unsafe_allow_html=True)
        for sc_label, trace in (SS.run_trace_details or []):
            _render_trace_detail(sc_label, trace)

# --- stage 5: evaluation --------------------------------------------------------

if SS.runs:
    st.subheader("5. Evaluation")
    if st.button("Evaluate runs"):
        with st.spinner("Scoring runs"):
            _evaluate_step(pd, SS.runs)

if SS.evals:
    for sc, ev in SS.evals:
        st.markdown(f"**{sc.name}** — overall {ev.overall(DIMENSION_WEIGHTS):.0%}")
        cols = st.columns(4)
        for col, dim in zip(cols, EvalResult.DIMENSIONS):
            ds = getattr(ev, dim)
            col.metric(dim.replace("_", " ").title(), f"{ds.score:.0%}")
            col.caption(_strip_emojis(ds.rationale))
        checks = ev.tool_usage.details.get("tool_call_checks")
        if checks:
            st.caption("Tool-call assertions (did the agent call the right tool with the "
                       "right arguments?):")
            for r in checks:
                mark = "PASS" if r["passed"] else "FAIL"
                args = ", ".join(f"{k} = {v}" for k, v in r["args"].items()) or "any arguments"
                st.markdown(f"- **[{mark}]** `{r['tool']}`({args}) — {_strip_emojis(r['check'])} "
                            f"(matched {r['matched']}/{r['need']})")

# --- stage 6: readiness report (input vs. where the agent can improve) ----------

if SS.evals:
    st.subheader("6. Automation-readiness report")
    if st.button("Build readiness report", type="primary"):
        with st.spinner("Aggregating"):
            _readiness_step(pd, SS.evals)

rep = SS.readiness
if rep is not None:
    st.markdown(f"### {rep.level} — {rep.overall_score:.0%}")
    st.write(_strip_emojis(rep.summary))

    left, right = st.columns(2)
    with left:
        st.markdown("#### Original input")
        st.caption("The PD map file provided to the harness.")
        with st.container(border=True):
            st.write(f"📄 {SS.input_text}" if SS.input_text else "")
        st.markdown("**Discovered process**")
        st.write(f"{pd.name} — {len(pd.steps)} steps, {len(pd.decisions)} decisions, "
                 f"{len(pd.tools)} tools, {len(pd.entities)} entities")

    with right:
        st.markdown("#### Where the agent can improve")
        improvements = _collect_improvements(SS.evals, rep)
        if improvements:
            for item in improvements:
                st.markdown(f"- {_strip_emojis(item)}")
        else:
            st.write("No material weaknesses found across the simulated scenarios.")

    if rep.strengths:
        with st.expander("What worked well"):
            for s in rep.strengths:
                st.markdown(f"- {_strip_emojis(s)}")
