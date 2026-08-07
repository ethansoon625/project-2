"""Browser app for the Agent Simulation Harness for Process Discovery.

Flow: upload a process_definition.json and a global_catalog.json (tools/entities; optionally
an all_map.json) -> build simulation scenarios -> run an LLM agent (with live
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
import threading

import streamlit as st
from dotenv import load_dotenv
from pydantic import ValidationError

from sim_harness import llm
from sim_harness.agent_runner import run_scenario
from sim_harness.config import get_settings
from sim_harness.evaluator import evaluate
from sim_harness.mock_env import (
    BACKING_CONTROL,
    BACKING_CRUD,
    BACKING_TEMPLATED,
    CATEGORY_VALIDATION,
    EntityStore,
    MockToolRegistry,
    _auth_kind,
    classify_output_backing,
    classify_tool_category,
    merge_initial_states,
)
from sim_harness.pd_map_import import import_pd_files
from sim_harness.store_cache import save_store_state
from sim_harness.tool_value_cache import (
    ToolValueCache,
    build_tool_value_cache,
    default_cache_dir,
)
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
    INVALID,
    ORCHESTRATION_MISS,
    SILENT,
    VERIFIED,
    reconcile_summary,
    record_dispatch,
    reset_log,
    step_call_statuses,
)
from session_cleanup import SessionRegistry, watch_for_tab_close

load_dotenv()
st.set_page_config(page_title="Agent Simulation Harness", layout="wide")

settings = get_settings()

# Where manually-saved store snapshots are written (see the manual sandbox "Save store state").
# Overridable via SIM_HARNESS_CACHE_DIR; defaults to a `cache/` folder beside app.py.
CACHE_DIR = os.environ.get("SIM_HARNESS_CACHE_DIR") or os.path.join(
    os.path.dirname(os.path.abspath(__file__)), "cache")
SS = st.session_state
for key in ("input_text", "input_file_id", "pd", "scenarios", "runs", "evals", "readiness",
            "run_traces_html", "run_trace_details",
            "manual_store", "manual_reg", "manual_ident"):
    SS.setdefault(key, None)
SS.setdefault("manual_log", [])

# --- the per-tool value cache: the ONE source of expected values in the UI -------
# Every "expected input/output" this app shows, every manual-form pre-fill, and every manual
# tool result comes from the JSON files under cache/tool_values/ (written by
# build_tool_value_cache after scenarios are built) — never from a second, live-derived
# source. Before that folder exists there are no expected values, and the UI says so.
_VALUE_CACHE: ToolValueCache | None = None


def _value_cache() -> ToolValueCache:
    """The loaded value cache, read once per Streamlit rerun.

    Streamlit re-executes this module top-to-bottom on every rerun, so the module-global memo
    naturally scopes to one rerun — a handful of small JSON files read once per interaction
    rather than once per widget. :func:`_invalidate_value_cache` drops the memo mid-rerun after
    a rebuild.
    """
    global _VALUE_CACHE
    if _VALUE_CACHE is None:
        _VALUE_CACHE = ToolValueCache.load(default_cache_dir())
    return _VALUE_CACHE


def _invalidate_value_cache() -> None:
    """Forget the memo so the next :func:`_value_cache` re-reads the folder.

    Called right after ``build_tool_value_cache`` rewrites the files, so surfaces rendered
    *below* the build in the same rerun (e.g. the manual sandbox) see the new values instead
    of the pre-build snapshot.
    """
    global _VALUE_CACHE
    _VALUE_CACHE = None


def _cached_credentials(tool_input: dict) -> dict[str, str]:
    """The credential-ish keys of a RECORDED tool input, keyed by parameter name.

    ``_auth_kind`` is used only to *classify* which keys are credentials (username/password/
    otp/token) — the values come from the cached input itself, so what's displayed can't drift
    from what the folder holds.
    """
    if not isinstance(tool_input, dict):
        return {}
    return {k: str(v) for k, v in tool_input.items() if _auth_kind(k)}


# --- delete the recorded values when the last browser tab closes -----------------
# Recorded values shouldn't outlive the session that produced them. Closing a tab ends a
# Streamlit session but leaves the server running, so cleanup hangs off session liveness (see
# session_cleanup): each rerun registers its session id, and a single daemon thread wipes
# cache/tool_values/ once no registered session has been active for the grace period (long
# enough that a page refresh, which briefly drops to zero sessions, keeps the cache).
#
# Both singletons are @st.cache_resource, which is per-PROCESS and survives reruns — this
# module's globals do not, since Streamlit re-executes the script top-to-bottom every rerun.


@st.cache_resource
def _session_registry() -> SessionRegistry:
    """The process-wide set of session ids the watcher checks for liveness."""
    return SessionRegistry()


@st.cache_resource
def _start_tab_close_cleanup(cache_dir: str) -> threading.Thread:
    """Start the one watcher thread for this server process (keyed by the cache dir)."""
    thread = threading.Thread(
        target=watch_for_tab_close,
        args=(_session_registry(), cache_dir),
        name="tool-values-tab-close-cleanup",
        daemon=True,
    )
    thread.start()
    return thread


def _register_session_for_cleanup() -> None:
    """Note this rerun's session as live, and make sure the watcher is running.

    A no-op without a script-run context or runtime (bare ``python``/import), where there are no
    sessions to watch.
    """
    from streamlit import runtime
    from streamlit.runtime.scriptrunner_utils.script_run_context import get_script_run_ctx

    ctx = get_script_run_ctx()
    if ctx is None or not runtime.exists():
        return
    _session_registry().add(ctx.session_id)
    _start_tab_close_cleanup(str(default_cache_dir()))


_register_session_for_cleanup()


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


# --- Anthropic client via the Snowflake sfproxy --------------------------------------
# The harness reaches Claude through a corporate proxy (sfproxy) that authenticates with a
# Bearer JWT — NOT an sk-ant API key. We wire that proxy config explicitly here so the app
# does not silently depend on whatever the launching shell happens to export, and so we never
# send an sk-ant x-api-key (which the proxy rejects with 401 "invalid or expired token").
# The base URL and any custom headers have sensible defaults but stay env-overridable; the
# Bearer token is a rotating secret and is only ever read from the environment, never hardcoded.
_PROXY_BASE_URL = os.environ.get("ANTHROPIC_BASE_URL") or "https://sfproxy.us.cloud.uniphore.com"


def _proxy_headers() -> dict[str, str]:
    """Parse ANTHROPIC_CUSTOM_HEADERS (newline/comma-separated ``Name: Value`` pairs) to a dict."""
    headers: dict[str, str] = {}
    for part in re.split(r"[\n,]", os.environ.get("ANTHROPIC_CUSTOM_HEADERS", "")):
        name, sep, value = part.partition(":")
        if sep and name.strip():
            headers[name.strip()] = value.strip()
    return headers


def _proxy_auth_token() -> str | None:
    """The Bearer token the sfproxy authenticates with (never an sk-ant key)."""
    return os.environ.get("ANTHROPIC_AUTH_TOKEN") or None


def _client() -> llm.LLMClient:
    """Build the Anthropic client. Prefer the sfproxy (Bearer auth + custom headers); fall back
    to a direct sk-ant key only when no proxy token is configured (e.g. local dev)."""
    token = _proxy_auth_token()
    if token:
        return llm.get_client(
            base_url=_PROXY_BASE_URL, auth_token=token, default_headers=_proxy_headers()
        )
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


def _tool_disclosure_html(tool, label_html: str, h, F: str, *, base_style: str) -> str:
    """A tool name that expands to its Entity/Operation on click (native ``<details>``).

    Streamlit strips JavaScript from injected HTML, so the click affordance is the
    sanitizer-safe ``<details>``/``<summary>`` disclosure — no JS. Falls back to a plain
    static chip when the ``Tool`` object isn't resolvable (``tool is None``).
    """
    if tool is None:
        return f'<span style="{base_style}">{label_html}</span>'
    ent = h(tool.entity or "—")
    op = h(tool.operation or "—")
    detail = (f'<div style="font-size:11px;color:#555;margin-top:4px;{F}">'
              f'Entity: <strong>{ent}</strong> &middot; Operation: <strong>{op}</strong></div>')
    return (f'<details style="display:inline-block;vertical-align:top;{base_style}">'
            f'<summary style="cursor:pointer;list-style-position:inside">{label_html}</summary>'
            f'{detail}</details>')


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

    tool_by_name = {t.name: t for t in pd.tools}
    CHIP = ("background:#fffce0;border:1px solid #c9a02c;border-radius:5px;"
            "padding:4px 9px;margin:3px 2px;font-size:12px;font-family:monospace")

    def tool_chip(name):
        return _tool_disclosure_html(tool_by_name.get(name), h(name), h, F, base_style=CHIP)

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


def _origin_pill(label: str, color: str) -> str:
    """A filled pill denoting an event's ORIGIN — Decision (agent) / Result (environment) /
    System — so a trace reads unambiguously as decision-then-result."""
    return (f'<span style="font-weight:700;font-size:10px;text-transform:uppercase;'
            f'letter-spacing:0.6px;color:#ffffff;background:{color};padding:1px 7px;'
            f'border-radius:3px;margin-right:8px">{label}</span>')


def _event_card_html(ev: TraceEvent) -> str | None:
    """Render one trace event as an HTML card, or None to skip.

    Two orthogonal signals are shown: the left border/background encodes the event *kind*
    (reasoning / action / result / stop), and the leading pill denotes its *origin* —
    ``Decision`` (the agent chose this) vs ``Result`` (the environment returned this).
    """

    def h(text: str | None) -> str:
        t = _strip_emojis(text or "")
        return t.replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")

    F = "font-family:'Open Sans',system-ui,sans-serif;"
    base = f"padding:10px 14px;margin:5px 0;border-radius:6px;font-size:13px;{F}"

    if ev.kind == "assistant_text" and ev.text:
        return (f'<div style="{base}background:#edf2ff;border-left:4px solid #3a7cc7">'
                f'{_origin_pill("Decision", "#3a7cc7")}'
                f'<span style="color:#3a7cc7;font-weight:600">agent reasoning</span> &mdash; '
                f'{h(ev.text)}</div>')

    if ev.kind == "tool_call":
        return (f'<div style="{base}background:#fff8ee;border-left:4px solid #c07800">'
                f'{_origin_pill("Decision", "#3a7cc7")}'
                f'<span style="color:#c07800;font-weight:600">agent calls</span> '
                f'<code style="font-size:12px;background:transparent">{h(ev.tool_name)}</code>'
                f' &mdash; {h(_humanize_args(ev.tool_input))}</div>')

    if ev.kind == "tool_result":
        color, bg = ("#c03030", "#fff0f0") if ev.is_error else ("#1a8a46", "#edfff4")
        verb = "environment errors" if ev.is_error else "environment returns"
        return (f'<div style="{base}background:{bg};border-left:4px solid {color}">'
                f'{_origin_pill("Result", color)}'
                f'<span style="color:{color};font-weight:600">{verb}</span> '
                f'<code style="font-size:12px;background:transparent">{h(ev.tool_name or "")}</code>'
                f' &mdash; {h(_humanize_result(ev.tool_result, ev.is_error))}</div>')

    if ev.kind == "stop":
        return (f'<div style="{base}background:#f4f4f4;border-left:4px solid #aaaaaa;color:#666">'
                f'{_origin_pill("System", "#888888")}<em>Run finished ({h(ev.text)})</em></div>')

    if ev.kind == "error":
        return (f'<div style="{base}background:#fff0f0;border-left:4px solid #c03030">'
                f'{_origin_pill("System", "#888888")}'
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
        st.caption("Each row pairs a **Decision** (the tool + arguments the agent chose) with "
                   "the **Result** (what the mock environment returned).")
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
                st.caption("Decision — input the agent chose")
                st.json(ev.tool_input or {})
            with col_out:
                verb = "Result — error from environment" if (res and res.is_error) \
                    else "Result — output from environment"
                st.caption(verb)
                st.json(res.tool_result if res else {})


# Per-call verification verdict styling, keyed by tool_tracing status.
_VERIFY_STATUS_STYLE = {
    VERIFIED: {"label": "Verified", "color": "#1a8a46", "bg": "#edfff4"},
    INVALID: {"label": "Invalid", "color": "#b5480b", "bg": "#fff2e8"},
    SILENT: {"label": "Silent", "color": "#777777", "bg": "#f4f4f4"},
    ORCHESTRATION_MISS: {"label": "Orchestration miss", "color": "#c07800", "bg": "#fff8ee"},
    HALLUCINATED: {"label": "Hallucinated", "color": "#c03030", "bg": "#fff0f0"},
}


# Per-result "how did the mock produce this output" styling (store-backed vs canned).
_BACKING_STATUS_STYLE = {
    BACKING_CRUD: {"label": "Store-backed", "color": "#2f6f9f", "bg": "#eef4fb"},
    BACKING_TEMPLATED: {"label": "Templated", "color": "#6a737d", "bg": "#f0f2f4"},
    BACKING_CONTROL: {"label": "Built-in", "color": "#999999", "bg": "#f4f4f4"},
}

def _verify_rollup_html(counts: dict) -> str:
    """A one-line legend + per-status counts for a run's tool verification."""
    F = "font-family:'Open Sans',system-ui,sans-serif;"
    chips = []
    for status in (VERIFIED, INVALID, SILENT, ORCHESTRATION_MISS, HALLUCINATED):
        style = _VERIFY_STATUS_STYLE[status]
        n = counts.get(status, 0)
        weight = "700" if (n and status in (HALLUCINATED, ORCHESTRATION_MISS, INVALID)) else "600"
        chips.append(
            f'<span style="display:inline-block;margin-right:10px;font-size:11px;'
            f'font-weight:{weight};color:{style["color"]};{F}">'
            f'&#9679; {style["label"]}: {n}</span>'
        )
    note = ("Tool verification: each call the model emitted is cross-checked against what "
            "really executed (matched by tool name and arguments).")
    return (f'<div style="margin:0 0 8px;{F}">'
            f'<div style="font-size:11px;color:#888;margin-bottom:3px">{note}</div>'
            + "".join(chips) + "</div>")


def _trace_swimlane_html(sc_label: str, trace, pd=None) -> str:
    """Render an execution trace as a 3-column swimlane: Agent | Tool called | Result.

    Each tool row carries three badges: a *verification* verdict (VERIFIED /
    ORCHESTRATION_MISS, from :mod:`tool_tracing`, by matching emitted calls to recorded
    executions) proving the call really executed; and — when ``pd`` is supplied — a *backing*
    verdict (Store-backed /
    Templated / Built-in) saying how the mock produced the result, plus an *output-conformance*
    verdict (Expected / Partial / Off-schema / No declared output) saying whether the result
    matched the shape the tool declares in ``returns_fields``. A per-run rollup of the
    verification verdicts sits under the heading (this replaces the old sanity-check stage).
    """
    tool_by_name = {t.name: t for t in pd.tools} if pd is not None else {}

    def h(text: str | None) -> str:
        t = _strip_emojis(str(text or ""))
        return t.replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")

    F = "font-family:'Open Sans',system-ui,sans-serif;"

    # Per-call verification: reconciliation of emitted vs executed calls (by name + args).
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
        name_html = f'<strong style="font-size:12px">{h(ev.tool_name)}</strong>'
        name_html = _tool_disclosure_html(
            tool_by_name.get(ev.tool_name), name_html, h, F, base_style=""
        )
        return (f'<div style="background:#fff8ee;border-left:3px solid #c07800;border-radius:5px;'
                f'padding:8px 11px;font-size:12px;{F}">'
                f'{name_html}<br>'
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
        title = {
            VERIFIED: "matched a recorded execution that passed its schema validation",
            INVALID: "executed, but the input/output failed its per-tool schema validation",
            ORCHESTRATION_MISS: "no matching execution recorded",
        }.get(status, "matched a recorded execution" if nonce else "no matching execution recorded")
        return (f'<span title="{title}" style="display:inline-block;font-weight:700;'
                f'font-size:9px;text-transform:uppercase;letter-spacing:0.5px;border-radius:4px;'
                f'padding:2px 6px;margin-bottom:6px;color:{style["color"]};'
                f'background:{style["bg"]};border:1px solid {style["color"]}33;{F}">'
                f'{style["label"]}</span>')

    def backing_badge(res_ev) -> str:
        """A chip stating how the mock produced the result: store-backed CRUD vs templated."""
        if res_ev is None:
            return ""
        tool = tool_by_name.get(res_ev.tool_name)
        status = classify_output_backing(tool)
        style = _BACKING_STATUS_STYLE[status]
        titles = {
            BACKING_CRUD: (f"real CRUD against the {tool.entity} store — grounded and "
                           f"reproducible" if tool and tool.entity else "real store-backed CRUD"),
            BACKING_TEMPLATED: ("canned response shaped from declared fields / echoed inputs — "
                                "the mock does not truly model this tool"),
            BACKING_CONTROL: "a built-in control tool, not part of the process definition",
        }
        return (f'<span title="{h(titles[status])}" style="display:inline-block;font-weight:700;'
                f'font-size:9px;text-transform:uppercase;letter-spacing:0.5px;border-radius:4px;'
                f'padding:2px 6px;margin:0 0 6px 4px;color:{style["color"]};'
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
        f'<tr>{hdr("Agent decision", "rgba(200,225,255,0.55)")}'
        f'{hdr("Agent decision · tool call", "rgba(255,248,200,0.55)")}'
        f'{hdr("Environment result · verification", "rgba(200,240,215,0.55)")}</tr>'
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
                badge = (status_badge(s["status"], s.get("nonce"))
                         + backing_badge(res_ev) + "<br>")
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
    """One expander per tool, showing the concrete expected input/output VALUES recorded for it
    under ``cache/tool_values/``.

    These are the same bytes the manual sandbox pre-fills and replays, and the same pairs the
    agent run replays — one source, so the map can't disagree with the folder. A tool with no
    file yet (scenarios not built, or no scenario references it) has no expected values, and
    that's what's shown rather than the catalog's declared schema standing in for them.
    """
    cache = _value_cache()
    for t in pd.tools:
        binding = ""
        if t.entity:
            binding = f" · {t.operation or 'acts'} on {t.entity}"
        with st.expander(f"{t.name}{binding}"):
            # Denote how the mock will handle this tool: its entity, operation, and category.
            category = classify_tool_category(t)
            st.markdown(
                f"**Category:** {category}  ·  **Entity:** {t.entity or '—'}  ·  "
                f"**Operation:** {t.operation or '—'}"
            )
            st.caption({
                "Data-matching": "Store-backed: matches your input against the entity store "
                                 "and returns real records.",
                "Validation": "Checks a secret input (e.g. password/otp) against the run's "
                              "generated value; wrong input fails.",
                "Templated": "No backend: returns a synthesized success shaped from its output "
                             "fields (input is not matched against anything).",
            }[category])
            values = cache.values_for(t.name)
            # A validation tool has ONE correct credential set — read it out of the RECORDED
            # input so the displayed values are literally the ones that authenticate.
            if category == CATEGORY_VALIDATION:
                auth = _cached_credentials(cache.first_expected_input(t.name))
                if auth:
                    st.markdown("**Correct credentials:** "
                                + ", ".join(f"`{k}` = `{v}`" for k, v in auth.items()))
            if t.description:
                st.write(t.description)

            if not values["expected"] and not values["error_handling"]:
                st.caption("No expected values yet — build the scenarios to generate "
                           "cache/tool_values/ for this tool.")
                continue

            for call in values["expected"]:
                st.markdown("**Expected input**")
                st.json(call.get("input") or {})
                st.markdown("**Expected output**")
                st.json(call.get("output"))
            if values["error_handling"]:
                st.markdown("**Error handling**")
                for call in values["error_handling"]:
                    st.caption("Input")
                    st.json(call.get("input") or {})
                    st.caption("Output")
                    st.json(call.get("output"))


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
                return "found no matching records"
            return f"returned {len(rows)} record(s)"
        status = result.get("status")
        if status == "created":
            return f"created a {result.get('entity', 'record')}"
        if status == "updated":
            return f"updated {result.get('matched', 1)} {result.get('entity', 'record')}(s)"
        if status == "deleted":
            return f"deleted {result.get('matched', 0)} {result.get('entity', 'record')}(s)"
        if status == "ok":
            return "completed"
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
    # When the process authenticates, surface the ONE correct credential set: the happy path
    # authenticates with it; an exception path testing a bad login is read against it. Read out
    # of the RECORDED expected inputs under cache/tool_values/ — the same values the map shows
    # and the manual form pre-fills — so there's no second source to drift from. Hidden until
    # the folder exists.
    cache = _value_cache()
    creds: dict[str, str] = {}
    for t in pd.tools:
        if classify_tool_category(t) == CATEGORY_VALIDATION:
            creds.update(_cached_credentials(cache.first_expected_input(t.name)))
    if creds:
        cred_str = ", ".join(f"`{k}` = `{v}`" for k, v in creds.items())
        note = ("happy path authenticates with these"
                if sc.type == "happy_path" else "the one correct login, for reference")
        st.markdown(f"**Correct credentials** ({note}). {cred_str}")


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


# Reachable via the sfproxy Bearer token OR a direct sk-ant key (settings.llm_available()).
key_ok = bool(_proxy_auth_token()) or settings.llm_available()

# --- sidebar: run configuration only (no models, no key) ------------------------

with st.sidebar:
    st.header("Run settings")
    n_exceptions = st.slider("Exception scenarios", 0, 4, settings.default_exception_scenarios)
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
    st.error("No Anthropic credentials on the backend. Set ANTHROPIC_AUTH_TOKEN (the sfproxy "
             "Bearer token) — or ANTHROPIC_API_KEY for a direct connection — in the environment, "
             "then restart the app.")
    st.stop()

# --- stage 1: process input -----------------------------------------------------


st.subheader("1. Process input")
st.caption("Drop a `process_definition.json` Process Discovery export (its workflow graph) "
           "**together with** a `global_catalog.json` that defines its tools and entities — the "
           "uploaded catalog is the applicable tool set for this session. Optionally add an "
           "`all_map.json` for mined statistics.")
uploaded = st.file_uploader(
    "Process input",
    type=["json"],
    label_visibility="collapsed",
    accept_multiple_files=True,
    help="Upload a process_definition.json (must contain workflow_steps) AND a global_catalog.json "
    "(tool_definitions / entity_definitions — required, defines the usable tools). Add an "
    "all_map.json / process_map.json for mined stats.",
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
    scenarios = build_scenarios(pd, n_exceptions=n_exceptions, client=_client())
    if inject_demo_fail and scenarios:
        chk = _demo_fail_check(pd)
        if chk:
            scenarios[0].expected_tool_args.append(chk)
    SS.scenarios = scenarios
    SS.runs = SS.evals = SS.readiness = None
    SS.run_traces_html = SS.run_trace_details = None
    # Mock the scenarios into the per-tool value cache so agent runs can replay expected
    # outputs (one JSON file per exercised tool, under cache/tool_values/).
    build_tool_value_cache(pd, scenarios)
    # Drop the per-rerun memo so anything rendered below this build (the manual sandbox) reads
    # the values just written rather than the pre-build snapshot.
    _invalidate_value_cache()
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
        html_parts.append(_trace_swimlane_html(sc_label, trace, pd))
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


# --- manual tool sandbox (human drives the recorded values, no agent/model) ------
# The human picks a tool, fills in its inputs, and the call is resolved STRICTLY against
# cache/tool_values/: an exact recorded expected input replays its recorded output, a recorded
# error input replays its error, and anything else is a miss. The folder is the only source, so
# nothing is returned that isn't in it — no live mock dispatch, and hence no store mutation.


def _default_text(value: object) -> str:
    """Render a cached input value as text for a pre-filled widget.

    Recorded inputs aren't all strings — dicts/lists round-trip as JSON (matching the "enter
    JSON" text areas), everything else stringifies. ``None`` pre-fills as blank so the field
    is treated as omitted rather than sending the literal "None".
    """
    if value is None:
        return ""
    if isinstance(value, (dict, list)):
        return json.dumps(value)
    return str(value)


def _manual_tool_form(
    tool_schema: dict, defaults: dict | None = None
) -> tuple[dict | None, bool, str | None]:
    """Render inputs for one tool schema inside a form.

    ``defaults`` pre-fills widgets by parameter name from the tool's RECORDED expected input
    (``cache/tool_values/``), so the offered call is one the cache will actually replay. Values
    of any JSON type are accepted: booleans drive the checkbox, dicts/lists are dumped into the
    JSON text areas, everything else is stringified. An absent key leaves the field blank.

    Returns ``(payload, submitted, error)``: ``payload`` is the coerced input dict (or None
    if not submitted / invalid), ``submitted`` whether the Call button was pressed, and
    ``error`` a validation message to show (blank optional fields are omitted, so an upsert
    with no key takes its create path just like a real agent call would).
    """
    defaults = defaults or {}
    name = tool_schema["name"]
    schema = tool_schema.get("input_schema", {})
    props = schema.get("properties", {}) or {}
    required = set(schema.get("required", []) or [])
    with st.form(key=f"manual_form_{name}"):
        if tool_schema.get("description"):
            st.caption(tool_schema["description"])
        raw: dict[str, tuple[str, object]] = {}
        for pname, spec in props.items():
            spec = spec or {}
            ptype = spec.get("type", "string")
            label = f"{pname} *" if pname in required else pname
            help_ = spec.get("description", "")
            wkey = f"manual_{name}_{pname}"
            if ptype == "boolean":
                raw[pname] = ("bool", st.checkbox(
                    label, value=bool(defaults.get(pname, False)), help=help_, key=wkey))
            elif ptype in ("object", "array"):
                raw[pname] = ("json", st.text_area(
                    label, value=_default_text(defaults.get(pname)),
                    help=(help_ + "  (enter JSON)").strip(), key=wkey,
                    placeholder="{}" if ptype == "object" else "[]"))
            else:
                raw[pname] = (ptype, st.text_input(
                    label, value=_default_text(defaults.get(pname)), help=help_, key=wkey))
        submitted = st.form_submit_button(f"Call {name}", type="primary")
    if not submitted:
        return None, False, None

    payload: dict[str, object] = {}
    for pname, (kind, val) in raw.items():
        if kind == "bool":
            payload[pname] = val
            continue
        if isinstance(val, str) and val.strip() == "":
            continue  # omit blank optionals
        if kind == "json":
            try:
                payload[pname] = json.loads(val)
            except json.JSONDecodeError as exc:
                return None, True, f"`{pname}` is not valid JSON: {exc}"
        elif kind == "integer":
            try:
                payload[pname] = int(val)
            except ValueError:
                return None, True, f"`{pname}` must be an integer."
        elif kind == "number":
            try:
                payload[pname] = float(val)
            except ValueError:
                return None, True, f"`{pname}` must be a number."
        else:
            payload[pname] = val

    missing = [r for r in required if r not in payload]
    if missing:
        return None, True, f"Missing required field(s): {', '.join(missing)}."
    return payload, True, None


def _new_manual_env(pd, scenario):
    """Build a fresh store + registry for the manual sandbox and clear its call log.

    Imported entities carry no seed rows, so the plain-PD ("None") environment would start
    empty and every read tool would return "no record". When no specific scenario is chosen,
    seed the store from the union of all generated scenarios' ``initial_state`` so manual
    reads/updates have data to hit — the same data the agent's runs saw.
    """
    store = EntityStore(pd, scenario)
    if scenario is None and SS.scenarios:
        for entity, records in merge_initial_states(SS.scenarios).items():
            for record in records:
                store.insert(entity, record)
    SS.manual_store = store
    SS.manual_reg = MockToolRegistry(pd, store, scenario)
    SS.manual_log = []
    # Clear the module-global trace log so nonces minted for this env's manual calls are
    # scoped to (and unique within) the visible call history — matching run_scenario, which
    # also resets the log per run.
    reset_log()


def _simulation_call_log() -> list[dict]:
    """The tool calls the agent made across all scenario runs, newest-first.

    Pairs each ``tool_call`` trace event (its input) with the following ``tool_result`` (its
    output + error flag). Shaped like the manual call log so :func:`save_store_state` can group
    it by tool. Newest-first because ``save_store_state`` reverses to chronological order.
    """
    calls: list[dict] = []
    for _sc, trace, _store in (SS.runs or []):
        pending: dict | None = None
        for ev in trace.events:
            if ev.kind == "tool_call":
                pending = {"tool": ev.tool_name, "input": ev.tool_input or {}}
            elif ev.kind == "tool_result" and pending is not None:
                pending["output"] = ev.tool_result
                pending["is_error"] = bool(ev.is_error)
                calls.append(pending)
                pending = None
    calls.reverse()  # save_store_state expects newest-first, then reverses to chronological
    return calls


def _manual_tool_sandbox(pd) -> None:
    st.subheader("Try the tools yourself (manual tool calling)")
    st.caption(
        "Drive the recorded values by hand — no agent, no model. Pick a tool and click Call: "
        "the input is matched against that tool's file under cache/tool_values/, and its "
        "recorded output is replayed. Only recorded inputs resolve — edit a field and the call "
        "reports a miss, which is how you see exactly what the simulation does and doesn't "
        "have a value for. (Nothing is dispatched live, so manual calls don't mutate the store.)"
    )

    scns = SS.scenarios or []
    plain_label = ("Plain PD — all scenarios' seed data, no faults" if scns
                   else "None (plain PD — no seed data, no faults)")
    options = [plain_label] + [
        f"{('Happy' if sc.type == 'happy_path' else 'Exception')}: {sc.name}" for sc in scns]
    choice = st.selectbox(
        "Environment", options, key="manual_scn_choice",
        help="Pick a specific scenario to load exactly its seed data and injected faults. The "
        "plain-PD option seeds the store from every scenario's data (imported entities ship no "
        "sample rows), so read/update tools have records to hit — but injects no faults.")
    scenario = None if choice == options[0] else scns[options.index(choice) - 1]

    # Rebuild (and reset the log) whenever the chosen scenario changes, so calls accumulate
    # against one consistent store until the user switches or resets.
    ident = (choice,)
    if SS.manual_ident != ident or SS.manual_reg is None:
        _new_manual_env(pd, scenario)
        SS.manual_ident = ident

    reg = SS.manual_reg
    # Offer exactly the tools the agent sees — the catalog's own tools, each dispatched by its
    # real name. Built-in control tools (get_decision_options, evaluate_condition,
    # check_permission) are NOT part of the catalog, so they are not listed here.
    schemas = {s["name"]: s for s in reg.anthropic_tools()}
    if not schemas:
        st.info("No tools available in this environment.")
        return

    left, right = st.columns([1, 1])
    with left:
        tool_name = st.selectbox("Tool", list(schemas), key="manual_tool_name")
        # Denote the selected tool's category / entity / operation right under the picker.
        sel_tool = next((t for t in pd.tools if t.name == tool_name), None)
        if sel_tool is not None:
            category = classify_tool_category(sel_tool)
            st.markdown(
                f"**Category:** {category}  ·  **Entity:** {sel_tool.entity or '—'}  ·  "
                f"**Operation:** {sel_tool.operation or '—'}"
            )
        # Pre-fill from the tool's RECORDED expected input, so the offered call is one the cache
        # will replay. No file yet (scenarios not built, or no scenario references this tool)
        # means no recorded values — the form stays blank rather than inventing any.
        cache = _value_cache()
        recorded_input = cache.first_expected_input(tool_name)
        if recorded_input:
            shown = ", ".join(f"{k} = `{v}`" for k, v in recorded_input.items())
            st.caption(f"Pre-filled with the recorded expected input: {shown or '(no arguments)'}. "
                       "Change any field to see a miss.")
        else:
            st.info("No recorded values for this tool yet — build the scenarios first to "
                    "generate cache/tool_values/.")
        payload, submitted, err = _manual_tool_form(
            schemas[tool_name], defaults=recorded_input)
        if submitted and err:
            st.error(err)
        elif submitted:
            # Resolve STRICTLY against cache/tool_values/: the recorded expected input replays
            # its output, a recorded error input replays its error, and nothing else resolves.
            # No fallback to reg.dispatch() — the folder is the only source of values here.
            hit = cache.match_expected(tool_name, payload) or cache.match_error(
                tool_name, payload)
            if hit is None:
                st.warning(
                    f"No recorded value for `{tool_name}` with this input — nothing in "
                    f"cache/tool_values/ matches it, so there's nothing to replay. Use the "
                    f"pre-filled expected input, or build the scenarios to record more calls."
                )
            else:
                # Route through the SAME tracing the agent loop uses (agent_runner) so the
                # recorded output is byte-identical to what the agent receives for this input —
                # including the ``_trace_nonce`` the agent path stamps on.
                sent_content = record_dispatch(
                    tool_name, payload, hit.output, hit.is_error)
                SS.manual_log.insert(0, {
                    "tool": tool_name, "input": payload,
                    "output": sent_content, "is_error": hit.is_error})
        if st.button("Reset environment", key="manual_reset",
                     help="Rebuild the store from the seed data and clear the call history."):
            _new_manual_env(pd, scenario)
            st.rerun()
    with right:
        # The store state is the AGENT's simulation tool calls (every tool call across the
        # scenario runs), grouped by tool — NOT the entity record store, and NOT the manual
        # sandbox calls (those live in the "Call history" list below). It auto-populates from
        # the scenario runs; each call is shown as one flat object of its field values, matching
        # exactly what "Save store state" writes.
        st.markdown("**Store state** — agent simulation tool calls (per tool)")
        sim_calls = _simulation_call_log()  # newest-first
        if sim_calls:
            by_tool: dict[str, list[dict]] = {}
            for entry in sim_calls:
                by_tool.setdefault(entry["tool"], []).append(entry)
            for tool_name, entries in by_tool.items():
                with st.expander(f"{tool_name} — {len(entries)} call(s)", expanded=False):
                    for entry in entries:  # newest first
                        # Flat merged values (input + output), matching the saved cache format.
                        merged: dict = {}
                        for part in ("input", "output"):
                            values = entry.get(part)
                            if isinstance(values, dict):
                                merged.update(values)
                        if entry.get("is_error"):
                            merged["is_error"] = True
                        st.json(merged)
        else:
            st.caption("No simulation tool calls yet — run the scenarios first.")

        if st.button("Save store state", key="manual_save",
                     help=f"Write the SIMULATION's tool calls (every agent tool call across the "
                          f"scenario runs, grouped by tool) to a JSON file under {CACHE_DIR}."):
            # Reuse the same simulation log shown in the panel above, so the saved file is
            # exactly what's displayed.
            if not sim_calls:
                st.warning("No simulation tool calls yet — run the scenarios first.")
            else:
                path = save_store_state(
                    sim_calls, cache_dir=CACHE_DIR, label=str(getattr(pd, "name", "simulation")),
                    process=getattr(pd, "name", None))
                st.success(f"Saved simulation tool log to {os.path.relpath(path)}")

    st.markdown("**Call history** (newest first)")
    if not SS.manual_log:
        st.caption("No calls yet — pick a tool, fill in its inputs, and click Call.")
    for i, entry in enumerate(SS.manual_log):
        status = "❌ error" if entry["is_error"] else "✅ ok"
        head = f"{status} — {entry['tool']}({_humanize_args(entry['input'])})"
        with st.expander(head, expanded=(i == 0)):
            st.markdown("Input")
            st.json(entry["input"])
            st.markdown("Result")
            st.json(entry["output"])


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
    with c2.expander("Entities (with sample records)"):
        _render_entities(pd)
    with c2.expander("Skills"):
        _render_skills(pd)
    # Tools render as one expander per tool (so each can show its expected input/output),
    # which can't live inside another expander — so it gets its own column section.
    with c1:
        st.markdown("**Tools**")
        st.caption("Expand a tool to see the expected input/output values recorded for it "
                   "under cache/tool_values/ (built with the scenarios).")
        _render_tools(pd)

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
    preview_reg = MockToolRegistry(pd, EntityStore(pd))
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

# --- manual tool sandbox (human executes the tool calls, no agent) --------------

if pd is not None:
    st.divider()
    _manual_tool_sandbox(pd)

# --- stage 4: run simulation ----------------------------------------------------

if scenarios:
    st.subheader("4. Run simulation")
    st.caption("Each agent runs live — watch it call its tools (and see the results) in real time. "
               "Every step is tagged by origin: a blue **Decision** is the agent's own choice "
               "(reasoning or a tool call), a green/red **Result** is what the mock environment "
               "returned.")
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
        state_checks = ev.task_completion.details.get("checks")
        if state_checks:
            st.caption("Success criteria (does the FINAL store state hold?) — each names the "
                       "entity it looks in, the filter that locates the record, and the field "
                       "values it requires:")
            for r in state_checks:
                mark = "PASS" if r["passed"] else "FAIL"
                where = ", ".join(f"{k} = {v}" for k, v in (r.get("where") or {}).items()) or "any"
                expect = ", ".join(f"{k} = {v}" for k, v in (r.get("expect") or {}).items())
                st.markdown(
                    f"- **[{mark}]** `{r.get('entity')}` where ({where})"
                    + (f" expecting ({expect})" if expect else "")
                    + f" — {_strip_emojis(r['check'])} (matched {r['matched']}/{r['need']})"
                )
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
