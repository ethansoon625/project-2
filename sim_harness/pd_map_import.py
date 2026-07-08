"""Adapters: external Process-Discovery exports -> our normalized PD output.

The real product emits a snake_case ``process_definition.json`` (a workflow graph that
references tools/entities/skills *by id*) alongside a ``global_catalog.json`` that *defines*
those tools/entities/skills with full input/output schemas. Tools are therefore always
**provided by the JSON**, never invented here.

A mined ``process_map.json`` (a ``workflowNodes``/``workflow_nodes`` graph with per-node
stats and an ``analysis`` block, but no names, descriptions, or tools) is a thinner,
tool-free fallback source.

:func:`import_pd_files` is the entry point: it builds a ProcessDefinition from an uploaded
``process_definition.json`` (+ optional mined map), resolving tools/entities from the bundled
``global_catalog.json`` (or one uploaded alongside). :func:`import_global_catalog` handles a
lone catalog (tools + entities, no workflow graph). Steps map to steps, transitions/edges to
``next_step_ids``, and decision nodes to ``DecisionPoint``s. Everything stays deterministic.
"""

from __future__ import annotations

import copy
import json
import os
import re
from functools import lru_cache
from importlib import resources
from typing import Any

from sim_harness.schema import (
    Branch,
    DecisionPoint,
    Entity,
    ProcessDefinition,
    ProcessStep,
    Skill,
    Tool,
    ToolParam,
)

_PREFIXES = ("wf_", "act_", "dec_", "node_", "path_", "step_")


def looks_like_process_map(data: Any) -> bool:
    """True if ``data`` is a mined ``process_map.json`` export."""
    return isinstance(data, dict) and "workflowNodes" in data and "workflowSteps" not in data


def looks_like_global_catalog(data: Any) -> bool:
    """True if ``data`` is a ``global_catalog.json`` (skill/tool/entity definitions)."""
    return (
        isinstance(data, dict)
        and "tool_definitions" in data
        and "entity_definitions" in data
    )


def looks_like_snake_process_definition(data: Any) -> bool:
    """True if ``data`` is a snake_case ``process_definition.json`` export."""
    return isinstance(data, dict) and "workflow_steps" in data


def looks_like_snake_process_map(data: Any) -> bool:
    """True if ``data`` is a snake_case mined map (``workflow_nodes``, no ``workflow_steps``)."""
    return isinstance(data, dict) and "workflow_nodes" in data and "workflow_steps" not in data


_CATALOG_ONLY_MSG = (
    "Only a global_catalog.json can generate a process: it must contain "
    "'tool_definitions' and 'entity_definitions'. process_definition.json, "
    "process_map.json, and native PD outputs are not accepted."
)

_NEEDS_DEFINITION_MSG = (
    "Nothing to simulate. Upload a process_definition.json (a workflow graph with "
    "'workflow_steps'); an all_map.json / process_map.json may accompany it for mined "
    "statistics. The global_catalog is bundled with the harness — you don't need to upload it."
)

# The authoritative tool/entity/skill definitions ship inside the package, so callers only
# need to supply the workflow graph (process_definition.json) and, optionally, a mined map.
_BUNDLED_CATALOG_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "global_catalog.json")


@lru_cache(maxsize=1)
def _load_bundled_catalog_cached() -> dict:
    # importlib.resources locates the file as package data — so it works from an installed
    # wheel (where it lives inside the package, not beside a source file) as well as from a
    # source checkout. Fall back to the on-disk path for any unusual loader/layout.
    try:
        text = (
            resources.files("sim_harness").joinpath("global_catalog.json").read_text(encoding="utf-8")
        )
        return json.loads(text)
    except (FileNotFoundError, ModuleNotFoundError, AttributeError):
        with open(_BUNDLED_CATALOG_PATH, encoding="utf-8") as fh:
            return json.load(fh)


def load_bundled_catalog() -> dict:
    """Load the ``global_catalog.json`` bundled with the package.

    Read and parsed once, then memoized; returns a deep copy so a caller that mutates the
    result can't corrupt the cached catalog (or another caller's copy).
    """
    return copy.deepcopy(_load_bundled_catalog_cached())


def import_global_catalog(data: Any) -> ProcessDefinition:
    """Build a ProcessDefinition from a lone ``global_catalog.json`` — and reject anything else.

    The catalog's defined tools and entities become the process (no workflow graph). This is
    :func:`catalog_to_pd` plus a strict guard: any other export (process_definition.json,
    process_map.json, native PD output) is rejected with a ``ValueError`` rather than silently
    producing an empty PD. Use :func:`import_pd_files` for the full file set (definition + map).
    """
    if not looks_like_global_catalog(data):
        raise ValueError(_CATALOG_ONLY_MSG)
    return catalog_to_pd(data)


def import_pd_files(datas: list[Any], catalog: dict | None = None) -> ProcessDefinition:
    """Build a ProcessDefinition from an uploaded process_definition.json (+ optional map).

    The ``global_catalog.json`` is bundled with the package, so callers supply only the
    workflow graph (``process_definition.json``) and, optionally, a mined map
    (``all_map.json`` / ``process_map.json``) whose statistics get layered onto the steps.
    Tools and entities always come from the catalog — never invented here.

    A ``global_catalog`` uploaded among ``datas`` (or passed explicitly) overrides the bundled
    one. If no process_definition is supplied, an uploaded catalog still yields a tools+entities
    process (no steps); with neither a definition nor an uploaded catalog, this raises.
    """
    dicts = [d for d in datas if isinstance(d, dict)]
    uploaded_catalog = next((d for d in dicts if looks_like_global_catalog(d)), None)
    definition = next((d for d in dicts if looks_like_snake_process_definition(d)), None)

    if definition is None:
        # No workflow graph uploaded. An uploaded catalog still builds a tools+entities PD;
        # otherwise there is nothing to simulate — raise WITHOUT touching the bundled file,
        # so a missing/malformed bundle can't shadow this clear error.
        if uploaded_catalog is not None:
            return catalog_to_pd(uploaded_catalog)
        raise ValueError(_NEEDS_DEFINITION_MSG)

    # A definition exists: resolve the catalog (explicit > uploaded > bundled-on-disk) only now.
    catalog = catalog or uploaded_catalog or load_bundled_catalog()
    pd = process_definition_snake_to_pd(definition, catalog)
    snake_map = next((d for d in dicts if looks_like_snake_process_map(d)), None)
    if snake_map is not None:
        pd = enrich_with_map_snake(pd, snake_map)
    else:
        camel_map = next((d for d in dicts if looks_like_process_map(d)), None)
        if camel_map is not None:
            pd = enrich_with_map(pd, camel_map)
    return pd


def enrich_with_map(pd: ProcessDefinition, map_data: dict) -> ProcessDefinition:
    """Layer a mined ``process_map.json``'s statistics onto a converted ProcessDefinition.

    Steps are matched by their shared ``stepId`` (both files use the same ids); each step's
    description gains its mined duration / visit counts / top friction cause, and the
    process description gains the analysis highlights and insights. A no-op when nothing
    matches (e.g. the two files describe different processes).

    Contract: returns the enriched ProcessDefinition. Callers must use the return value
    (``pd = enrich_with_map(pd, m)``) rather than relying on the in-place mutation."""
    by_id = {_sid("step", n["stepId"]): n for n in map_data.get("workflowNodes", []) if n.get("stepId")}
    for step in pd.steps:
        node = by_id.get(step.id)
        if node is None:
            continue
        bits = []
        if (secs := _seconds(node.get("avgDurationMs"))) is not None:
            bits.append(f"avg {secs}")
        if node.get("visitCount"):
            bits.append(f"{node['visitCount']} visits across {node.get('instanceCount', '?')} instances")
        causes = node.get("topCauses") or []
        line = ""
        if bits:
            line = "Mined: " + ", ".join(bits) + "."
        if causes and causes[0].get("summary"):
            line += f" Top friction: {causes[0]['summary']}."
        if line:
            step.description = f"{step.description}\n\n{line.strip()}"

    analysis = map_data.get("analysis") or {}
    extra: list[str] = []
    for h in (analysis.get("highlights") or [])[:2]:
        extra.append(f"- {h}")
    for ins in (analysis.get("insights") or [])[:2]:
        extra.append(f"- {ins}")
    if extra:
        pd.description = (pd.description + "\n\nMined insights:\n" + "\n".join(extra)).strip()
    return pd


# --- small helpers --------------------------------------------------------------


def _humanize(raw: str) -> str:
    """``wf_review_pre_close_requirements`` -> ``Review Pre Close Requirements``."""
    s = raw
    for p in _PREFIXES:
        if s.startswith(p):
            s = s[len(p):]
            break
    s = re.sub(r"[^A-Za-z0-9]+", " ", s).strip()
    return s.title() if s else raw


def _sid(prefix: str, raw: str) -> str:
    """Map an external node id to a schema id matching ``^<prefix>_[a-z0-9_]+$``."""
    s = re.sub(r"[^a-z0-9_]+", "_", raw.lower()).strip("_") or "x"
    return f"{prefix}_{s}"


def _seconds(ms: Any) -> str | None:
    try:
        return f"{float(ms) / 1000:.0f}s"
    except (TypeError, ValueError):
        return None


def _tool_name(app: str) -> str:
    """Sanitize an application name into a valid Anthropic tool name."""
    return re.sub(r"[^A-Za-z0-9_-]+", "_", app).strip("_") or "tool"


def _actor(role: str | None) -> str:
    """Map an export actor role onto our actor vocabulary (agent / human / named role)."""
    r = (role or "").strip().lower()
    if not r or r in ("system", "automated", "bot"):
        return "agent"
    if "human" in r or r in ("user", "agent"):  # "Human Agent" -> the human lane
        return "human"
    return r  # a named role like "cloud engineer" — kept as-is for permission checks


# --- process_map.json -> ProcessDefinition (fallback, no tools) -----------------


def _process_name(data: dict) -> str:
    """No explicit title exists in the export; derive one from the happy path, else fall back."""
    for path in data.get("paths", []):
        pid = str(path.get("name") or path.get("pathId") or "")
        if pid.startswith("path_happy_"):
            return _humanize(pid[len("path_happy_"):]) or "Discovered Process"
    paths = data.get("paths") or []
    if paths:
        return _humanize(str(paths[0].get("name") or paths[0].get("pathId") or "")) or "Discovered Process"
    return "Discovered Process"


# --- conversion -----------------------------------------------------------------


def process_map_to_pd(data: dict) -> ProcessDefinition:
    """Convert a mined PD-map export dict into a validated :class:`ProcessDefinition`."""
    nodes: list[dict] = data.get("workflowNodes", [])
    edges: list[dict] = data.get("workflowEdges", [])
    activities: list[dict] = data.get("activityNodes", [])

    # node stepId -> our step id (used to resolve edges and activity parents)
    id_map = {n["stepId"]: _sid("step", n["stepId"]) for n in nodes if n.get("stepId")}

    # outgoing edges per source node (preserve order; dedupe targets)
    outgoing: dict[str, list[str]] = {}
    for e in edges:
        src, dst = e.get("fromStepNodeId"), e.get("toStepNodeId")
        if src in id_map and dst in id_map:
            outgoing.setdefault(src, [])
            if dst not in outgoing[src]:
                outgoing[src].append(dst)

    # activities grouped under their parent workflow step
    acts_by_parent: dict[str, list[str]] = {}
    for a in activities:
        parent = a.get("parentWorkflowStepId")
        if parent in id_map and a.get("stepId"):
            acts_by_parent.setdefault(parent, []).append(_humanize(a["stepId"]))

    steps: list[ProcessStep] = []
    decisions: list[DecisionPoint] = []

    for n in nodes:
        raw_id = n.get("stepId")
        if not raw_id:
            continue
        sid = id_map[raw_id]
        name = _humanize(raw_id)
        node_type = n.get("nodeType", "NODE_STEP")
        next_ids = [id_map[dst] for dst in outgoing.get(raw_id, [])]

        # description: kind + mined stats + top friction cause + folded activities
        kind = {
            "NODE_START": "Start of the process.",
            "NODE_END": "End of the process.",
            "NODE_DECISION": "Decision point.",
        }.get(node_type, "Process step.")
        bits = [kind]
        if (secs := _seconds(n.get("avgDurationMs"))) is not None:
            bits.append(f"Avg duration {secs}.")
        causes = n.get("topCauses") or []
        if causes and causes[0].get("summary"):
            bits.append(f"Top friction: {causes[0]['summary']}.")
        if acts_by_parent.get(raw_id):
            bits.append("Activities: " + ", ".join(acts_by_parent[raw_id]) + ".")
        description = " ".join(bits)

        decision_id = None
        if node_type == "NODE_DECISION" and next_ids:
            decision_id = _sid("dec", raw_id)
            branches = [
                Branch(outcome=_humanize(dst), next_step_id=id_map[dst])
                for dst in outgoing.get(raw_id, [])
            ]
            decisions.append(
                DecisionPoint(
                    id=decision_id,
                    name=name,
                    question=f"Which path after {name}?",
                    branches=branches,
                )
            )

        steps.append(
            ProcessStep(
                id=sid,
                name=name,
                description=description,
                actor="agent",
                next_step_ids=next_ids,
                decision_id=decision_id,
            )
        )

    # a short description from the mined analysis, if present
    analysis = data.get("analysis") or {}
    highlights = analysis.get("highlights") or []
    n_inst = (data.get("instanceSet") or {}).get("totalInstances")
    desc = f"Imported from a process map ({len(steps)} steps"
    desc += f", {n_inst} mined instances)." if n_inst else ")."
    if highlights:
        desc += f" {highlights[0]}"

    return ProcessDefinition(
        name=_process_name(data),
        domain="",
        description=desc,
        steps=steps,
        decisions=decisions,
        tools=[],
        entities=[],
        skills=[],
    )


# --- snake_case process_definition.json + global_catalog.json -> ProcessDefinition ----
#
# The real product emits three artifacts per process:
#   * process_definition.json — snake_case workflow graph. Steps reference tools/entities/
#     skills *by id*, and tools are reached transitively (skill_definition_ids -> the skill's
#     invoked_tool_ids), since tool_definition_ids on steps are typically empty.
#   * global_catalog.json — the authoritative tool_definitions (with input/output schema),
#     entity_definitions (schema fields, one flagged is_identifier), and skill_definitions.
#   * all_map.json — a snake_case mined map (workflow_nodes stats + analysis).
# This converter pulls the real, defined tools/entities from the catalog (no archetype
# invention) and binds each tool to an entity + CRUD operation where inferable, so the mock
# environment runs deterministic CRUD against a seeded store.


# Genuine record operations: these bind to an entity and run deterministic CRUD against the
# store (a read that finds nothing legitimately returns empty — a real "missing data" signal).
# Single source of truth for tool-operation inference — both the catalog importer (which
# assigns Tool.operation) and the mock environment (which falls back here when a Tool has no
# explicit operation) classify a tool through `infer_operation`, so they never drift.
# Genuine record operations bind to an entity and run deterministic CRUD against the store
# (a read that finds nothing legitimately returns empty — a real "missing data" signal).
_LOOKUP_VERBS = ("search", "fetch", "read", "get", "list", "find", "lookup")
_CREATE_VERBS = ("create", "open", "submit", "register", "file", "add")
_UPDATE_VERBS = ("update", "set", "close", "modify", "approve", "reject", "edit")
# 'manage' is inherently create-or-update; so is any tool whose name/description signals both.
_UPSERT_VERBS = ("manage",)
_DELETE_VERBS = ("delete", "remove", "cancel", "void")
_NOTIFY_VERBS = ("notify", "send", "email", "alert", "message")
# Only an explicit contiguous "create/update" phrase signals upsert from the description — a
# loose "both words appear somewhere" scan misfires on text like "do not create, only update".
_UPSERT_PHRASES = ("create/update", "create / update", "create or update", "create-or-update")
# Action verbs (authenticate, view a document, audit, retrieve credentials, …) match none of
# the above -> None: a non-CRUD action tool, answered with a response shaped like its output
# schema (e.g. AuthenticateUser yields {authenticated: true, session_token: …}).


def infer_operation(tool_name: str, description: str = "") -> str | None:
    """Classify a tool by its name (and optional description) into a record operation.

    The single source of truth for operation inference. Returns one of
    ``lookup``/``create``/``update``/``upsert``/``delete``/``notify``, or ``None`` for a
    non-CRUD action tool.

    A tool that signals BOTH create and update intent — the ambiguous ``manage`` verb, or a
    description like "Create/update a …" — is an *upsert*: it opens the record when none exists
    yet and updates it thereafter. Classifying such a tool as update-only would make its
    happy-path "open the record" call fail against the (initially empty) store, surfacing a
    spurious red error on what should be a clean run.
    """
    n = tool_name.lower()
    d = (description or "").lower()
    name_create = any(v in n for v in _CREATE_VERBS)
    name_update = any(v in n for v in _UPDATE_VERBS)
    if (
        any(v in n for v in _UPSERT_VERBS)
        or (name_create and name_update)
        or any(p in d for p in _UPSERT_PHRASES)
    ):
        return "upsert"
    if name_create:
        return "create"
    if name_update:
        return "update"
    if any(v in n for v in _LOOKUP_VERBS):
        return "lookup"
    if any(v in n for v in _DELETE_VERBS):
        return "delete"
    if any(v in n for v in _NOTIFY_VERBS):
        return "notify"
    return None


def _entity_tokens(name: str) -> list[str]:
    """Significant lowercased words of a CamelCase entity name (e.g. POSTerminal -> [terminal])."""
    words = re.findall(r"[A-Z]?[a-z]+|[A-Z]+(?![a-z])", name)
    return [w.lower() for w in words if len(w) >= 4]


def _bind_entity(td: dict, entities_tokens: dict[str, list[str]]) -> str | None:
    """Pick the entity whose name tokens best match the tool name, or None (-> echo fallback)."""
    name = _tool_name(td.get("name") or "").lower()
    best: str | None = None
    best_score = 0
    for ent_name, tokens in entities_tokens.items():
        score = sum(1 for t in tokens if t in name)
        if score > best_score:
            best, best_score = ent_name, score
    return best


def _params_from_schema(input_schema: dict | None) -> list[ToolParam]:
    props = (input_schema or {}).get("properties") or {}
    required = set((input_schema or {}).get("required") or [])
    allowed = {"string", "number", "integer", "boolean", "object", "array"}
    out: list[ToolParam] = []
    for pname, spec in props.items():
        spec = spec or {}
        ptype = spec.get("type", "string")
        out.append(
            ToolParam(
                name=pname,
                type=ptype if ptype in allowed else "string",
                description=spec.get("description", ""),
                required=pname in required,
            )
        )
    return out


def _returns_from_schema(output_schema: dict | None) -> str:
    props = (output_schema or {}).get("properties") or {}
    return "Returns: " + ", ".join(props) if props else ""


def _returns_fields_from_schema(output_schema: dict | None) -> dict[str, str]:
    """Map output field name -> JSON type, used to shape a deterministic success response."""
    props = (output_schema or {}).get("properties") or {}
    return {name: (spec or {}).get("type", "string") for name, spec in props.items()}


def _tool_from_def(td: dict, entities_tokens: dict[str, list[str]]) -> Tool:
    desc = (td.get("description") or td.get("name") or "").strip()
    if td.get("implementation_hint"):
        desc += f" {td['implementation_hint']}"
    if td.get("expected_side_effects"):
        desc += " Side effects: " + "; ".join(td["expected_side_effects"]) + "."
    operation = infer_operation(td.get("name") or "", td.get("description") or "")
    # Only genuine CRUD tools bind to an entity store; action tools fall back to a
    # schema-shaped success response built from their output fields.
    entity = _bind_entity(td, entities_tokens) if operation else None
    return Tool(
        name=_tool_name(td.get("name") or td.get("id") or "tool"),
        description=desc,
        parameters=_params_from_schema(td.get("input_schema")),
        returns=_returns_from_schema(td.get("output_schema")),
        returns_fields=_returns_fields_from_schema(td.get("output_schema")),
        entity=entity,
        operation=operation,
    )


def _entity_from_def(ed: dict) -> Entity:
    # Lazy import: catalog_fixtures must stay free of pd_map_import/mock_env imports, and a
    # top-level import here would couple import time. Deep-copy so the module constant can't be
    # mutated by store writes; a scenario's initial_state still overrides this (EntityStore).
    from sim_harness.catalog_fixtures import SEED_RECORDS

    schema = ed.get("schema") or {}
    key_field = next((f for f, s in schema.items() if (s or {}).get("is_identifier")), None)
    return Entity(
        name=ed["name"],
        description=ed.get("description", ""),
        fields=list(schema),
        key_field=key_field,
        sample_records=copy.deepcopy(SEED_RECORDS.get(ed["name"], [])),
    )


def _skill_from_def(sd: dict) -> Skill:
    desc = (sd.get("description") or "").strip()
    rules = sd.get("business_rules") or []
    edges = sd.get("edge_case_handling") or []
    if rules:
        desc += " Rules: " + " ".join(rules)
    if edges:
        desc += " Edge cases: " + " ".join(edges)
    return Skill(name=sd["name"], description=desc.strip())


def catalog_to_pd(catalog: dict, name: str | None = None) -> ProcessDefinition:
    """Build a ProcessDefinition from a ``global_catalog.json`` alone — tools + entities.

    No ``process_definition.json`` is needed: the result carries the catalog's defined tools
    (bound to entities where the name matches) and entities, but no steps or decisions — enough
    to drive a tool-use loop or preview the tool environment. Use
    :func:`process_definition_snake_to_pd` instead when you also have the workflow graph.
    """
    entities = [_entity_from_def(ed) for ed in (catalog.get("entity_definitions") or [])]
    tokens = {e.name: _entity_tokens(e.name) for e in entities}
    tools = [_tool_from_def(td, tokens) for td in (catalog.get("tool_definitions") or [])]
    return ProcessDefinition(
        name=name or catalog.get("name") or "Global Capability Catalog",
        domain="",
        tools=tools,
        entities=entities,
        steps=[],
    )


def process_definition_snake_to_pd(data: dict, catalog: dict) -> ProcessDefinition:
    """Convert a snake_case ``process_definition.json`` + ``global_catalog.json`` into a PD.

    Tools and entities are pulled from ``catalog`` (the real defined artifacts); a step's tools
    are the union of its ``tool_definition_ids`` and the ``invoked_tool_ids`` of its skills. Only
    catalog objects the process actually references end up in the PD, so its referential
    integrity validator passes. ``catalog`` may be empty (then the PD has steps but no tools).
    """
    tools_by_id = {t["id"]: t for t in (catalog.get("tool_definitions") or []) if t.get("id")}
    skills_by_id = {s["id"]: s for s in (catalog.get("skill_definitions") or []) if s.get("id")}
    entities_by_id = {e["id"]: e for e in (catalog.get("entity_definitions") or []) if e.get("id")}
    entities_tokens = {
        e["name"]: _entity_tokens(e["name"]) for e in entities_by_id.values() if e.get("name")
    }

    wf_steps: list[dict] = data.get("workflow_steps") or []
    transitions: list[dict] = data.get("workflow_transitions") or []
    id_map = {s["step_id"]: _sid("step", s["step_id"]) for s in wf_steps if s.get("step_id")}

    outgoing: dict[str, list[dict]] = {}
    for t in transitions:
        src, dst = t.get("from_step_id"), t.get("to_step_id")
        if src in id_map and dst in id_map:
            outgoing.setdefault(src, []).append(t)

    # Tools are built once per id and cached; we track which objects the process references so
    # the PD only carries those (and any entity a referenced tool binds to).
    tool_cache: dict[str, Tool] = {}

    def get_tool(tid: str) -> Tool | None:
        if tid in tool_cache:
            return tool_cache[tid]
        td = tools_by_id.get(tid)
        if td is None:
            return None
        tool_cache[tid] = _tool_from_def(td, entities_tokens)
        return tool_cache[tid]

    referenced_tool_names: list[str] = []
    referenced_skill_names: list[str] = []
    referenced_entity_names: set[str] = set()

    steps: list[ProcessStep] = []
    decisions: list[DecisionPoint] = []

    for s in wf_steps:
        raw_id = s.get("step_id")
        if not raw_id:
            continue
        sid = id_map[raw_id]
        name = s.get("name") or _humanize(raw_id)
        outs = outgoing.get(raw_id, [])
        next_ids: list[str] = []
        for t in outs:
            nid = id_map[t["to_step_id"]]
            if nid not in next_ids:
                next_ids.append(nid)

        # Tools: direct tool_definition_ids + every skill's invoked_tool_ids.
        tool_ids = list(s.get("tool_definition_ids") or [])
        skill_names: list[str] = []
        for sk_id in s.get("skill_definition_ids") or []:
            sd = skills_by_id.get(sk_id)
            if sd is None:
                continue
            if sd["name"] not in skill_names:
                skill_names.append(sd["name"])
            if sd["name"] not in referenced_skill_names:
                referenced_skill_names.append(sd["name"])
            tool_ids.extend(sd.get("invoked_tool_ids") or [])

        step_tool_names: list[str] = []
        for tid in tool_ids:
            tool = get_tool(tid)
            if tool is None:
                continue
            if tool.name not in step_tool_names:
                step_tool_names.append(tool.name)
            if tool.name not in referenced_tool_names:
                referenced_tool_names.append(tool.name)
            if tool.entity:
                referenced_entity_names.add(tool.entity)

        in_ent: list[str] = []
        out_ent: list[str] = []
        for eid in s.get("input_entity_ids") or []:
            ed = entities_by_id.get(eid)
            if ed:
                in_ent.append(ed["name"])
                referenced_entity_names.add(ed["name"])
        for eid in s.get("output_entity_ids") or []:
            ed = entities_by_id.get(eid)
            if ed:
                out_ent.append(ed["name"])
                referenced_entity_names.add(ed["name"])

        description = (s.get("description") or name).strip()

        decision_id = None
        if s.get("node_type") == "NODE_DECISION" and outs:
            decision_id = _sid("dec", raw_id)
            branches = [
                Branch(
                    outcome=_humanize(t.get("label") or t["to_step_id"]),
                    next_step_id=id_map[t["to_step_id"]],
                )
                for t in outs
            ]
            decisions.append(
                DecisionPoint(id=decision_id, name=name, question=name, branches=branches)
            )

        steps.append(
            ProcessStep(
                id=sid,
                name=name,
                description=description,
                actor=_actor(s.get("actor_role")),
                input_entities=in_ent,
                output_entities=out_ent,
                tools=step_tool_names,
                skills=skill_names,
                next_step_ids=next_ids,
                decision_id=decision_id,
            )
        )

    tools_by_name = {t.name: t for t in tool_cache.values()}
    pd_tools = [tools_by_name[n] for n in referenced_tool_names if n in tools_by_name]
    pd_entities = [
        _entity_from_def(e) for e in entities_by_id.values() if e.get("name") in referenced_entity_names
    ]
    pd_skills = [
        _skill_from_def(s) for s in skills_by_id.values() if s.get("name") in referenced_skill_names
    ]

    return ProcessDefinition(
        name=data.get("name") or "Discovered Process",
        domain="",
        description=(data.get("description") or "").strip(),
        steps=steps,
        decisions=decisions,
        tools=pd_tools,
        entities=pd_entities,
        skills=pd_skills,
    )


def enrich_with_map_snake(pd: ProcessDefinition, map_data: dict) -> ProcessDefinition:
    """Layer a snake_case mined map's stats onto a converted ProcessDefinition (no-op if absent).

    Contract: returns the enriched ProcessDefinition. Callers must use the return value
    (``pd = enrich_with_map_snake(pd, m)``) rather than relying on the in-place mutation.
    """
    by_id = {
        _sid("step", n["step_id"]): n for n in (map_data.get("workflow_nodes") or []) if n.get("step_id")
    }
    for step in pd.steps:
        node = by_id.get(step.id)
        if node is None:
            continue
        bits = []
        if (secs := _seconds(node.get("avg_duration_ms"))) is not None:
            bits.append(f"avg {secs}")
        if node.get("visit_count"):
            bits.append(f"{node['visit_count']} visits across {node.get('instance_count', '?')} instances")
        causes = node.get("top_causes") or []
        line = ""
        if bits:
            line = "Mined: " + ", ".join(bits) + "."
        if causes and causes[0].get("summary"):
            line += f" Top friction: {causes[0]['summary']}."
        if line:
            step.description = f"{step.description}\n\n{line.strip()}"

    analysis = map_data.get("analysis") or {}
    extra: list[str] = []
    for h in (analysis.get("highlights") or [])[:2]:
        extra.append(f"- {h}")
    for b in (analysis.get("bottlenecks") or [])[:2]:
        extra.append(f"- {b}")
    if extra:
        pd.description = (pd.description + "\n\nMined insights:\n" + "\n".join(extra)).strip()
    return pd
