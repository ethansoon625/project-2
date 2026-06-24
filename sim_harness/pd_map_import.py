"""Adapters: external Process-Discovery exports -> our normalized PD output.

The real product emits a snake_case ``process_definition.json`` (a workflow graph that
references tools/entities/skills *by id*) alongside a ``global_catalog.json`` that *defines*
those tools/entities/skills with full input/output schemas. Tools are therefore always
**provided by the JSON**, never invented here.

A mined ``process_map.json`` (a ``workflowNodes``/``workflow_nodes`` graph with per-node
stats and an ``analysis`` block, but no names, descriptions, or tools) is a thinner,
tool-free fallback source.

:func:`import_pd` sniffs which it was handed (or a native ``ProcessDefinition``) and routes
to the right converter. Steps map to steps, transitions/edges to ``next_step_ids``, and
decision nodes to ``DecisionPoint``s. Everything stays deterministic.
"""

from __future__ import annotations

import re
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


def import_pd(data: Any) -> ProcessDefinition:
    """Convert a single supported export (or native ProcessDefinition) into a ProcessDefinition."""
    if looks_like_snake_process_definition(data):
        return process_definition_snake_to_pd(data, {})
    if looks_like_process_map(data):
        return process_map_to_pd(data)
    return ProcessDefinition.model_validate(data)


def import_pd_files(datas: list[Any]) -> ProcessDefinition:
    """Combine one or more uploaded exports into a single ProcessDefinition.

    A snake_case ``process_definition.json`` + ``global_catalog.json`` is the structural and
    tool source (names, tools, decisions). When a matching mined map is supplied alongside it,
    its statistics (durations, friction causes, analysis insights) are layered on top. Any
    single file also works on its own, and a native ProcessDefinition still passes through.
    """
    items = [d for d in datas if isinstance(d, dict)] or list(datas)

    # Real product exports: snake_case process_definition + a global_catalog (tools/entities/
    # skills referenced by id) + an optional snake_case mined map.
    catalog = next((d for d in items if looks_like_global_catalog(d)), None)
    snake_defs = [d for d in items if looks_like_snake_process_definition(d)]
    snake_maps = [d for d in items if looks_like_snake_process_map(d)]
    if snake_defs:
        pd = process_definition_snake_to_pd(snake_defs[0], catalog or {})
        for m in snake_maps:
            pd = enrich_with_map_snake(pd, m)
        return pd

    maps = [d for d in items if looks_like_process_map(d)]
    natives = [d for d in items if d not in maps]

    if maps:
        return process_map_to_pd(maps[0])
    if natives:
        return ProcessDefinition.model_validate(natives[0])
    raise ValueError("no recognizable Process Discovery file was provided")


def enrich_with_map(pd: ProcessDefinition, map_data: dict) -> ProcessDefinition:
    """Layer a mined ``process_map.json``'s statistics onto a converted ProcessDefinition.

    Steps are matched by their shared ``stepId`` (both files use the same ids); each step's
    description gains its mined duration / visit counts / top friction cause, and the
    process description gains the analysis highlights and insights. A no-op when nothing
    matches (e.g. the two files describe different processes)."""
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
_LOOKUP_VERBS = ("search", "fetch", "read", "get", "list", "find", "lookup")
_CREATE_VERBS = ("create", "open", "submit", "register", "file", "add")
_UPDATE_VERBS = ("manage", "update", "set", "close", "modify", "approve", "reject", "edit")
# Action verbs (authenticate, view a document, audit, retrieve credentials, …) are NOT record
# CRUD: they return a deterministic response shaped like the tool's output_schema instead, so
# e.g. AuthenticateUser yields {authenticated: true, session_token: …} rather than being run
# as a calculator or an empty lookup.


def _infer_tool_operation(tool_name: str) -> str | None:
    """Map a catalog tool's verb to a CRUD operation, or None for a non-CRUD action tool."""
    n = tool_name.lower()
    for verbs, op in (
        (_CREATE_VERBS, "create"),
        (_UPDATE_VERBS, "update"),
        (_LOOKUP_VERBS, "lookup"),
    ):
        if any(v in n for v in verbs):
            return op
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
    operation = _infer_tool_operation(td.get("name") or "")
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
    schema = ed.get("schema") or {}
    key_field = next((f for f, s in schema.items() if (s or {}).get("is_identifier")), None)
    return Entity(
        name=ed["name"],
        description=ed.get("description", ""),
        fields=list(schema),
        key_field=key_field,
        sample_records=[],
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
    """Layer a snake_case mined map's stats onto a converted ProcessDefinition (no-op if absent)."""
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
