"""The mock simulation environment: an in-memory entity store + a mock tool registry.

This is the deterministic heart of the harness — no LLM calls — so simulation runs
are reproducible and the whole pipeline is unit-testable offline.

* :class:`EntityStore` holds records per entity, seeded from the PD sample records and
  overridden by a scenario's ``initial_state``. It supports query/insert/update/delete.
* :class:`MockToolRegistry` builds each tool's schema (from the input global catalog) into
  a lookup *table* and dispatches by name. The agent is offered a SINGLE ``tool_call``
  function (see ``TOOL_CALL_NAME``) whose ``tool_name``/``arguments`` select an entry in
  that table — the per-tool schemas live in the ``tool_call`` description and drive the
  manual sandbox. Handlers are *deterministic-first*: tools bound to an entity
  (``operation`` + ``entity``) read/write the store as real CRUD; unbound tools return
  a deterministic templated response that echoes their inputs. Tools named in the
  scenario's ``injected_failures`` instead return an error / empty result, which is
  exactly what drives the exception paths.
"""

from __future__ import annotations

import copy
from dataclasses import dataclass
from typing import Any

from sim_harness.pd_map_import import infer_operation
from sim_harness.schema import InjectedFailure, ProcessDefinition, Scenario, Tool

#: The single function the agent is offered. Every tool is invoked through it: the model
#: emits ``tool_call`` with ``tool_name`` (an entry in the schema table) and ``arguments``.
TOOL_CALL_NAME = "tool_call"



def _render_tool_table(schemas: list[dict[str, Any]]) -> str:
    """Render the per-tool schema table as compact text for the ``tool_call`` description.

    One block per tool: its name, description, and each parameter (name: type, marked
    required). This is how the agent learns what it can call and with which arguments when
    it only sees the single ``tool_call`` function.
    """
    blocks: list[str] = []
    for s in schemas:
        schema = s.get("input_schema") or {}
        props = schema.get("properties") or {}
        required = set(schema.get("required") or [])
        if props:
            params = "\n".join(
                f"    - {p}: {(spec or {}).get('type', 'string')}"
                f"{' (required)' if p in required else ''}"
                for p, spec in props.items()
            )
        else:
            params = "    (no parameters)"
        blocks.append(f"- {s['name']}: {s.get('description', '')}\n{params}")
    return "\n".join(blocks)


def _records_match(record: dict[str, Any], where: dict[str, Any]) -> bool:
    """True if ``record`` satisfies every key/value in ``where`` (loose equality)."""
    for k, v in where.items():
        if k not in record:
            return False
        if record[k] == v:
            continue
        if str(record[k]).strip().lower() == str(v).strip().lower():
            continue
        return False
    return True


class EntityStore:
    """In-memory record store keyed by entity name."""

    def __init__(self, pd: ProcessDefinition, scenario: Scenario | None = None) -> None:
        self._pd = pd
        self._key: dict[str, str | None] = {e.name: e.key_field for e in pd.entities}
        self.records: dict[str, list[dict[str, Any]]] = {}
        seed = scenario.initial_state if scenario else {}
        for entity in pd.entities:
            if entity.name in seed:
                self.records[entity.name] = copy.deepcopy(seed[entity.name])
            else:
                self.records[entity.name] = copy.deepcopy(entity.sample_records)

    def query(self, entity: str, where: dict[str, Any] | None = None) -> list[dict[str, Any]]:
        rows = self.records.get(entity, [])
        if not where:
            return [copy.deepcopy(r) for r in rows]
        return [copy.deepcopy(r) for r in rows if _records_match(r, where)]

    def insert(self, entity: str, record: dict[str, Any]) -> dict[str, Any]:
        self.records.setdefault(entity, []).append(copy.deepcopy(record))
        return copy.deepcopy(record)

    def update(self, entity: str, where: dict[str, Any], changes: dict[str, Any]) -> int:
        n = 0
        for r in self.records.get(entity, []):
            if _records_match(r, where):
                r.update(changes)
                n += 1
        return n

    def delete(self, entity: str, where: dict[str, Any]) -> int:
        rows = self.records.get(entity, [])
        keep = [r for r in rows if not _records_match(r, where)]
        n = len(rows) - len(keep)
        self.records[entity] = keep
        return n

    def snapshot(self) -> dict[str, list[dict[str, Any]]]:
        return copy.deepcopy(self.records)


def merge_initial_states(
    scenarios: list[Scenario],
) -> dict[str, list[dict[str, Any]]]:
    """Union every scenario's ``initial_state`` into one seed dict, per entity.

    Imported entities carry no seed rows (the catalog defines field schemas, not data), so the
    only seed data in the system is a scenario's ``initial_state``. The manual sandbox's
    plain-PD ("no scenario") environment would otherwise be empty — every read tool returning
    "no record". Merging all scenarios' seeds gives the manual user a populated world to call
    read/update tools against. Identical records (same dict) are de-duplicated so overlapping
    scenarios don't stack copies.
    """
    merged: dict[str, list[dict[str, Any]]] = {}
    for sc in scenarios:
        for entity, records in (sc.initial_state or {}).items():
            bucket = merged.setdefault(entity, [])
            for record in records:
                if record not in bucket:
                    bucket.append(copy.deepcopy(record))
    return merged


@dataclass
class ToolOutcome:
    """The result of a tool call: a JSON-serializable payload + an error flag."""

    content: Any
    is_error: bool = False


@dataclass
class ToolDescriptor:
    """A UI-facing description of one tool the agent can see, for the env preview."""

    name: str
    category: str
    behavior: str
    entity: str | None = None
    failure: str | None = None  # injected-failure note for the current scenario, if any


def _infer_operation(tool: Tool) -> str | None:
    """The tool's explicit operation, else the shared name/description-based inference.

    Delegates to :func:`sim_harness.pd_map_import.infer_operation` — the single source of
    truth — so a tool the catalog importer classified one way can't be classified another way
    here.
    """
    return tool.operation or infer_operation(tool.name, tool.description)


# --- declared-output conformance ------------------------------------------------
# Whether a tool's actual output matched the shape it declares in ``returns_fields``. Used
# to badge each result in the UI as "expected" (conforms to the declared output schema)
# vs a deviation, so a reviewer can see at a glance which outputs the process actually
# specified. Presence-based: a declared field counts as present if it appears anywhere in
# the (possibly wrapped/nested) output payload — CRUD tools nest the record under
# ``record``/``changes`` and lookups under ``result``, so a top-level-only check would
# spuriously read every store-backed result as a deviation.
OUTPUT_MATCH = "match"        # every declared field is present in the output
OUTPUT_PARTIAL = "partial"    # some but not all declared fields are present
OUTPUT_DEVIATES = "deviates"  # no declared field present, or an error where output was declared
OUTPUT_UNDECLARED = "undeclared"  # the tool declares no output schema — nothing to check


@dataclass
class OutputConformance:
    """Verdict on whether a tool result matched the tool's declared output schema."""

    status: str
    declared: list[str]  # declared output field names (from Tool.returns_fields)
    matched: list[str]   # declared fields that appeared in the output
    missing: list[str]   # declared fields absent from the output


# --- output backing (how the mock produced the result) --------------------------
# Whether a tool's result came from real store-backed CRUD (grounded in the entity store,
# reproducible) or a canned/templated response (the mock doesn't truly model the tool, it
# just shapes a plausible reply from declared fields / echoes inputs). This mirrors the
# runtime branch in ``MockToolRegistry.dispatch``: entity-bound tools with a CRUD operation
# go to ``_dispatch_crud``; everything else (incl. entity-bound compute/notify) is templated.
BACKING_CRUD = "crud"            # real CRUD against the entity store — grounded, reproducible
BACKING_TEMPLATED = "templated"  # canned response shaped by declared fields / echo
BACKING_CONTROL = "control"      # a built-in control tool (not a PD tool)

_CRUD_OPS = frozenset({"lookup", "create", "update", "upsert", "delete"})


def classify_output_backing(tool: Tool | None) -> str:
    """How the mock produced (or would produce) this tool's output.

    A static property of the tool: entity-bound + a real CRUD operation ⇒ store-backed;
    anything else (unbound, or entity-bound compute/notify) ⇒ templated. ``None`` means the
    call was a built-in control tool, not a PD tool.
    """
    if tool is None:
        return BACKING_CONTROL
    if tool.entity and _infer_operation(tool) in _CRUD_OPS:
        return BACKING_CRUD
    return BACKING_TEMPLATED


def _output_field_names(obj: Any) -> set[str]:
    """Every dict key appearing anywhere in a (small) JSON output payload."""
    names: set[str] = set()
    if isinstance(obj, dict):
        for k, v in obj.items():
            names.add(k)
            names |= _output_field_names(v)
    elif isinstance(obj, list):
        for item in obj:
            names |= _output_field_names(item)
    return names


def match_declared_output(
    tool: Tool | None, payload: Any, is_error: bool = False
) -> OutputConformance:
    """Compare an actual tool result against the tool's declared ``returns_fields``.

    A tool with no ``returns_fields`` has no declared output schema, so its result can't be
    judged (``OUTPUT_UNDECLARED``). Otherwise the verdict is presence-based over the declared
    field names; an error result can never fulfill a success-shaped declared output.
    """
    declared = list(tool.returns_fields) if (tool and tool.returns_fields) else []
    if not declared:
        return OutputConformance(OUTPUT_UNDECLARED, [], [], [])
    present = _output_field_names(payload)
    matched = [f for f in declared if f in present]
    missing = [f for f in declared if f not in present]
    if is_error:
        return OutputConformance(OUTPUT_DEVIATES, declared, matched, missing)
    if not missing:
        return OutputConformance(OUTPUT_MATCH, declared, matched, missing)
    if matched:
        return OutputConformance(OUTPUT_PARTIAL, declared, matched, missing)
    return OutputConformance(OUTPUT_DEVIATES, declared, matched, missing)


class MockToolRegistry:
    """Builds Anthropic tool schemas and dispatches calls against an EntityStore."""

    _PARAM_JSON_TYPES = {
        "string": "string",
        "number": "number",
        "integer": "integer",
        "boolean": "boolean",
        "object": "object",
        "array": "array",
    }

    def __init__(
        self,
        pd: ProcessDefinition,
        store: EntityStore,
        scenario: Scenario | None = None,
        restrict_to_defined_tools: bool = False,
    ):
        # Lazy import breaks the mock_env <-> control_tools cycle (that module imports
        # ToolOutcome / _infer_operation / _compare from here).
        from sim_harness.control_tools import ControlToolset

        self._pd = pd
        self._store = store
        self._tools = {t.name: t for t in pd.tools}
        # A list (not a dict keyed by tool) so one tool can carry several faults with
        # different ``when_args`` — succeed for some inputs, fail for others.
        self._failures: list[InjectedFailure] = list(scenario.injected_failures) if scenario else []
        # When restricted, the agent is offered ONLY the process's own (file-defined) tools;
        # the built-in control tools are neither advertised nor reserved.
        self._restrict = restrict_to_defined_tools
        self._control = ControlToolset(pd, store)
        self._control_names = self._control.tool_names()
        # Reserved built-in names take precedence over (and shadow) same-named PD tools —
        # except in restricted mode, where no built-ins are offered so nothing is reserved.
        self._reserved = set() if self._restrict else set(self._control_names)

    # ----- Anthropic schemas ----------------------------------------------

    def tool_schemas(self) -> list[dict[str, Any]]:
        """The per-tool schema *table*: one entry per callable tool, each with its own
        name / description / input_schema, sourced from the input catalog (+ built-in
        control tools when not restricted).

        This is the table the ``tool_call`` wrapper dispatches through and that the manual
        sandbox renders input forms from. It is NOT what the agent is offered directly —
        see :meth:`anthropic_tools`.
        """
        # PD tools that collide with a reserved built-in name are shadowed (none reserved
        # in restricted mode).
        pd_tools = [self._tool_schema(t) for t in self._pd.tools if t.name not in self._reserved]
        if self._restrict:
            return pd_tools
        # Built-in control tools first; then the process's own tools.
        return self._control.schemas() + pd_tools

    def anthropic_tools(self) -> list[dict[str, Any]]:
        """The tools offered to the agent: a SINGLE ``tool_call`` function.

        Every tool is invoked through it. The available tools and their parameter schemas
        (the :meth:`tool_schemas` table) are embedded in the ``tool_call`` description and
        constrained by an enum on ``tool_name``, so the model still knows exactly what it
        can call and with which arguments.
        """
        return [self._tool_call_schema()]

    def _tool_call_schema(self) -> dict[str, Any]:
        table = self.tool_schemas()
        names = [s["name"] for s in table]
        return {
            "name": TOOL_CALL_NAME,
            "description": (
                "The single entry point for every tool. To use a tool, call `tool_call` "
                "with `tool_name` set to the tool's exact name and `arguments` set to an "
                "object of that tool's parameters. The available tools and their parameters "
                "are:\n\n" + _render_tool_table(table)
            ),
            "input_schema": {
                "type": "object",
                "properties": {
                    "tool_name": {
                        "type": "string",
                        "enum": names,
                        "description": "Exact name of the tool to invoke (one of the listed tools).",
                    },
                    "arguments": {
                        "type": "object",
                        "description": "Arguments for the named tool, matching its parameter schema.",
                    },
                },
                "required": ["tool_name", "arguments"],
            },
        }

    def unwrap_call(self, name: str, tool_input: dict[str, Any]) -> tuple[str, dict[str, Any]]:
        """Resolve a raw tool_use ``(name, input)`` to the real ``(tool_name, arguments)``.

        A ``tool_call`` envelope is unwrapped to its inner ``tool_name`` / ``arguments``;
        anything else (e.g. a direct call in an offline test) is returned unchanged. The
        returned arguments are always a dict.
        """
        if name != TOOL_CALL_NAME:
            return name, (tool_input if isinstance(tool_input, dict) else {})
        inner = tool_input.get("tool_name") or ""
        args = tool_input.get("arguments")
        return inner, (args if isinstance(args, dict) else {})

    def _tool_schema(self, tool: Tool) -> dict[str, Any]:
        properties: dict[str, Any] = {}
        required: list[str] = []
        for p in tool.parameters:
            properties[p.name] = {
                "type": self._PARAM_JSON_TYPES.get(p.type, "string"),
                "description": p.description,
            }
            if p.required:
                required.append(p.name)
        desc = tool.description
        if tool.returns:
            desc = f"{desc}\nReturns: {tool.returns}"
        return {
            "name": tool.name,
            "description": desc,
            "input_schema": {"type": "object", "properties": properties, "required": required},
        }

    # ----- catalog (UI environment preview) --------------------------------

    def catalog(self) -> list[ToolDescriptor]:
        """Describe every tool the agent sees, grouped for the environment preview.

        Order: process-control tools, then the process's own tools (with their read/write
        behavior and any injected fault for this scenario).
        """
        out: list[ToolDescriptor] = []
        if not self._restrict:
            for name, behavior in self._control.describe():
                out.append(ToolDescriptor(name=name, category="Process control", behavior=behavior))
        for t in self._pd.tools:
            if t.name in self._reserved:
                continue  # shadowed by a built-in of the same name
            faults = [f for f in self._failures if f.tool == t.name]
            note = None
            if faults:
                parts = []
                for f in faults:
                    verb = "error" if f.mode == "error" else "return no data"
                    cond = (" when " + ", ".join(f"{k}={v}" for k, v in f.when_args.items())
                            if f.when_args else " (every call)")
                    parts.append(f"forced to {verb}{cond}: {f.message}")
                note = "; ".join(parts)
            behavior = self._pd_tool_behavior(t)
            out.append(ToolDescriptor(
                name=t.name, category="Process tool",
                behavior=behavior, entity=t.entity, failure=note))
        return out

    def _pd_tool_behavior(self, tool: Tool) -> str:
        """Plain-English account of what a PD tool does when the agent calls it."""
        if tool.entity and tool.entity in self._store.records:
            op = _infer_operation(tool)
            verb = {
                "lookup": f"reads matching {tool.entity} records from the store",
                "create": f"inserts a new {tool.entity} record into the store",
                "update": f"updates matching {tool.entity} records in the store",
                "upsert": f"opens a new {tool.entity} record, or updates the matching one if it exists",
                "delete": f"deletes matching {tool.entity} records from the store",
            }.get(op or "")
            if verb:
                return verb
            # compute/notify on an entity: a deterministic response shaped by its output fields.
            return f"operates on the {tool.entity} record store"
        if tool.returns_fields:
            return ("returns a deterministic response shaped like its declared output fields"
                    + (f" ({tool.returns})" if tool.returns else ""))
        return (f"returns a canned response echoing its inputs"
                + (f" ({tool.returns})" if tool.returns else ""))

    # ----- dispatch --------------------------------------------------------

    def _matching_failure(self, name: str, args: dict[str, Any]) -> InjectedFailure | None:
        """The injected fault that applies to this call, if any.

        A fault applies when its tool matches and its ``when_args`` is a subset of the call's
        input (an empty ``when_args`` matches every call). When several apply, the most
        specific one — the most ``when_args`` keys — wins, so a per-input fault beats a
        catch-all on the same tool.
        """
        matches = [f for f in self._failures
                   if f.tool == name and _records_match(args, f.when_args)]
        return max(matches, key=lambda f: len(f.when_args), default=None)

    def dispatch(self, name: str, tool_input: dict[str, Any]) -> ToolOutcome:
        # Defensive: a caller that forwards the raw ``tool_call`` envelope (rather than the
        # unwrapped inner tool) still dispatches correctly. unwrap_call is idempotent for
        # real tool names, so direct callers (manual sandbox, tests) are unaffected.
        if name == TOOL_CALL_NAME:
            name, tool_input = self.unwrap_call(name, tool_input)
        # Built-in control tools are always reliable (no injected faults) and take
        # precedence over any same-named PD tool.
        if name in self._control_names:
            return self._control.dispatch(name, tool_input)

        tool = self._tools.get(name)
        if tool is None:
            return ToolOutcome({"error": f"unknown tool '{name}'"}, is_error=True)

        failure = self._matching_failure(name, tool_input)
        if failure is not None:
            if failure.mode == "error":
                return ToolOutcome({"error": failure.message}, is_error=True)
            return ToolOutcome({"result": [], "note": failure.message})  # empty

        # Entity-bound tools run real CRUD against the store; everything else returns a
        # deterministic response shaped by the tool's declared output fields.
        if tool.entity and tool.entity in self._store.records:
            return self._dispatch_crud(tool, tool_input)
        return self._dispatch_templated(tool, tool_input)

    @staticmethod
    def _shape_lookup_output(tool: Tool, rows: list[dict[str, Any]]) -> dict[str, Any]:
        """Shape a lookup's return to honor the tool's declared output schema.

        A real read tool declares its results under a named collection (e.g. ``merchants:
        array`` or ``terminal_details: object``); the generic ``{"result": rows}`` envelope
        doesn't carry that name, so the result read as off-schema against ``returns_fields``.
        When the tool declares exactly one array/object output field, file the rows under that
        name — an ``array`` field gets the full list, an ``object`` field gets the single
        (first) matched record. Tools with no such single-collection declaration keep the
        generic ``result`` key.
        """
        fields = tool.returns_fields
        if len(fields) == 1:
            ((name, json_type),) = fields.items()
            if json_type == "array":
                return {name: rows}
            if json_type == "object":
                return {name: (rows[0] if rows else {})}
        return {"result": rows}

    def _dispatch_crud(self, tool: Tool, args: dict[str, Any]) -> ToolOutcome:
        entity = tool.entity
        key_field = next((e.key_field for e in self._pd.entities if e.name == entity), None)
        op = _infer_operation(tool)

        if op == "lookup":
            where = {k: v for k, v in args.items() if v is not None}
            rows = self._store.query(entity, where)
            payload = self._shape_lookup_output(tool, rows)
            if not rows:
                payload["note"] = f"no {entity} record matched {where}"
            return ToolOutcome(payload)

        if op == "create":
            record = dict(args)
            # A server-assigned key (e.g. request_id) isn't a caller input, so a create that
            # omits it would insert an unkeyed record that no later lookup/update-by-key could
            # ever match — silently making create-then-update flows unwinnable. Mint a
            # deterministic id when the key is absent, and return it so the agent can reuse it.
            if key_field and not record.get(key_field):
                record[key_field] = self._generate_key(entity, key_field)
            self._store.insert(entity, record)
            return ToolOutcome({"status": "created", "entity": entity, "record": record})

        if op == "update":
            where = self._key_filter(args, key_field)
            changes = {k: v for k, v in args.items() if k not in where}
            n = self._store.update(entity, where, changes)
            if n == 0:
                return ToolOutcome(
                    {"error": f"no {entity} record matched {where} to update"}, is_error=True
                )
            return ToolOutcome({"status": "updated", "entity": entity, "matched": n, "changes": changes})

        if op == "upsert":
            # A create-or-update tool ("manage…"), with two distinct caller intents:
            #   * the caller targets a record by THIS entity's key -> update it in place. If
            #     nothing matches, that's a real error (the agent aimed at a record that
            #     doesn't exist) — NOT a silent create that would mask the mistake.
            #   * the caller supplies no key for this entity -> open a new record, minting the
            #     key. This is what lets the happy path open a record the store doesn't hold.
            # (A foreign id like merchant_id on a SupportTicket is not this entity's key, so it
            # doesn't count as targeting an existing record.)
            if key_field and args.get(key_field) not in (None, ""):
                where = {key_field: args[key_field]}
                changes = {k: v for k, v in args.items() if k != key_field}
                n = self._store.update(entity, where, changes)
                if n == 0:
                    return ToolOutcome(
                        {"error": f"no {entity} record matched {where}; not creating one"},
                        is_error=True,
                    )
                return ToolOutcome(
                    {"status": "updated", "entity": entity, "matched": n, "changes": changes}
                )
            record = dict(args)
            if key_field:
                record[key_field] = self._generate_key(entity, key_field)
            self._store.insert(entity, record)
            return ToolOutcome({"status": "created", "entity": entity, "record": record})

        if op == "delete":
            where = self._key_filter(args, key_field)
            n = self._store.delete(entity, where)
            return ToolOutcome({"status": "deleted", "entity": entity, "matched": n})

        # compute / notify / unknown -> the templated, output-schema-shaped response.
        return self._dispatch_templated(tool, args)

    def _generate_key(self, entity: str, key_field: str) -> str:
        """Mint a deterministic, collision-free id for a created record's missing key.

        ``{ENTITY}-{n}`` with n the lowest positive integer not already used by an existing
        record's key value — deterministic so runs stay reproducible.
        """
        existing = {r.get(key_field) for r in self._store.records.get(entity, [])}
        prefix = "".join(ch for ch in entity.upper() if ch.isalnum()) or "REC"
        n = 1
        while f"{prefix}-{n}" in existing:
            n += 1
        return f"{prefix}-{n}"

    def _key_filter(self, args: dict[str, Any], key_field: str | None) -> dict[str, Any]:
        if key_field and key_field in args:
            return {key_field: args[key_field]}
        # Fall back to any id-like arg, else everything.
        for k, v in args.items():
            if k.endswith("_id") or k == "id":
                return {k: v}
        return dict(args)

    def _dispatch_templated(self, tool: Tool, args: dict[str, Any]) -> ToolOutcome:
        """Deterministic canned response for tools with no real capability backend.

        If the tool declares output fields (``returns_fields``), the response is shaped like
        them — a success unless a field clearly denotes an error — so e.g. an authentication
        tool returns ``{authenticated: true, session_token: ...}`` instead of a generic echo.
        """
        if tool.returns_fields:
            content = {f: self._synth_output(f, t, tool) for f, t in tool.returns_fields.items()}
            content.setdefault("status", "ok")
            return ToolOutcome(content)
        return ToolOutcome(
            {
                "status": "ok",
                "tool": tool.name,
                "echo": dict(args),
                "note": tool.returns or "completed",
            }
        )

    @staticmethod
    def _synth_output(field: str, json_type: str, tool: Tool) -> Any:
        """A deterministic placeholder value for one declared output field (success-shaped)."""
        fl = field.lower()
        if json_type == "boolean":
            # Error/negative flags resolve False; affirmative flags (authenticated, valid…) True.
            return not any(w in fl for w in ("error", "fail", "denied", "invalid", "missing"))
        if json_type in ("number", "integer"):
            return 0
        if json_type == "array":
            return []
        if json_type == "object":
            return {}
        # string
        if "error" in fl or "message" in fl:
            return ""
        if fl.endswith("token") or fl.endswith("_id") or fl == "id" or "session" in fl:
            return f"{tool.name.upper()}-1"
        return "ok"
