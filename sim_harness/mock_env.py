"""The mock simulation environment: an in-memory entity store + a mock tool registry.

This is the deterministic heart of the harness — no LLM calls — so simulation runs
are reproducible and the whole pipeline is unit-testable offline.

* :class:`EntityStore` holds records per entity, seeded from the PD sample records and
  overridden by a scenario's ``initial_state``. It supports query/insert/update/delete.
* :class:`MockToolRegistry` builds each tool's schema (from the input global catalog) and
  offers the agent each business tool as its own first-class function (so a run is
  indistinguishable from a real API integration). The built-in control tools are NOT
  offered to the agent — they remain available only to the manual/debug sandbox. Handlers
  are *deterministic-first*: tools bound to an entity (``operation`` + ``entity``) read/write
  the store as real CRUD and return the affected resource; unbound tools return a
  deterministic response shaped from their declared output. Tools named in the scenario's
  ``injected_failures`` instead return a structured API error / empty result, which is
  exactly what drives the exception paths.

Result payloads are shaped to read like a real API response: no harness internals
(``_trace_nonce``, ``echo``, ``entity``, ``matched`` …) ever appear in the content the agent
sees. Mock/harness labeling lives only in this module's docstrings, the UI catalog, and the
tool-tracing log.
"""

from __future__ import annotations

import copy
import hashlib
from collections.abc import Iterable
from dataclasses import dataclass
from typing import Any

from sim_harness.pd_map_import import infer_operation
from sim_harness.schema import InjectedFailure, ProcessDefinition, Scenario, Tool

# Authentication field/param synonyms mapped to ONE canonical kind, so that (e.g.) password,
# passcode and credential are the same secret, and username, account and login are the same
# identity — a run has exactly one username / password / otp / token, never several. Secret
# words are listed before identity words so a name like ``user_password`` reads as a password.
_AUTH_SYNONYMS: tuple[tuple[str, str], ...] = (
    ("password", "password"), ("passcode", "password"), ("credential", "password"),
    ("secret", "password"),
    ("otp", "otp"), ("pin", "otp"),
    ("token", "token"), ("session", "token"), ("api_key", "token"), ("apikey", "token"),
    ("username", "username"), ("user_id", "username"), ("userid", "username"),
    ("account", "username"), ("login", "username"), ("email", "username"), ("user", "username"),
)

#: Canonical auth kinds a run generates a single value for.
_AUTH_KINDS = ("username", "password", "otp", "token")
#: Kinds that are secrets (a wrong one denies auth); ``username`` is an identity, not a secret.
_SECRET_KINDS = frozenset({"password", "otp", "token"})
#: Optional second factors — validated only when supplied, so a correct username + password
#: still authenticates when MFA is omitted. A supplied-but-wrong factor still fails.
_OPTIONAL_AUTH_KINDS = frozenset({"otp", "token"})

#: A stable, non-secret seed for DERIVING the run's canonical credentials. The correct
#: username/password/otp are not stored as literals anywhere — each is computed deterministically
#: from its kind (below), so the value a tool REVEALS (a credentials vault / RetrieveCredentials),
#: the value AuthenticateUser VALIDATES, and the value the UI DISPLAYS all agree without a
#: magic-string table. There is one right username + password (+ otp/token) per kind.
_CREDENTIAL_SEED = "agent-sim-harness/credential/v1"


def _credential_digest(kind: str) -> str:
    """A stable hex digest for a credential kind — the basis for every derived credential value."""
    return hashlib.sha256(f"{_CREDENTIAL_SEED}:{kind}".encode()).hexdigest()


def credential_value(kind: str) -> str:
    """Derive the run's single correct value for a credential kind — deterministic and readably
    formatted, computed from the kind (no hardcoded credential literals). Unknown kinds yield ''.

    The *format* per kind is code (a readable OTP is 6 digits, a token looks opaque, …); only
    the derivation seed is a constant, never the answer itself.
    """
    if kind not in _AUTH_KINDS:
        return ""
    n = int(_credential_digest(kind), 16)
    if kind == "otp":
        return str(n % 1_000_000).zfill(6)              # 6-digit one-time code
    if kind == "token":
        return "tok_" + _credential_digest(kind)[:24]   # opaque-looking session token
    if kind == "username":
        return "user_" + str(n % 10_000).zfill(4)       # readable handle, e.g. user_4821
    if kind == "password":
        return "Pw" + str(n % 1_000_000).zfill(6) + "!"  # password-shaped: caps + digits + symbol
    return _credential_digest(kind)[:16]


def correct_credentials() -> dict[str, str]:
    """The run's single correct credential set, keyed by kind — shared by the tool that reveals
    it, the tool that validates it, and every UI surface that displays it."""
    return {k: credential_value(k) for k in _AUTH_KINDS}


def _auth_kind(name: str) -> str | None:
    """The canonical auth kind (``username``/``password``/``otp``/``token``) a field/param name
    denotes, or ``None``. Synonyms collapse to one kind, so a tool that reveals a credential and
    a tool that validates it agree on the same generated value."""
    n = name.lower()
    for word, kind in _AUTH_SYNONYMS:
        if word in n:
            return kind
    return None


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


def _api_error(code: str, message: str, status: int) -> ToolOutcome:
    """A structured, provider-agnostic API error the agent sees as a real failure.

    Shape: ``{"error": {"code": ..., "message": ..., "status": <http-like int>}}`` — no
    harness internals, mirroring how a real service reports a failure.
    """
    return ToolOutcome(
        {"error": {"code": code, "message": message, "status": status}}, is_error=True
    )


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


# The concrete input/output VALUES a tool produces are recorded per tool by
# :mod:`sim_harness.tool_value_cache`, which mocks the scenarios (dispatching each scenario's
# expected tool inputs through this registry) and writes one JSON value file per exercised tool.
# At agent-run time the runner replays a recorded output for an exact expected-input match (so an
# id like TID-5501 has one visible source); any other input falls through to the mock dispatch
# below — through :meth:`MockToolRegistry.dispatch_off_script`, so a non-conforming call gets a
# realistic response, and a write among them persists only under the parameter names the
# recordings declare.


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

#: The CRUD ops that PERSIST something. ``lookup`` is the only read, so everything else in
#: :data:`_CRUD_OPS` mutates the entity store.
_WRITE_OPS = _CRUD_OPS - {"lookup"}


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


# --- tool category (how the mock will handle the call) --------------------------
# The three ways ``dispatch`` handles a tool, derived from its schema (not stored on the
# tool). Used by the UI to denote each tool; the agent never sees this.
CATEGORY_DATA_MATCHING = "Data-matching"  # entity-bound CRUD: matches input against the store
CATEGORY_VALIDATION = "Validation"        # secret input + boolean output: checks the run secret
CATEGORY_TEMPLATED = "Templated"          # no backend: synthesized success, input not matched


def classify_tool_category(tool: Tool) -> str:
    """Which dispatch path a tool takes, mirroring :meth:`MockToolRegistry.dispatch`.

    Entity-bound + CRUD op ⇒ data-matching; else secret param + boolean output ⇒ validation;
    else templated. A static property of the tool's schema.
    """
    if tool.entity and _infer_operation(tool) in _CRUD_OPS:
        return CATEGORY_DATA_MATCHING
    has_secret = any(_auth_kind(p.name) in _SECRET_KINDS for p in tool.parameters)
    has_bool = any(ty == "boolean" for ty in tool.returns_fields.values())
    if has_secret and has_bool:
        return CATEGORY_VALIDATION
    return CATEGORY_TEMPLATED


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
    ):
        # Lazy import breaks the mock_env <-> control_tools cycle (that module imports
        # ToolOutcome / _infer_operation / _compare from here).
        from sim_harness.control_tools import ControlToolset

        self._pd = pd
        self._store = store
        self._tools = {t.name: t for t in pd.tools}
        # Per-run generated secrets (e.g. the run's password), keyed by credential kind. A tool
        # that reveals a secret and a tool that validates it share these, so wrong input fails.
        self._secrets: dict[str, str] = {}
        # A list (not a dict keyed by tool) so one tool can carry several faults with
        # different ``when_args`` — succeed for some inputs, fail for others.
        self._failures: list[InjectedFailure] = list(scenario.injected_failures) if scenario else []
        # Control tools are NOT offered to the agent — they remain available only to the
        # manual/debug sandbox (see :meth:`tool_schemas`). Their names are still reserved so a
        # same-named PD tool doesn't collide with them in the manual sandbox / dispatch.
        self._control = ControlToolset(pd, store)
        self._control_names = self._control.tool_names()
        self._reserved = set(self._control_names)

    # ----- Anthropic schemas ----------------------------------------------

    def tool_schemas(self) -> list[dict[str, Any]]:
        """The per-tool schema *table* used by the manual/debug sandbox: one entry per
        callable tool (the process's own tools plus the built-in control tools), each with
        its own name / description / input_schema.

        This is what the manual sandbox renders input forms from. It is NOT what the agent is
        offered — the agent never sees the control tools (see :meth:`anthropic_tools`).
        """
        # PD tools that collide with a reserved built-in name are shadowed.
        pd_tools = [self._tool_schema(t) for t in self._pd.tools if t.name not in self._reserved]
        # Built-in control tools first; then the process's own tools.
        return self._control.schemas() + pd_tools

    def anthropic_tools(self) -> list[dict[str, Any]]:
        """The tools offered to the agent: each business tool as its own function.

        Every process tool is a first-class Anthropic function with its real name and
        parameter schema, so a run is indistinguishable from a real API integration. The
        built-in control tools are deliberately NOT offered here.
        """
        return [self._tool_schema(t) for t in self._pd.tools if t.name not in self._reserved]

    def unwrap_call(self, name: str, tool_input: dict[str, Any]) -> tuple[str, dict[str, Any]]:
        """Identity passthrough kept for back-compat with callers of the legacy API.

        Tools are now offered as individual functions, so ``name``/``tool_input`` already
        refer to the real tool and its arguments; this just guarantees a dict for args.
        """
        return name, (tool_input if isinstance(tool_input, dict) else {})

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
        """Describe every tool the agent sees, for the environment preview.

        Only the process's own tools (with their read/write behavior and any injected fault
        for this scenario) — the built-in control tools are not offered to the agent.
        """
        out: list[ToolDescriptor] = []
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

    def matching_failure(self, name: str, args: dict[str, Any]) -> InjectedFailure | None:
        """The injected fault that applies to this call, if any.

        A fault applies when its tool matches and its ``when_args`` is a subset of the call's
        input (an empty ``when_args`` matches every call). When several apply, the most
        specific one — the most ``when_args`` keys — wins, so a per-input fault beats a
        catch-all on the same tool.

        Public so callers (e.g. the agent runner's value-cache replay) can tell whether this
        scenario would fault a call before deciding to replay a cached success for it.
        """
        matches = [f for f in self._failures
                   if f.tool == name and _records_match(args, f.when_args)]
        return max(matches, key=lambda f: len(f.when_args), default=None)

    def apply_recorded_write(
        self, name: str, recorded_input: dict[str, Any]
    ) -> ToolOutcome | None:
        """Land a REPLAYED write in the store, using the recorded input.

        A cache hit serves the recorded output without dispatching, so the store would never see
        the write. That matters because the evaluator grades a scenario's ``success_criteria``
        against final store state (:func:`sim_harness.evaluator._score_task_completion`) — an
        unapplied create reads as "the agent never did it", scoring 0 for a correct run.

        The RECORDED input is applied, never the agent's raw arguments, so extra off-script
        content (free-text analysis packed into a spare param) cannot reach the store even though
        it no longer prevents the match. The dispatch runs for its side effect only; the response
        the agent sees remains the recorded output.

        Returns the dispatch's own :class:`ToolOutcome`, or ``None`` when there was nothing to
        apply (unknown tool, or a tool whose operation doesn't persist). **The caller must check
        it.** The dispatch can genuinely fail — one value file is shared by every scenario, so a
        recorded ``update``/``delete`` input can name a record that THIS scenario's store never
        seeded, and 404. Reporting success unconditionally made that outcome invisible: the agent
        is handed a replayed success, the store stays empty, and the criterion over that state
        reads as unmet with nothing anywhere explaining why.
        """
        tool = self._tools.get(name)
        if tool is None or _infer_operation(tool) not in _WRITE_OPS:
            return None
        return self.dispatch(name, recorded_input)

    def dispatch_off_script(
        self, name: str, tool_input: dict[str, Any], recorded_arg_names: Iterable[str]
    ) -> ToolOutcome:
        """Serve a call that matched none of the tool's recorded expected inputs.

        The agent went somewhere the scenario never anticipated, so it is served by the live mock
        and gets a realistic, correctly-shaped response — including a 404 for a dangling key, and
        a created resource echoing its minted id.

        A read or templated call is dispatched **as-is**: it writes nothing, and narrowing its
        input would *widen* its result (a lookup stripped of the field it filtered on matches every
        record instead of the one asked for).

        A WRITE is dispatched with its arguments narrowed to ``recorded_arg_names`` — the parameter
        names the tool's recorded expectations declare
        (:meth:`~sim_harness.tool_value_cache.ToolValueCache.expected_arg_names`) — and it
        **persists**. The cache defines the shape of the write; the agent supplies the values. So a
        parameter no expectation ever names — free-text analysis packed into a spare param — still
        cannot reach the store, while the agent's own identifiers do.

        Why it persists at all: a write only ever reached the store by matching a recorded input
        *value for value*, and a recorded input can pin a value the agent has no way to reproduce
        (an id it mints, or a free-text field the scenario author worded differently). Every such
        write was discarded while the agent was told it succeeded, so a run that did exactly the
        right thing left an empty store, and ``success_criteria`` over that state — the whole of
        ``task_completion`` — scored 0 with nothing in the trace explaining why. For a process
        whose only write tool has a free-text parameter, that made the happy path unwinnable by
        construction.

        Two narrowing details keep the write well-formed:

        * The bound entity's ``key_field`` is always kept when the agent supplied it. Otherwise an
          ``update``/``upsert``/``delete`` whose target id isn't in the recorded shape (a create was
          recorded, so no id appears) would lose the id and mint a second record instead of
          changing the intended one.
        * If narrowing leaves NOTHING, the call shares no parameter at all with what was recorded
          and is dispatched without persisting instead — writing a record with no fields but a
          minted key would put a junk row in the state the evaluator grades.
        """
        tool = self._tools.get(name)
        if tool is None or _infer_operation(tool) not in _WRITE_OPS:
            return self.dispatch(name, tool_input)

        allowed = set(recorded_arg_names)
        entity = self._pd.entity(tool.entity) if tool.entity else None
        if entity is not None and entity.key_field:
            allowed.add(entity.key_field)
        narrowed = {k: v for k, v in tool_input.items() if k in allowed}
        if not narrowed:
            return self.dispatch_without_persisting(name, tool_input)
        return self.dispatch(name, narrowed)

    def dispatch_without_persisting(self, name: str, tool_input: dict[str, Any]) -> ToolOutcome:
        """:meth:`dispatch`, with any store mutation the call makes rolled back afterwards.

        Used where a dispatch is wanted for its RESPONSE only and its write would be a phantom:
        :func:`~sim_harness.tool_value_cache.build_tool_value_cache` synthesizing a representative
        call for a tool no scenario exercised, and :meth:`dispatch_off_script` for a call that
        shares no recorded parameter to narrow to.

        Read and templated calls are dispatched directly: they write nothing, so there is no
        snapshot to take. Only a write op pays the copy.
        """
        tool = self._tools.get(name)
        if tool is None or _infer_operation(tool) not in _WRITE_OPS:
            return self.dispatch(name, tool_input)
        saved = self._store.snapshot()
        try:
            return self.dispatch(name, tool_input)
        finally:
            self._store.records = saved

    def dispatch(self, name: str, tool_input: dict[str, Any]) -> ToolOutcome:
        # Built-in control tools are reliable (no injected faults) and reachable only from the
        # manual/debug sandbox — the agent is never offered them.
        if name in self._control_names:
            return self._control.dispatch(name, tool_input)

        tool = self._tools.get(name)
        if tool is None:
            return _api_error("not_found", f"No such tool: {name}", 404)

        failure = self.matching_failure(name, tool_input)
        if failure is not None:
            if failure.mode == "error":
                return _api_error(failure.code, failure.message, failure.status)
            # "empty" fault: a successful call that returns no data, shaped like the tool's
            # declared collection (an empty list/object) — a real "no results" response.
            return ToolOutcome(self._shape_lookup_output(tool, []))

        # An entity-bound ACTION tool (a non-CRUD op — compute/notify) references a record but
        # neither reads nor writes it. Verify the referenced record exists before returning a
        # success, so a dangling reference (e.g. auditing an unknown merchant) fails instead of a
        # false-positive success. Runs whether or not the entity's store is seeded (an unseeded
        # entity means nothing matches, so the reference fails).
        if tool.entity and _infer_operation(tool) not in _CRUD_OPS:
            missing = self._missing_reference(tool, tool_input)
            if missing is not None:
                return _api_error("not_found", missing, 404)
            return self._dispatch_templated(tool, tool_input)

        # Entity-bound CRUD tools run real CRUD against the store; everything else returns a
        # deterministic response shaped by the tool's declared output fields.
        if tool.entity and tool.entity in self._store.records:
            return self._dispatch_crud(tool, tool_input)
        return self._dispatch_templated(tool, tool_input)

    def _missing_reference(self, tool: Tool, args: dict[str, Any]) -> str | None:
        """For an entity-bound action tool, whether its referenced record is absent.

        Narrows the call args to the bound entity's real fields (ignoring non-field params like
        ``status_filter`` or date ranges), then checks the store: if the call names an entity
        field but no record matches, returns an error message; otherwise ``None`` (the reference
        resolves, or the call names no entity field to validate)."""
        entity = tool.entity
        ent = next((e for e in self._pd.entities if e.name == entity), None)
        ent_fields = set(ent.fields) if ent and ent.fields else None
        where = {
            k: v for k, v in args.items()
            if v is not None and (ent_fields is None or k in ent_fields)
        }
        if not where:
            return None  # nothing to validate the reference against
        if self._store.query(entity, where):
            return None
        return f"No {entity} matches {where}; cannot {tool.name}."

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

    def _shape_write_output(
        self, tool: Tool, record: dict[str, Any], key_field: str | None
    ) -> dict[str, Any]:
        """Shape a write's return to honor the tool's declared output schema.

        The write branches used to return the stored record verbatim, so the response was an ECHO
        OF THE INPUT. That is not the tool's output: ``ManageSupportTicket`` declares it returns
        ``{status, confirmation_message, ticket_number}``, and echoing gave back
        ``{merchant_id, closure_motive, notes, …}`` — not one declared field, plus every free-text
        argument the caller happened to send. Those echoes then became the recorded ``output`` in
        the per-tool value cache, where the UI presents them as the tool's expected values, so a
        narrative the scenario generator invented for a ``notes`` parameter was displayed as
        something the system returns. The read path has honored the declared schema since the
        lookup shaping was added (:meth:`_shape_lookup_output`); this is its write-side counterpart.

        Declared fields are synthesized exactly as :meth:`_dispatch_templated` does, except that a
        declared name the stored record actually carries takes the record's real value — a
        response should report what was written where it can.

        The entity's key is always included. It is the one input-independent fact a write
        produces, it is minted server-side for a create, and dropping it would leave the caller
        unable to address the record it just made — the create-then-update flow that an earlier
        fix exists to keep winnable. A tool that declares no output fields keeps returning the
        record, since there is no declared shape to honor.
        """
        fields = tool.returns_fields
        if not fields:
            return dict(record)
        out = {
            name: (record[name] if name in record else self._synth_output(name, json_type, tool))
            for name, json_type in fields.items()
        }
        if key_field and key_field in record and key_field not in out:
            out[key_field] = record[key_field]
        return out

    def _dispatch_crud(self, tool: Tool, args: dict[str, Any]) -> ToolOutcome:
        entity = tool.entity
        ent = next((e for e in self._pd.entities if e.name == entity), None)
        key_field = ent.key_field if ent else None
        op = _infer_operation(tool)

        if op == "lookup":
            # Filter records ONLY by args that are actual entity fields. A read tool often takes
            # parameters that aren't stored fields — date ranges (start_date/end_date), or
            # alternate search terms (merchant_name/fiscal_code). Treating those as equality
            # filters would match no record and wrongly return blank; they're ignored here so a
            # lookup by a real field (terminal_id, merchant_id) returns its records.
            ent_fields = set(ent.fields) if ent and ent.fields else None
            where = {
                k: v for k, v in args.items()
                if v is not None and (ent_fields is None or k in ent_fields)
            }
            rows = self._store.query(entity, where)
            # No match returns an empty collection — a real "no results" response, no note.
            return ToolOutcome(self._shape_lookup_output(tool, rows))

        if op == "create":
            record = dict(args)
            # A server-assigned key (e.g. request_id) isn't a caller input, so a create that
            # omits it would insert an unkeyed record that no later lookup/update-by-key could
            # ever match — silently making create-then-update flows unwinnable. Mint a
            # deterministic id when the key is absent, and return it so the agent can reuse it.
            if key_field and not record.get(key_field):
                record[key_field] = self._generate_key(entity, key_field)
            self._store.insert(entity, record)
            # Return the created resource, shaped by the tool's declared output fields.
            return ToolOutcome(self._shape_write_output(tool, record, key_field))

        if op == "update":
            where = self._key_filter(args, key_field)
            changes = {k: v for k, v in args.items() if k not in where}
            n = self._store.update(entity, where, changes)
            if n == 0:
                return _api_error("not_found", f"No {entity} matching {where}.", 404)
            # Return the updated resource, shaped by the tool's declared output fields.
            updated = self._store.query(entity, where)
            return ToolOutcome(
                self._shape_write_output(tool, updated[0] if updated else changes, key_field))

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
                    return _api_error("not_found", f"No {entity} matching {where}.", 404)
                updated = self._store.query(entity, where)
                return ToolOutcome(
                    self._shape_write_output(tool, updated[0] if updated else args, key_field))
            record = dict(args)
            if key_field:
                record[key_field] = self._generate_key(entity, key_field)
            self._store.insert(entity, record)
            return ToolOutcome(self._shape_write_output(tool, record, key_field))

        if op == "delete":
            where = self._key_filter(args, key_field)
            n = self._store.delete(entity, where)
            if n == 0:
                return _api_error("not_found", f"No {entity} matching {where}.", 404)
            key_value = where.get(key_field) if key_field else next(iter(where.values()), None)
            return ToolOutcome({"deleted": True, "id": key_value})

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

    def _secret_for(self, key: str) -> str:
        """The run's single correct value for a credential kind (e.g. ``password``).

        A run-stable value derived by :func:`credential_value`, so a tool that reveals a
        credential, the tool that validates it, and the UI that displays it all agree on the same
        string. Unknown kinds fall back to a deterministic hash.
        """
        if key not in self._secrets:
            self._secrets[key] = (
                credential_value(key)
                or hashlib.sha1(f"secret:{key}".encode()).hexdigest()[:16]
            )
        return self._secrets[key]

    def _dispatch_templated(self, tool: Tool, args: dict[str, Any]) -> ToolOutcome:
        """Deterministic canned response for tools with no real capability backend.

        A *validation* tool — one that takes a credential input (password/otp/token…) and
        returns a boolean — checks the supplied secret against the run's generated secret, so
        wrong input returns ``authenticated: false``. Other tools with declared output fields
        get a response shaped like those fields; a credential *output* field reveals the run's
        secret so a later validation call can use it. Tools with no declared output return a
        minimal neutral success.
        """
        fields = tool.returns_fields
        if not fields:
            return ToolOutcome({"success": True})

        # A validation tool is defined by its SCHEMA: it declares a credential parameter and
        # returns a boolean verdict. It authenticates ONLY when EVERY authentication input it
        # declares (identity AND credential — e.g. username AND password) equals the run's
        # generated value. A wrong or missing username, password, or otp fails.
        has_secret = any(
            _auth_kind(p.name) in _SECRET_KINDS for p in tool.parameters
        )
        has_bool = any(t == "boolean" for t in fields.values())
        if has_secret and has_bool:
            correct = self._credentials_match(tool, args)
            return ToolOutcome(self._validation_output(fields, tool, correct))

        content = {f: self._synth_output(f, t, tool) for f, t in fields.items()}
        return ToolOutcome(content)

    @staticmethod
    def _auth_params(tool: Tool) -> list[tuple[str, str]]:
        """Every authentication input the tool declares, as ``(kind, param_name)`` — the
        identity and credential params that must all match the run's correct values."""
        return [(_auth_kind(p.name), p.name) for p in tool.parameters if _auth_kind(p.name)]

    def _credentials_match(self, tool: Tool, args: dict[str, Any]) -> bool:
        """True iff the supplied credentials authenticate — only the one correct set passes.

        Every MANDATORY auth input the tool declares (identity + password — anything that is
        not an optional second factor) must be PRESENT and equal to the run's correct value; an
        OPTIONAL second factor (otp/token) is checked only when supplied. So a wrong or missing
        username/password fails, a wrong supplied otp fails, but an omitted otp does not — and
        the correct username/password (the one the workflow reveals) always passes.
        """
        auth_params = self._auth_params(tool)
        if not auth_params:
            return False
        checked_any = False
        for kind, pname in auth_params:
            supplied = args.get(pname)
            blank = supplied is None or (isinstance(supplied, str) and supplied.strip() == "")
            if kind in _OPTIONAL_AUTH_KINDS and blank:
                continue  # optional second factor omitted — not a wrong value
            checked_any = True
            if str(supplied) != self._secret_for(kind):
                return False
        return checked_any

    def credential_defaults(self, name: str) -> dict[str, str]:
        """The correct credential values keyed by the given tool's matching parameter names, so
        the manual form can pre-fill a validation tool and authenticate by default."""
        tool = self._tools.get(name)
        if tool is None:
            return {}
        out: dict[str, str] = {}
        for p in tool.parameters:
            kind = _auth_kind(p.name)
            if kind:
                out[p.name] = self._secret_for(kind)
        return out

    def _validation_output(self, fields: dict[str, str], tool: Tool, correct: bool) -> dict[str, Any]:
        """Shape a validation tool's output around whether the supplied secret was correct."""
        out: dict[str, Any] = {}
        for f, t in fields.items():
            fl = f.lower()
            if t == "boolean":
                # Affirmative flags (authenticated, valid) follow correctness; negative flags invert.
                negative = any(w in fl for w in ("error", "fail", "denied", "invalid", "missing"))
                out[f] = (not correct) if negative else correct
            elif t == "string" and ("error" in fl or "message" in fl):
                out[f] = "" if correct else "Invalid credentials."
            elif t == "string" and _auth_kind(f):
                # Reveal a session token / credential only on success.
                out[f] = self._secret_for(_auth_kind(f)) if correct else ""
            else:
                out[f] = self._synth_output(f, t, tool)
        return out

    def _synth_output(self, field: str, json_type: str, tool: Tool) -> Any:
        """A deterministic placeholder value for one declared output field (success-shaped)."""
        fl = field.lower()
        kind = _auth_kind(field)
        if json_type == "boolean":
            # Error/negative flags resolve False; affirmative flags (authenticated, valid…) True.
            return not any(w in fl for w in ("error", "fail", "denied", "invalid", "missing"))
        if json_type in ("number", "integer"):
            return 0
        if json_type == "array":
            return []
        if json_type == "object":
            if kind:
                # A credentials vault: reveal the run's generated identity + secrets so a
                # later validation call can authenticate with them.
                return {k: self._secret_for(k) for k in _AUTH_KINDS}
            return {}
        # string
        if "error" in fl or "message" in fl:
            return ""
        if kind:
            # A credential/identity output reveals the run's generated value, so a later
            # validation call can be authenticated with it.
            return self._secret_for(kind)
        if fl.endswith("_id") or fl == "id":
            # A realistic, deterministic id that doesn't obviously encode the tool name.
            return hashlib.sha1(f"{tool.name}:{field}".encode()).hexdigest()[:16]
        return "ok"
