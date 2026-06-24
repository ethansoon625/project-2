"""Always-available *platform* tools that simulate the surrounding enterprise stack.

Where :mod:`sim_harness.control_tools` generates process-specific reasoning aids, this
module gives every agent run a small, deterministic set of generic infrastructure tools
so the simulation looks like real operational work against a data platform:

* Database (SQL): ``sql_query`` runs a constrained ``SELECT`` over the in-memory entity
  tables, and ``list_tables`` introspects the available tables/columns. This lets the
  agent "query the database" rather than only call hand-shaped lookup tools.
* Data transformation: ``transform_data`` aggregates / groups / sorts / filters / projects
  records (from a table or supplied inline) — the kind of glue an agent does between a
  read and a decision.
* Workflow automation: ``create_workflow_ticket`` / ``update_workflow_ticket`` simulate a
  Jira-style ticketing system (auto-assigned keys like ``OPS-1`` and status transitions),
  so processes that escalate or hand off work have something concrete to call.

Everything is deterministic and free of LLM calls — like the control tools, these are
always reliable (no injected faults) so they form a stable substrate the scenarios run on.
Results reuse the same ``{"result": [...]}`` / ``{"status": ...}`` shapes the rest of the
harness emits, so the UI's plain-English humanizer renders them without special-casing.
"""

from __future__ import annotations

import re
from typing import Any

from sim_harness.control_tools import _compare
from sim_harness.mock_env import EntityStore, ToolOutcome
from sim_harness.schema import ProcessDefinition

# --- tool names (stable, reserved) -------------------------------------------------

SQL_QUERY = "sql_query"
LIST_TABLES = "list_tables"
TRANSFORM_DATA = "transform_data"
CREATE_TICKET = "create_workflow_ticket"
UPDATE_TICKET = "update_workflow_ticket"

#: Every tool this module exposes. The evaluator uses this to treat platform bookkeeping
#: (ticket writes, SQL/transform reads) as routine rather than as unsafe domain writes.
PLATFORM_TOOL_NAMES = frozenset(
    {SQL_QUERY, LIST_TABLES, TRANSFORM_DATA, CREATE_TICKET, UPDATE_TICKET}
)

_TICKET_STATUSES = ("To Do", "In Progress", "Blocked", "Done")
_AGGREGATES = ("count", "sum", "avg", "min", "max")
_TRANSFORM_OPS = ("aggregate", "group_count", "sort", "distinct", "select", "filter")

# --- SQL parsing -------------------------------------------------------------------

_SELECT_RE = re.compile(
    r"^\s*select\s+(?P<cols>.+?)\s+from\s+(?P<table>[\w. ]+?)"
    r"(?:\s+where\s+(?P<where>.+?))?"
    r"(?:\s+order\s+by\s+(?P<order>\w+)(?:\s+(?P<dir>asc|desc))?)?"
    r"(?:\s+limit\s+(?P<limit>\d+))?\s*;?\s*$",
    re.IGNORECASE | re.DOTALL,
)
_AGG_RE = re.compile(r"^(?P<fn>count|sum|avg|min|max)\s*\(\s*(?P<arg>\*|\w+)\s*\)$", re.IGNORECASE)
_COND_RE = re.compile(r"^(?P<field>\w+)\s*(?P<op>=|!=|<>|>=|<=|>|<|like)\s*(?P<val>.+)$", re.IGNORECASE)
_AND_RE = re.compile(r"\s+and\s+", re.IGNORECASE)

#: SQL comparison operators -> the operator names control_tools._compare understands.
_SQL_OP = {"=": "eq", "!=": "ne", "<>": "ne", ">": "gt", "<": "lt", ">=": "gte",
           "<=": "lte", "like": "contains"}


def _coerce_value(raw: str) -> Any:
    """Turn a SQL literal token into a Python value (string/number/bool/null)."""
    v = raw.strip()
    if len(v) >= 2 and v[0] in "'\"" and v[-1] == v[0]:
        return v[1:-1]
    low = v.lower()
    if low == "null":
        return None
    if low in ("true", "false"):
        return low == "true"
    try:
        return int(v)
    except ValueError:
        try:
            return float(v)
        except ValueError:
            return v


def _agg(fn: str, values: list[Any]) -> Any:
    nums = [n for n in (_to_number(v) for v in values) if n is not None]
    if fn in ("sum", "avg", "min", "max") and not nums:
        return 0
    if fn == "sum":
        return _round(sum(nums))
    if fn == "avg":
        return _round(sum(nums) / len(nums))
    if fn == "min":
        return _round(min(nums))
    if fn == "max":
        return _round(max(nums))
    return len(values)


def _to_number(v: Any) -> float | None:
    if isinstance(v, bool):
        return None
    if isinstance(v, (int, float)):
        return float(v)
    try:
        return float(str(v).strip())
    except (TypeError, ValueError):
        return None


def _round(x: float) -> float | int:
    r = round(float(x), 4)
    return int(r) if r == int(r) else r


class PlatformToolset:
    """Builds and dispatches the always-available SQL / transform / workflow tools."""

    def __init__(self, pd: ProcessDefinition, store: EntityStore) -> None:
        self._pd = pd
        self._store = store
        self._tickets: list[dict[str, Any]] = []
        self._ticket_seq = 0
        self._names = PLATFORM_TOOL_NAMES

    def tool_names(self) -> frozenset[str]:
        return self._names

    # ----- table helpers -----------------------------------------------------------

    def _table_names(self) -> list[str]:
        return list(self._store.records)

    def _resolve_table(self, name: str | None) -> str | None:
        if not name:
            return None
        want = re.sub(r"[^a-z0-9]+", "", str(name).lower())
        for actual in self._store.records:
            if re.sub(r"[^a-z0-9]+", "", actual.lower()) == want:
                return actual
        return None

    # ----- schemas -----------------------------------------------------------------

    def schemas(self) -> list[dict[str, Any]]:
        tables = ", ".join(self._table_names()) or "(none seeded yet)"
        return [
            {
                "name": SQL_QUERY,
                "description": (
                    "Run a read-only SQL SELECT against the simulated database. Tables are the "
                    f"process entities: {tables}. Supports SELECT <cols|*>, FROM <table>, optional "
                    "WHERE <field op value [AND ...]> (ops = != <> > < >= <= LIKE), ORDER BY, LIMIT, "
                    "and the aggregates COUNT/SUM/AVG/MIN/MAX. Example: "
                    "SELECT * FROM Order WHERE status = 'fulfilled' LIMIT 5."
                ),
                "input_schema": {
                    "type": "object",
                    "properties": {
                        "query": {"type": "string", "description": "The SQL SELECT statement to run."}
                    },
                    "required": ["query"],
                },
            },
            {
                "name": LIST_TABLES,
                "description": (
                    "List the tables available to sql_query, with their columns and current row "
                    "counts. Call this first if you are unsure of table or column names."
                ),
                "input_schema": {"type": "object", "properties": {}, "required": []},
            },
            {
                "name": TRANSFORM_DATA,
                "description": (
                    "Transform a set of records without writing anything. Choose an operation: "
                    "'aggregate' (count/sum/avg/min/max over a field), 'group_count' (count rows per "
                    "value of group_by), 'sort' (by field, optional descending), 'distinct' (unique "
                    "values of a field), 'select' (keep only the named fields), or 'filter' (keep rows "
                    "matching where). Provide a source_table to pull rows from the database, or pass "
                    "records inline."
                ),
                "input_schema": {
                    "type": "object",
                    "properties": {
                        "operation": {"type": "string", "description": f"One of: {', '.join(_TRANSFORM_OPS)}."},
                        "source_table": {"type": "string", "description": "Table to read rows from (optional if records given)."},
                        "records": {"type": "array", "description": "Inline rows to transform (optional if source_table given)."},
                        "field": {"type": "string", "description": "Field for aggregate/sort/distinct."},
                        "aggregate": {"type": "string", "description": f"For 'aggregate': one of {', '.join(_AGGREGATES)}."},
                        "group_by": {"type": "string", "description": "Field to group by for 'group_count'."},
                        "fields": {"type": "array", "description": "Fields to keep for 'select'."},
                        "where": {"type": "object", "description": "Equality filter for 'filter'."},
                        "descending": {"type": "boolean", "description": "Sort descending (for 'sort')."},
                    },
                    "required": ["operation"],
                },
            },
            {
                "name": CREATE_TICKET,
                "description": (
                    "Open a workflow ticket in the simulated tracker (Jira-style) to hand off, "
                    "escalate, or record follow-up work. Returns an auto-assigned key (e.g. OPS-1) "
                    "and a starting status of 'To Do'."
                ),
                "input_schema": {
                    "type": "object",
                    "properties": {
                        "summary": {"type": "string", "description": "Short title of the ticket."},
                        "description": {"type": "string", "description": "Details / context."},
                        "issue_type": {"type": "string", "description": "Task, Bug, Incident, etc. (default Task)."},
                        "priority": {"type": "string", "description": "Low, Medium, High, Urgent (default Medium)."},
                        "assignee": {"type": "string", "description": "Who the ticket is assigned to (optional)."},
                    },
                    "required": ["summary"],
                },
            },
            {
                "name": UPDATE_TICKET,
                "description": (
                    "Update a workflow ticket created earlier in this run: transition its status "
                    f"({', '.join(_TICKET_STATUSES)}), reassign it, or add a comment. Identify it by key."
                ),
                "input_schema": {
                    "type": "object",
                    "properties": {
                        "ticket_key": {"type": "string", "description": "The ticket key, e.g. OPS-1."},
                        "status": {"type": "string", "description": f"New status: {', '.join(_TICKET_STATUSES)}."},
                        "assignee": {"type": "string", "description": "Reassign to this person (optional)."},
                        "comment": {"type": "string", "description": "A comment to append (optional)."},
                    },
                    "required": ["ticket_key"],
                },
            },
        ]

    # ----- catalog (for the UI environment preview) --------------------------------

    def describe(self) -> list[tuple[str, str, str]]:
        """Return ``(name, category, behavior)`` for each platform tool, for the UI."""
        tables = ", ".join(self._table_names()) or "the database"
        return [
            (SQL_QUERY, "Database (SQL)",
             f"Runs a read-only SQL SELECT over the simulated tables ({tables}); "
             "supports WHERE/ORDER BY/LIMIT and COUNT/SUM/AVG/MIN/MAX."),
            (LIST_TABLES, "Database (SQL)",
             "Lists tables, their columns, and row counts so the agent can discover the schema."),
            (TRANSFORM_DATA, "Data transformation",
             "Aggregates, groups, sorts, de-duplicates, projects, or filters records "
             "(from a table or inline) without writing back."),
            (CREATE_TICKET, "Workflow automation",
             "Opens a Jira-style workflow ticket with an auto-assigned key (OPS-n), starting at 'To Do'."),
            (UPDATE_TICKET, "Workflow automation",
             "Transitions a ticket's status, reassigns it, or appends a comment."),
        ]

    # ----- dispatch ----------------------------------------------------------------

    def dispatch(self, name: str, args: dict[str, Any]) -> ToolOutcome:
        if name == SQL_QUERY:
            return self._sql_query(args)
        if name == LIST_TABLES:
            return self._list_tables()
        if name == TRANSFORM_DATA:
            return self._transform(args)
        if name == CREATE_TICKET:
            return self._create_ticket(args)
        if name == UPDATE_TICKET:
            return self._update_ticket(args)
        return ToolOutcome({"error": f"unknown platform tool '{name}'"}, is_error=True)

    # ----- SQL ---------------------------------------------------------------------

    def _list_tables(self) -> ToolOutcome:
        tables = []
        for e in self._pd.entities:
            rows = self._store.records.get(e.name, [])
            cols = list(e.fields) or (list(rows[0].keys()) if rows else [])
            tables.append({"table": e.name, "columns": cols, "row_count": len(rows),
                           "key_field": e.key_field})
        return ToolOutcome({"tables": tables, "status": "ok",
                            "note": f"{len(tables)} table(s) available"})

    def _sql_query(self, args: dict[str, Any]) -> ToolOutcome:
        query = (args.get("query") or "").strip()
        if not query:
            return ToolOutcome({"error": "query is required"}, is_error=True)
        m = _SELECT_RE.match(query)
        if not m:
            return ToolOutcome(
                {"error": "could not parse SQL; only single-table SELECT statements are supported",
                 "query": query}, is_error=True)

        table = self._resolve_table(m.group("table"))
        if table is None:
            return ToolOutcome(
                {"error": f"unknown table '{m.group('table').strip()}'",
                 "available_tables": self._table_names()}, is_error=True)

        rows = self._store.query(table)

        # WHERE
        where = (m.group("where") or "").strip()
        if where:
            try:
                rows = [r for r in rows if self._row_matches(r, where)]
            except ValueError as exc:
                return ToolOutcome({"error": str(exc), "query": query}, is_error=True)

        # ORDER BY
        order = m.group("order")
        if order:
            desc = (m.group("dir") or "").lower() == "desc"
            rows = sorted(rows, key=lambda r: _sort_key(r.get(order)), reverse=desc)

        # Aggregate vs projection
        cols_raw = m.group("cols").strip()
        agg = _AGG_RE.match(cols_raw)
        if agg:
            fn, arg = agg.group("fn").lower(), agg.group("arg")
            values = ([1] * len(rows)) if arg == "*" else [r.get(arg) for r in rows]
            value = _agg(fn, values)
            label = f"{fn}({arg})"
            return ToolOutcome({"result": [{label: value}], "row_count": 1,
                                "table": table, "query": query})

        # LIMIT
        limit = m.group("limit")
        if limit is not None:
            rows = rows[: int(limit)]

        if cols_raw != "*":
            wanted = [c.strip() for c in cols_raw.split(",") if c.strip()]
            rows = [{c: r.get(c) for c in wanted} for r in rows]

        return ToolOutcome({"result": rows, "row_count": len(rows), "table": table,
                            "query": query,
                            **({"note": "no rows matched"} if not rows else {})})

    def _row_matches(self, row: dict[str, Any], where: str) -> bool:
        for clause in _AND_RE.split(where):
            cm = _COND_RE.match(clause.strip())
            if not cm:
                raise ValueError(f"could not parse WHERE clause: '{clause.strip()}'")
            field, op, raw = cm.group("field"), cm.group("op").lower(), cm.group("val")
            expected = _coerce_value(raw)
            if op == "like":
                expected = str(expected).replace("%", "")
            result = _compare(row.get(field), _SQL_OP[op], expected)
            if not result:
                return False
        return True

    # ----- transform ---------------------------------------------------------------

    def _source_rows(self, args: dict[str, Any]) -> tuple[list[dict[str, Any]] | None, ToolOutcome | None]:
        if args.get("source_table"):
            table = self._resolve_table(args["source_table"])
            if table is None:
                return None, ToolOutcome(
                    {"error": f"unknown table '{args['source_table']}'",
                     "available_tables": self._table_names()}, is_error=True)
            return self._store.query(table), None
        records = args.get("records")
        if isinstance(records, list):
            return [dict(r) for r in records if isinstance(r, dict)], None
        return None, ToolOutcome(
            {"error": "provide either source_table or an inline records array"}, is_error=True)

    def _transform(self, args: dict[str, Any]) -> ToolOutcome:
        op = (args.get("operation") or "").strip().lower()
        if op not in _TRANSFORM_OPS:
            return ToolOutcome(
                {"error": f"unknown operation '{op}'", "supported": list(_TRANSFORM_OPS)},
                is_error=True)

        rows, err = self._source_rows(args)
        if err is not None:
            return err

        if op == "aggregate":
            fn = (args.get("aggregate") or "count").strip().lower()
            if fn not in _AGGREGATES:
                return ToolOutcome({"error": f"unknown aggregate '{fn}'",
                                    "supported": list(_AGGREGATES)}, is_error=True)
            field = args.get("field")
            values = ([1] * len(rows)) if fn == "count" or not field else [r.get(field) for r in rows]
            value = _agg(fn, values)
            return ToolOutcome({"status": "ok", "operation": "aggregate", "result": value,
                                "note": f"{fn}({field or '*'}) = {value} over {len(rows)} row(s)"})

        if op == "group_count":
            key = args.get("group_by") or args.get("field")
            if not key:
                return ToolOutcome({"error": "group_by is required for group_count"}, is_error=True)
            counts: dict[str, int] = {}
            for r in rows:
                counts[str(r.get(key))] = counts.get(str(r.get(key)), 0) + 1
            groups = [{key: k, "count": v} for k, v in counts.items()]
            return ToolOutcome({"result": groups, "operation": "group_count", "row_count": len(groups)})

        if op == "sort":
            field = args.get("field")
            if not field:
                return ToolOutcome({"error": "field is required for sort"}, is_error=True)
            out = sorted(rows, key=lambda r: _sort_key(r.get(field)),
                         reverse=bool(args.get("descending")))
            return ToolOutcome({"result": out, "operation": "sort", "row_count": len(out)})

        if op == "distinct":
            field = args.get("field")
            if not field:
                return ToolOutcome({"error": "field is required for distinct"}, is_error=True)
            seen: list[Any] = []
            for r in rows:
                if r.get(field) not in seen:
                    seen.append(r.get(field))
            return ToolOutcome({"result": seen, "operation": "distinct", "row_count": len(seen)})

        if op == "select":
            fields = args.get("fields") or ([args["field"]] if args.get("field") else None)
            if not fields:
                return ToolOutcome({"error": "fields is required for select"}, is_error=True)
            out = [{f: r.get(f) for f in fields} for r in rows]
            return ToolOutcome({"result": out, "operation": "select", "row_count": len(out)})

        # filter
        where = args.get("where") or {}
        out = [r for r in rows if all(
            _compare(r.get(k), "eq", v) for k, v in where.items())]
        return ToolOutcome({"result": out, "operation": "filter", "row_count": len(out)})

    # ----- workflow tickets --------------------------------------------------------

    def _create_ticket(self, args: dict[str, Any]) -> ToolOutcome:
        summary = (args.get("summary") or "").strip()
        if not summary:
            return ToolOutcome({"error": "summary is required to open a ticket"}, is_error=True)
        self._ticket_seq += 1
        ticket = {
            "ticket_key": f"OPS-{self._ticket_seq}",
            "summary": summary,
            "description": args.get("description", ""),
            "issue_type": args.get("issue_type") or "Task",
            "priority": args.get("priority") or "Medium",
            "assignee": args.get("assignee") or "unassigned",
            "status": "To Do",
            "comments": [],
        }
        self._tickets.append(ticket)
        return ToolOutcome({"status": "created", "entity": "ticket",
                            "ticket_key": ticket["ticket_key"], "record": dict(ticket)})

    def _update_ticket(self, args: dict[str, Any]) -> ToolOutcome:
        key = (args.get("ticket_key") or "").strip()
        ticket = next((t for t in self._tickets if t["ticket_key"].lower() == key.lower()), None)
        if ticket is None:
            return ToolOutcome(
                {"error": f"no ticket with key '{key}' in this run",
                 "open_tickets": [t["ticket_key"] for t in self._tickets]}, is_error=True)
        changes: dict[str, Any] = {}
        status = args.get("status")
        if status:
            match = next((s for s in _TICKET_STATUSES if s.lower() == str(status).strip().lower()), None)
            if match is None:
                return ToolOutcome({"error": f"invalid status '{status}'",
                                    "valid_statuses": list(_TICKET_STATUSES)}, is_error=True)
            ticket["status"] = match
            changes["status"] = match
        if args.get("assignee"):
            ticket["assignee"] = args["assignee"]
            changes["assignee"] = args["assignee"]
        if args.get("comment"):
            ticket["comments"].append(args["comment"])
            changes["comment_added"] = True
        if not changes:
            return ToolOutcome({"error": "provide status, assignee, and/or comment to update"},
                               is_error=True)
        return ToolOutcome({"status": "updated", "entity": "ticket", "matched": 1,
                            "ticket_key": ticket["ticket_key"], "changes": changes,
                            "record": dict(ticket)})


def _sort_key(v: Any) -> tuple[int, Any]:
    """Sort key that keeps numbers, strings, and None mutually comparable."""
    n = _to_number(v)
    if n is not None:
        return (0, n)
    if v is None:
        return (2, "")
    return (1, str(v).lower())
