"""Baked-in fixtures for the bundled ``global_catalog.json`` tools.

The catalog defines tool/entity *schemas* but ships no data and no behavior, so every
simulation would otherwise re-derive a tool environment from scratch each run (empty
lookups, date-range params that never match under exact-equality CRUD, canned templating).
This module hard-codes a fixed environment instead:

* :data:`SEED_RECORDS` — deterministic seed rows per entity, applied to
  ``Entity.sample_records`` at import (:func:`sim_harness.pd_map_import._entity_from_def`),
  so store-backed tools read real data via the normal dynamic CRUD path.
* :data:`TOOL_HANDLERS` — bespoke handlers for the tools whose behavior the generic mock
  can't express (no entity, or date-range / free-text params). Store-backed tools that work
  fine as plain CRUD (SearchMerchant, SearchTerminal, ManageSupportTicket) are intentionally
  absent here.

Import-cycle rule: this module must NOT import ``mock_env`` or ``pd_map_import`` at module
scope (both import from here). Handlers therefore return a ``(content, is_error)`` tuple that
the registry wraps in a ``ToolOutcome`` — no ``ToolOutcome`` import needed. ``EntityStore`` is
referenced only for type-checking annotations.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any, Callable

if TYPE_CHECKING:  # annotation only — never executed, so no import cycle
    from sim_harness.mock_env import EntityStore

# A handler returns the raw result payload plus whether it's an error; the registry wraps it.
HandlerResult = tuple[dict[str, Any], bool]


# --- seed data ------------------------------------------------------------------
# Foreign keys are kept consistent by hand: TransactionRecord.terminal_id and
# POSTerminal.merchant_id reference seeded POSTerminal / MerchantAccount rows, so the
# end-to-end happy path (merchant -> terminal -> transactions -> ticket) is coherent.
# POSTerminal carries a merchant_id field (not in the catalog schema) so
# AuditHardwareInventory can filter terminals by merchant; the store tolerates extra fields.
SEED_RECORDS: dict[str, list[dict[str, Any]]] = {
    "MerchantAccount": [
        {"merchant_id": "MER-1001", "ragione_sociale": "Bar Centrale S.r.l.",
         "vat_number": "IT01234567890", "service_history": "POS installed 2023-02; 1 swap 2024-05."},
        {"merchant_id": "MER-1002", "ragione_sociale": "Farmacia Rossi S.n.c.",
         "vat_number": "IT09876543210", "service_history": "POS installed 2022-11; no faults."},
    ],
    "POSTerminal": [
        {"terminal_id": "TERM-500", "merchant_id": "MER-1001", "model_name": "Nexi SmartPOS A80",
         "operational_status": "active", "serial_number": "SN-A80-0500",
         "configuration_parameters": "contactless=on; tip=off"},
        {"terminal_id": "TERM-501", "merchant_id": "MER-1001", "model_name": "Nexi Move 5000",
         "operational_status": "inactive", "serial_number": "SN-M5K-0501",
         "configuration_parameters": "contactless=on; tip=on"},
        {"terminal_id": "TERM-600", "merchant_id": "MER-1002", "model_name": "Nexi SmartPOS A80",
         "operational_status": "active", "serial_number": "SN-A80-0600",
         "configuration_parameters": "contactless=on; tip=off"},
    ],
    "TransactionRecord": [
        {"transaction_id": "TX-1001", "terminal_id": "TERM-500", "activity_timestamp": "2025-06-03",
         "closure_summary": "EOD closure OK, total EUR 842.50"},
        {"transaction_id": "TX-1002", "terminal_id": "TERM-500", "activity_timestamp": "2025-06-20",
         "closure_summary": "EOD closure OK, total EUR 1.203,00"},
        {"transaction_id": "TX-1003", "terminal_id": "TERM-500", "activity_timestamp": "2025-07-05",
         "closure_summary": "EOD closure OK, total EUR 655.00"},
        {"transaction_id": "TX-1004", "terminal_id": "TERM-600", "activity_timestamp": "2025-06-15",
         "closure_summary": "EOD closure OK, total EUR 97.20"},
    ],
    "Communication": [
        {"message_id": "MSG-1", "sender_address": "bar.centrale@example.it",
         "subject_line": "POS terminal TERM-501 not connecting"},
        {"message_id": "MSG-2", "sender_address": "noc@nexi.example",
         "subject_line": "Scheduled maintenance window notice"},
    ],
    "SupportTicket": [
        {"ticket_id": "TICKET-1", "terminal_status_audit": "TERM-501 offline",
         "closing_motive": "", "diagnostic_notes": "Awaiting on-site check."},
    ],
}


# --- bespoke handlers -----------------------------------------------------------
# Each takes (args, store) and returns (content, is_error). Only tools the generic mock
# can't serve well live here; the rest run as plain dynamic CRUD over the seed above.


def _handle_authenticate_user(args: dict[str, Any], store: "EntityStore") -> HandlerResult:
    """Canned success. (Conditional failure is available via InjectedFailure.when_args.)"""
    username = args.get("username") or "operator"
    return ({"authenticated": True, "session_token": f"SESSION-{username.upper()}",
             "error_message": ""}, False)


def _handle_retrieve_credentials(args: dict[str, Any], store: "EntityStore") -> HandlerResult:
    system = args.get("system_name") or "system"
    return ({"credentials": {"system": system, "username": "svc_account",
                             "secret": f"{str(system).upper()}-SECRET-1"}, "status": "ok"}, False)


def _handle_view_technical_documentation(args: dict[str, Any], store: "EntityStore") -> HandlerResult:
    topic = args.get("topic") or args.get("model_name") or "general"
    slug = str(topic).strip().lower().replace(" ", "-") or "general"
    return ({"document_url": f"https://docs.internal.example/{slug}",
             "content_summary": f"Reference documentation for {topic}."}, False)


def _handle_audit_hardware_inventory(args: dict[str, Any], store: "EntityStore") -> HandlerResult:
    """Terminals for a merchant, optionally narrowed by operational status.

    ``status_filter`` isn't a POSTerminal field, so exact-match CRUD would over-filter; this
    filters explicitly against ``operational_status`` instead.
    """
    merchant_id = args.get("merchant_id")
    where = {"merchant_id": merchant_id} if merchant_id else None
    rows = store.query("POSTerminal", where)
    status = args.get("status_filter")
    if status:
        rows = [r for r in rows if str(r.get("operational_status", "")).lower() == str(status).lower()]
    return ({"terminals": rows, "count": len(rows)}, False)


def _handle_fetch_transaction_history(args: dict[str, Any], store: "EntityStore") -> HandlerResult:
    """Transactions for a terminal within an inclusive ISO date window.

    ``start_date``/``end_date`` are a range, not record fields; exact-match CRUD returns
    nothing, so this filters ``activity_timestamp`` between the bounds (either bound optional).
    """
    terminal_id = args.get("terminal_id")
    where = {"terminal_id": terminal_id} if terminal_id else None
    rows = store.query("TransactionRecord", where)
    start, end = args.get("start_date"), args.get("end_date")

    def in_window(rec: dict[str, Any]) -> bool:
        ts = str(rec.get("activity_timestamp", ""))
        if start and ts < str(start):
            return False
        if end and ts > str(end):
            return False
        return True

    rows = [r for r in rows if in_window(r)]
    return ({"transactions": rows, "count": len(rows)}, False)


def _handle_read_email_communications(args: dict[str, Any], store: "EntityStore") -> HandlerResult:
    """Messages, optionally loose-substring-matched on subject/sender.

    ``search_query``/``thread_id`` aren't Communication fields, so using them as exact CRUD
    filters would always return empty; treat ``search_query`` as a substring match instead.
    """
    rows = store.query("Communication")
    query = args.get("search_query")
    if query:
        q = str(query).lower()
        rows = [r for r in rows
                if q in str(r.get("subject_line", "")).lower()
                or q in str(r.get("sender_address", "")).lower()]
    return ({"messages": rows, "count": len(rows)}, False)


TOOL_HANDLERS: dict[str, Callable[[dict[str, Any], "EntityStore"], HandlerResult]] = {
    "AuthenticateUser": _handle_authenticate_user,
    "RetrieveCredentials": _handle_retrieve_credentials,
    "ViewTechnicalDocumentation": _handle_view_technical_documentation,
    "AuditHardwareInventory": _handle_audit_hardware_inventory,
    "FetchTransactionHistory": _handle_fetch_transaction_history,
    "ReadEmailCommunications": _handle_read_email_communications,
}
