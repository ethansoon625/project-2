"""Tests for the baked-in catalog fixtures (seed data + bespoke tool handlers).

Builds the PD from the real bundled catalog and exercises the fixed tool environment:
seed applied, dynamic CRUD over seed, bespoke handlers, injected-failure precedence, the
use_catalog_fixtures toggle, range/search handlers, and a full offline end-to-end run.
"""

from __future__ import annotations

import pytest

from sim_harness.agent_runner import run_scenario
from sim_harness.catalog_fixtures import SEED_RECORDS
from sim_harness.mock_env import EntityStore, MockToolRegistry
from sim_harness.pd_map_import import catalog_to_pd, load_bundled_catalog
from sim_harness.schema import ProcessDefinition, Scenario
from tests.fakes import FakeClient, text_response, tool_response


@pytest.fixture
def pd() -> ProcessDefinition:
    return catalog_to_pd(load_bundled_catalog())


def test_seed_applied_on_import(pd: ProcessDefinition):
    """Entities import with their baked seed rows (not the old empty sample_records)."""
    store = EntityStore(pd)
    for entity, rows in SEED_RECORDS.items():
        assert len(store.query(entity)) == len(rows)
    assert store.query("MerchantAccount", {"merchant_id": "MER-1001"})


def test_scenario_initial_state_still_overrides_seed(pd: ProcessDefinition):
    """A scenario's initial_state takes precedence over the baked sample_records."""
    custom = {"merchant_id": "OVERRIDE-1", "ragione_sociale": "Custom"}
    scn = Scenario(id="scn_o", name="o", type="happy_path", goal_prompt="g",
                   initial_state={"MerchantAccount": [custom]})
    store = EntityStore(pd, scn)
    rows = store.query("MerchantAccount")
    assert rows == [custom]


def test_bespoke_handlers_return_declared_success(pd: ProcessDefinition):
    """Each of the 6 handler-backed tools returns a non-error, populated result."""
    reg = MockToolRegistry(pd, EntityStore(pd))

    auth = reg.dispatch("AuthenticateUser", {"username": "rossi", "password": "x"})
    assert auth.is_error is False and auth.content["authenticated"] is True
    assert auth.content["session_token"]

    assert reg.dispatch("RetrieveCredentials", {"system_name": "portal"}).content["credentials"]
    doc = reg.dispatch("ViewTechnicalDocumentation", {"model_name": "A80"}).content
    assert doc["document_url"] and doc["content_summary"]
    audit = reg.dispatch("AuditHardwareInventory", {"merchant_id": "MER-1001"}).content
    assert audit["count"] >= 1 and audit["terminals"]


def test_dynamic_crud_over_seed(pd: ProcessDefinition):
    """Non-handler tools run real CRUD against the seed; upsert then update hits the store."""
    store = EntityStore(pd)
    reg = MockToolRegistry(pd, store)

    merchants = reg.dispatch("SearchMerchant", {"merchant_id": "MER-1001"}).content["merchants"]
    assert merchants and merchants[0]["ragione_sociale"] == "Bar Centrale S.r.l."
    # SearchTerminal declares a single object output -> first match under that name.
    term = reg.dispatch("SearchTerminal", {"terminal_id": "TERM-500"}).content["terminal_details"]
    assert term["terminal_id"] == "TERM-500"

    # Upsert opens a new ticket (no ticket_id -> insert + minted key).
    before = len(store.query("SupportTicket"))
    opened = reg.dispatch("ManageSupportTicket", {"merchant_id": "MER-1001", "action": "open"})
    assert opened.is_error is False
    assert len(store.query("SupportTicket")) == before + 1
    # Update the seeded ticket by key -> update branch, no new row.
    updated = reg.dispatch("ManageSupportTicket", {"ticket_id": "TICKET-1", "action": "close",
                                                   "closing_motive": "resolved"})
    assert updated.is_error is False
    assert len(store.query("SupportTicket")) == before + 1


def test_injected_failure_wins_over_fixture_handler(pd: ProcessDefinition):
    """An injected fault is checked before the fixture handler, so it still takes effect."""
    scn = Scenario(id="scn_f", name="f", type="exception_path", goal_prompt="g",
                   injected_failures=[{"tool": "AuthenticateUser", "mode": "error",
                                       "message": "Auth service down."}])
    reg = MockToolRegistry(pd, EntityStore(pd, scn), scn)
    out = reg.dispatch("AuthenticateUser", {"username": "rossi", "password": "x"})
    assert out.is_error is True and out.content["error"] == "Auth service down."


def test_toggle_off_restores_generic_dispatch_but_seed_persists(pd: ProcessDefinition):
    """use_catalog_fixtures=False drops handlers (generic templating/CRUD), but seed data —
    which lives in sample_records, not the toggle — still populates the store."""
    store = EntityStore(pd)
    reg = MockToolRegistry(pd, store, use_catalog_fixtures=False)

    # AuthenticateUser now goes through _dispatch_templated (synth token, not SESSION-*).
    auth = reg.dispatch("AuthenticateUser", {"username": "rossi", "password": "x"})
    assert auth.content.get("session_token") != "SESSION-ROSSI"
    # FetchTransactionHistory falls back to exact-match CRUD on the date range -> empty.
    fetch = reg.dispatch("FetchTransactionHistory",
                         {"terminal_id": "TERM-500", "start_date": "2025-06-01", "end_date": "2025-06-30"})
    assert "transactions" not in fetch.content and fetch.content.get("result") == []
    # Seed is independent of the toggle: SearchMerchant still finds the seeded merchant.
    assert reg.dispatch("SearchMerchant", {"merchant_id": "MER-1001"}).content["merchants"]


def test_fetch_transaction_history_filters_by_date_window(pd: ProcessDefinition):
    """The handler returns only rows whose activity_timestamp falls in [start, end]."""
    reg = MockToolRegistry(pd, EntityStore(pd))
    june = reg.dispatch("FetchTransactionHistory",
                        {"terminal_id": "TERM-500", "start_date": "2025-06-01", "end_date": "2025-06-30"})
    all_time = reg.dispatch("FetchTransactionHistory", {"terminal_id": "TERM-500"})
    assert june.content["count"] == 2  # TX-1001, TX-1002 (July TX-1003 excluded)
    assert all_time.content["count"] == 3  # TERM-500 has 3 rows total
    assert all(r["terminal_id"] == "TERM-500" for r in all_time.content["transactions"])


def test_read_email_non_field_query_still_returns_messages(pd: ProcessDefinition):
    """search_query isn't a Communication field; exact-match CRUD would return nothing, but
    the handler substring-matches instead."""
    reg = MockToolRegistry(pd, EntityStore(pd))
    hit = reg.dispatch("ReadEmailCommunications", {"search_query": "terminal"})
    assert hit.content["messages"] and hit.content["count"] == 1
    # No query -> all seeded messages.
    assert reg.dispatch("ReadEmailCommunications", {}).content["count"] == 2


def test_end_to_end_happy_path_completes_with_real_data(pd: ProcessDefinition):
    """A scripted offline agent runs authenticate -> search -> fetch -> open-ticket -> done,
    and the fixed environment carries it through with no error events and a ticket written."""
    scn = Scenario(id="scn_e2e", name="support flow", type="happy_path",
                   goal_prompt="Look up merchant MER-1001, review transactions, open a ticket.")
    client = FakeClient([
        tool_response("AuthenticateUser", {"username": "rossi", "password": "x"}, id="t1"),
        tool_response("SearchMerchant", {"merchant_id": "MER-1001"}, id="t2"),
        tool_response("FetchTransactionHistory",
                      {"terminal_id": "TERM-500", "start_date": "2025-06-01", "end_date": "2025-07-31"}, id="t3"),
        tool_response("ManageSupportTicket", {"merchant_id": "MER-1001", "action": "open",
                                              "diagnostic_notes": "reviewed June-July txns"}, id="t4"),
        text_response("All steps completed; a support ticket was opened."),
    ])
    trace, store = run_scenario(pd, scn, client=client, restrict_to_defined_tools=True)

    assert trace.stop_reason == "end_turn"
    assert not any(e.kind == "tool_result" and e.is_error for e in trace.events)
    assert len(store.query("SupportTicket")) == len(SEED_RECORDS["SupportTicket"]) + 1
