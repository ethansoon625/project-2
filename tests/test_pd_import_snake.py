"""Offline tests for the snake_case process_definition + global_catalog adapter.

These exercise `import_pd_files` on the real product export shape (snake_case keys, tools
reached transitively through skills, entities/tools defined in a separate global catalog)
without any LLM client or network.
"""

from __future__ import annotations

import pytest

from sim_harness.pd_map_import import (
    enrich_with_map_snake,
    import_pd_files,
    process_definition_snake_to_pd,
)

CATALOG = {
    "id": "cat-1",
    "name": "Global Catalog",
    "tool_definitions": [
        {
            "id": "tooldef-search_merchant",
            "name": "SearchMerchant",
            "description": "Look up a merchant account.",
            "associated_applications": ["Mercury Portal"],
            "implementation_hint": "Query the merchant portal.",
            "input_schema": {
                "properties": {
                    "merchant_id": {"type": "string"},
                    "fiscal_code": {"type": "string", "description": "VAT code"},
                },
                "required": ["merchant_id"],
            },
            "output_schema": {"properties": {"merchant_id": {"type": "string"}, "status": {"type": "string"}}},
            "expected_side_effects": ["Logs a lookup"],
        },
        {
            "id": "tooldef-manage_support_ticket",
            "name": "ManageSupportTicket",
            "description": "Create/update a support ticket.",
            "input_schema": {"properties": {"ticket_id": {"type": "string"}, "status": {"type": "string"}}},
            "output_schema": {"properties": {"ticket_id": {"type": "string"}}},
        },
        {
            "id": "tooldef-authenticate_user",
            "name": "AuthenticateUser",
            "description": "Authenticate into a system.",
            "input_schema": {"properties": {"username": {"type": "string"},
                                            "password": {"type": "string"}},
                             "required": ["username", "password"]},
            "output_schema": {"properties": {"authenticated": {"type": "boolean"}}},
        },
    ],
    "entity_definitions": [
        {
            "id": "ent_merchant_000",
            "name": "MerchantAccount",
            "description": "A merchant.",
            "schema": {
                "merchant_id": {"is_identifier": True, "type": "string", "description": "id"},
                "status": {"is_identifier": False, "type": "string", "description": "state"},
            },
        },
        {
            "id": "ent_ticket_001",
            "name": "SupportTicket",
            "description": "A ticket.",
            "schema": {"ticket_id": {"is_identifier": True, "type": "string", "description": "id"}},
        },
        {
            "id": "ent_unused_002",
            "name": "OrderForm",
            "description": "Not referenced by any step or tool.",
            "schema": {"order_id": {"is_identifier": True, "type": "string"}},
        },
    ],
    "skill_definitions": [
        {
            "id": "skilldef-lookup",
            "name": "MerchantLookup",
            "description": "Find merchants.",
            "invoked_tool_ids": ["tooldef-search_merchant"],
            "business_rules": ["Verify across portals."],
            "edge_case_handling": ["Fall back to fiscal code."],
        },
        {
            "id": "skilldef-ticketing",
            "name": "HandleTicket",
            "description": "Manage tickets.",
            "invoked_tool_ids": ["tooldef-manage_support_ticket"],
        },
    ],
}

DEFINITION = {
    "process_id": "proc-1",
    "name": "Test Process",
    "description": "A small process.",
    "workflow_steps": [
        {
            "step_id": "wf_start",
            "name": "Start",
            "description": "Authenticate and begin.",
            "actor_role": "Human Agent",
            "node_type": "NODE_START",
            "applications": ["Gmail"],
            "input_entity_ids": [],
            "output_entity_ids": [],
            "skill_definition_ids": [],
            "tool_definition_ids": ["tooldef-authenticate_user"],
        },
        {
            "step_id": "wf_lookup",
            "name": "Merchant Lookup",
            "description": "Look up the merchant.",
            "actor_role": "Human Agent",
            "node_type": "NODE_STEP",
            "input_entity_ids": ["ent_merchant_000"],
            "output_entity_ids": [],
            "skill_definition_ids": ["skilldef-lookup"],
            "tool_definition_ids": [],
        },
        {
            "step_id": "wf_decide",
            "name": "Decide Action",
            "description": "Choose what to do.",
            "actor_role": "Human Agent",
            "node_type": "NODE_DECISION",
            "input_entity_ids": [],
            "output_entity_ids": ["ent_ticket_001"],
            "skill_definition_ids": ["skilldef-ticketing"],
            "tool_definition_ids": [],
        },
        {
            "step_id": "wf_end",
            "name": "End",
            "description": "Done.",
            "actor_role": "Human Agent",
            "node_type": "NODE_END",
            "input_entity_ids": [],
            "output_entity_ids": [],
            "skill_definition_ids": [],
            "tool_definition_ids": [],
        },
    ],
    "workflow_transitions": [
        {"from_step_id": "wf_start", "to_step_id": "wf_lookup", "edge_type": "EDGE_SEQUENCE", "label": ""},
        {"from_step_id": "wf_lookup", "to_step_id": "wf_decide", "edge_type": "EDGE_SEQUENCE", "label": ""},
        {"from_step_id": "wf_decide", "to_step_id": "wf_end", "edge_type": "EDGE_BRANCH", "label": "RESOLVE_NOW"},
        {"from_step_id": "wf_decide", "to_step_id": "wf_lookup", "edge_type": "EDGE_BRANCH", "label": "RE_AUDIT"},
    ],
}

MAP = {
    "map_id": "map-1",
    "process_id": "proc-1",
    "workflow_nodes": [
        {
            "step_id": "wf_lookup",
            "node_type": "NODE_STEP",
            "visit_count": "5",
            "instance_count": "4",
            "avg_duration_ms": 12000.0,
            "top_causes": [{"summary": "Manual data entry"}],
        }
    ],
    "analysis": {"highlights": ["80% resolved cleanly."], "bottlenecks": ["App switching cost time."]},
}


def _pd():
    pd = process_definition_snake_to_pd(DEFINITION, CATALOG)
    return enrich_with_map_snake(pd, MAP)


def test_import_files_builds_from_definition_and_map():
    """The file-import API builds the full workflow PD from a process_definition (+ map),
    pulling tools/entities from the catalog passed explicitly."""
    pd = import_pd_files([DEFINITION, MAP], catalog=CATALOG)
    assert pd.name == "Test Process"
    assert {s.id for s in pd.steps} == {"step_wf_start", "step_wf_lookup", "step_wf_decide", "step_wf_end"}
    assert {t.name for t in pd.tools} == {"AuthenticateUser", "SearchMerchant", "ManageSupportTicket"}
    # The map's mined stats are layered onto the matching step.
    lookup = next(s for s in pd.steps if s.id == "step_wf_lookup")
    assert "Mined:" in lookup.description


def test_import_files_uploaded_catalog_defines_tools():
    """The global_catalog uploaded alongside the definition is the tool source (not bundled)."""
    pd = import_pd_files([DEFINITION, MAP, CATALOG])
    assert {t.name for t in pd.tools} == {"AuthenticateUser", "SearchMerchant", "ManageSupportTicket"}


def test_import_files_catalog_only_still_builds_tools_process():
    """An uploaded catalog with no process_definition still yields a tools+entities PD."""
    pd = import_pd_files([CATALOG])
    assert {t.name for t in pd.tools} and pd.steps == []


def test_import_files_requires_a_definition_or_catalog():
    """With neither a process_definition nor an uploaded catalog among the files, raise."""
    with pytest.raises(ValueError):
        import_pd_files([MAP])  # a map alone can't generate a process


def test_import_files_definition_without_catalog_raises():
    """A definition with no catalog (uploaded or explicit) raises — the tool set is required
    session input, no longer bundled with the harness."""
    with pytest.raises(ValueError, match="global_catalog"):
        import_pd_files([DEFINITION, MAP])


def test_builds_valid_pd_from_three_files():
    pd = _pd()
    assert pd.name == "Test Process"
    assert {s.id for s in pd.steps} == {"step_wf_start", "step_wf_lookup", "step_wf_decide", "step_wf_end"}
    # No referential violations and no unreachable/structural warnings beyond expectation.
    assert pd.warnings() == []


def test_tools_pulled_from_catalog_with_crud_binding():
    pd = _pd()
    by_name = {t.name: t for t in pd.tools}
    # Only tools the process references (via direct ids + skills) are included.
    assert set(by_name) == {"AuthenticateUser", "SearchMerchant", "ManageSupportTicket"}

    search = by_name["SearchMerchant"]
    assert search.operation == "lookup"
    assert search.entity == "MerchantAccount"
    assert {p.name for p in search.parameters} == {"merchant_id", "fiscal_code"}
    assert next(p for p in search.parameters if p.name == "merchant_id").required is True
    assert next(p for p in search.parameters if p.name == "fiscal_code").required is False

    # "ManageSupportTicket" is a create-or-update tool (verb "manage", described
    # "Create/update a support ticket") -> upsert: it opens the ticket if none exists yet,
    # and updates it thereafter, so a happy-path "open a ticket" call doesn't error.
    assert by_name["ManageSupportTicket"].operation == "upsert"
    assert by_name["ManageSupportTicket"].entity == "SupportTicket"
    # Action tools (authenticate) are not record CRUD: no operation/entity, and they carry
    # output fields so the mock env returns a schema-shaped success instead of a calculator.
    auth = by_name["AuthenticateUser"]
    assert auth.operation is None
    assert auth.entity is None
    assert auth.returns_fields == {"authenticated": "boolean"}


def test_entities_only_referenced_with_key_field():
    pd = _pd()
    names = {e.name for e in pd.entities}
    # MerchantAccount (step input + tool binding) and SupportTicket (step output + tool binding)
    # are referenced; OrderForm is not, so it is excluded.
    assert names == {"MerchantAccount", "SupportTicket"}
    merchant = next(e for e in pd.entities if e.name == "MerchantAccount")
    assert merchant.key_field == "merchant_id"
    assert set(merchant.fields) == {"merchant_id", "status"}


def test_step_tools_resolved_through_skills():
    pd = _pd()
    by_id = {s.id: s for s in pd.steps}
    # tool_definition_ids on the start step resolves directly.
    assert by_id["step_wf_start"].tools == ["AuthenticateUser"]
    # skill_definition_ids -> the skill's invoked_tool_ids.
    assert by_id["step_wf_lookup"].tools == ["SearchMerchant"]
    assert by_id["step_wf_lookup"].skills == ["MerchantLookup"]


def test_decision_and_branches():
    pd = _pd()
    assert len(pd.decisions) == 1
    dec = pd.decisions[0]
    assert dec.id == "dec_wf_decide"
    outcomes = {b.outcome: b.next_step_id for b in dec.branches}
    assert outcomes == {"Resolve Now": "step_wf_end", "Re Audit": "step_wf_lookup"}
    assert next(s for s in pd.steps if s.id == "step_wf_decide").decision_id == "dec_wf_decide"


def test_map_enrichment_folds_stats():
    pd = _pd()
    lookup = next(s for s in pd.steps if s.id == "step_wf_lookup")
    assert "Mined:" in lookup.description
    assert "Manual data entry" in lookup.description
    assert "Mined insights:" in pd.description
    assert "resolved cleanly" in pd.description


def test_agent_offered_only_business_tools_control_tools_manual_only():
    from sim_harness.mock_env import EntityStore, MockToolRegistry

    pd = _pd()
    defined = {t.name for t in pd.tools}
    reg = MockToolRegistry(pd, EntityStore(pd))

    # The agent is offered only the process's own tools — no built-in control tools.
    agent_tools = {t["name"] for t in reg.anthropic_tools()}
    assert agent_tools == defined
    for builtin in ("get_decision_options", "evaluate_condition", "check_permission"):
        assert builtin not in agent_tools

    # The manual/debug sandbox table DOES still include the control tools.
    table = {t["name"] for t in reg.tool_schemas()}
    assert {"get_decision_options", "evaluate_condition", "check_permission"} <= table


def test_agent_is_offered_individual_tool_functions():
    """The agent sees each business tool as its own first-class function (no wrapper)."""
    from sim_harness.mock_env import EntityStore, MockToolRegistry

    pd = _pd()
    reg = MockToolRegistry(pd, EntityStore(pd))

    offered = reg.anthropic_tools()
    names = {t["name"] for t in offered}
    assert "SearchMerchant" in names
    assert "get_decision_options" not in names  # control tools are not offered to the agent
    # Each offered tool is a first-class function with its own input_schema.
    sm = next(t for t in offered if t["name"] == "SearchMerchant")
    assert sm["input_schema"]["type"] == "object"
    # Dispatch runs the real tool directly by name.
    out = reg.dispatch("SearchMerchant", {"merchant_id": "M-1"})
    assert out.is_error is False


def test_upsert_tool_opens_then_updates_without_error():
    """A create-or-update ("manage") tool must OPEN a record against the empty store rather
    than erroring "no record matched to update" — the happy-path ticket-open bug. A later
    call with the same key then updates that record in place."""
    from sim_harness.mock_env import EntityStore, MockToolRegistry

    pd = _pd()
    store = EntityStore(pd)
    reg = MockToolRegistry(pd, store)

    # First call: no SupportTicket exists yet -> upsert opens one (minting the key), no error.
    opened = reg.dispatch("ManageSupportTicket", {"status": "open"})
    assert opened.is_error is False
    new_id = opened.content["ticket_id"]
    assert new_id  # a key was minted
    # The response honors the tool's DECLARED output (`ticket_id` only) rather than echoing the
    # input back, so `status` is not in it — but the write itself landed:
    assert opened.content == {"ticket_id": new_id}
    assert store.query("SupportTicket", {"ticket_id": new_id})[0]["status"] == "open"

    # Second call keyed to that ticket: updates it in place, returns the declared output.
    updated = reg.dispatch("ManageSupportTicket", {"ticket_id": new_id, "status": "resolved"})
    assert updated.is_error is False
    assert updated.content["ticket_id"] == new_id
    rows = store.query("SupportTicket", {"ticket_id": new_id})
    assert len(rows) == 1 and rows[0]["status"] == "resolved"


def test_upsert_description_heuristic_needs_contiguous_phrase():
    """The description-based upsert signal requires an explicit "create/update" phrase, so a
    description that merely mentions both words far apart is NOT misread as upsert."""
    from sim_harness.pd_map_import import infer_operation

    # Name has no create/update/manage verb, so only the description can decide.
    assert infer_operation("HandleSupportTicket", "Create/update a support ticket.") == "upsert"
    assert infer_operation("HandleSupportTicket", "Create or update a ticket.") == "upsert"
    # The misfire case: both words present, but no contiguous create/update phrase.
    assert infer_operation(
        "HandleSupportTicket", "Do not create new tickets, only update existing ones."
    ) != "upsert"


def test_upsert_with_nonexistent_key_errors_and_does_not_create():
    """Targeting a record by a key that doesn't exist is a real agent error — upsert must
    report it, not silently insert a new record under the bogus key."""
    from sim_harness.mock_env import EntityStore, MockToolRegistry

    pd = _pd()
    store = EntityStore(pd)
    reg = MockToolRegistry(pd, store)

    before = len(store.query("SupportTicket", {}))
    out = reg.dispatch("ManageSupportTicket", {"ticket_id": "TICKET-DOES-NOT-EXIST", "status": "x"})
    assert out.is_error is True
    assert "TICKET-DOES-NOT-EXIST" in str(out.content)
    # No record was inserted under the bogus key.
    assert len(store.query("SupportTicket", {})) == before
    assert store.query("SupportTicket", {"ticket_id": "TICKET-DOES-NOT-EXIST"}) == []


def test_agent_context_has_no_control_tool_or_wrapper_wording():
    from sim_harness.prompts import build_agent_context

    pd = _pd()
    ctx = build_agent_context(pd)
    # The context is a plain brief — no control-tool advertising, no single-function wrapper.
    assert "CONTROL TOOLS" not in ctx
    assert "get_decision_options" not in ctx
    assert "tool_call" not in ctx


def test_agent_system_prompt_describes_the_real_tool_environment():
    """The prompt the agent actually receives must not promise mechanics that don't exist.

    Each tool is its own function (``MockToolRegistry.anthropic_tools``), the control tools are
    never offered to the agent, and ``record_dispatch`` returns tool content unchanged — so a
    ``_trace_nonce`` the agent is told to quote would never be there to quote.
    """
    from sim_harness.prompts import AGENT_SYSTEM_PROMPT

    assert "tool_call" not in AGENT_SYSTEM_PROMPT       # no single-function wrapper
    assert "_trace_nonce" not in AGENT_SYSTEM_PROMPT    # nonce stays in the log, not the result
    for builtin in ("get_decision_options", "evaluate_condition", "check_permission"):
        assert builtin not in AGENT_SYSTEM_PROMPT


def test_action_tool_returns_schema_shaped_success():
    from sim_harness.mock_env import EntityStore, MockToolRegistry

    pd = _pd()
    reg = MockToolRegistry(pd, EntityStore(pd))
    good_user = reg._secret_for("username")
    good_pass = reg._secret_for("password")

    # A validation tool authenticates only when EVERY auth input matches the run's values.
    # Wrong password fails.
    wrong_pw = reg.dispatch("AuthenticateUser", {"username": good_user, "password": "nope"})
    assert wrong_pw.is_error is False and wrong_pw.content.get("authenticated") is False
    assert "result" not in wrong_pw.content  # not the calc.formula backend
    # Wrong username fails even with the right password (no false positive on identity).
    wrong_user = reg.dispatch("AuthenticateUser", {"username": "agent.rossi", "password": good_pass})
    assert wrong_user.content.get("authenticated") is False

    # Correct username AND password authenticates.
    ok = reg.dispatch("AuthenticateUser", {"username": good_user, "password": good_pass})
    assert ok.content.get("authenticated") is True

    # A genuine data read against an empty store still honestly returns nothing. This
    # SearchMerchant declares two scalar output fields (not a single collection), so the
    # generic `result` envelope is retained.
    miss = reg.dispatch("SearchMerchant", {"merchant_id": "X"})
    assert miss.content.get("result") == []


def test_works_without_catalog():
    # A lone process_definition still imports (steps only, no tools/entities).
    pd = process_definition_snake_to_pd(DEFINITION, {})
    assert len(pd.steps) == 4
    # Only the direct tool_definition_id can't resolve without a catalog -> no tools.
    assert pd.tools == []
    assert pd.entities == []
    assert pd.warnings() == []


def test_catalog_to_pd_builds_tools_and_entities_without_a_definition():
    """A global_catalog alone yields a PD with all its tools + entities and no steps —
    enough to drive a tool-use loop or the app's catalog-only preview path."""
    from sim_harness.mock_env import EntityStore, MockToolRegistry
    from sim_harness.pd_map_import import catalog_to_pd

    pd = catalog_to_pd(CATALOG)
    assert pd.name == "Global Catalog"
    assert {t.name for t in pd.tools} == {"SearchMerchant", "ManageSupportTicket", "AuthenticateUser"}
    assert {e.name for e in pd.entities} == {"MerchantAccount", "SupportTicket", "OrderForm"}
    assert pd.steps == []  # no workflow graph comes from a catalog alone

    # The PD drives a working registry: catalog tools + the built-in control tools.
    offered = {t["name"] for t in MockToolRegistry(pd, EntityStore(pd)).tool_schemas()}
    assert {"SearchMerchant", "get_decision_options", "check_permission"} <= offered
