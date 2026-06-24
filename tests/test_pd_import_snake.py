"""Offline tests for the snake_case process_definition + global_catalog adapter.

These exercise `import_pd_files` on the real product export shape (snake_case keys, tools
reached transitively through skills, entities/tools defined in a separate global catalog)
without any LLM client or network.
"""

from __future__ import annotations

from sim_harness.pd_map_import import import_pd_files, process_definition_snake_to_pd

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
            "input_schema": {"properties": {"username": {"type": "string"}}, "required": ["username"]},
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
    return import_pd_files([DEFINITION, MAP, CATALOG])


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

    assert by_name["ManageSupportTicket"].operation == "update"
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


def test_restrict_offers_only_file_defined_tools():
    from sim_harness.mock_env import EntityStore, MockToolRegistry

    pd = _pd()
    defined = {t.name for t in pd.tools}

    restricted = MockToolRegistry(pd, EntityStore(pd), restrict_to_defined_tools=True)
    offered = {t["name"] for t in restricted.anthropic_tools()}
    assert offered == defined  # no get_decision_options / sql_query / create_workflow_ticket / …
    for builtin in ("get_decision_options", "sql_query", "create_workflow_ticket"):
        assert builtin not in offered

    # Default (unrestricted) still injects the built-in control + platform tools.
    unrestricted = MockToolRegistry(pd, EntityStore(pd))
    offered_all = {t["name"] for t in unrestricted.anthropic_tools()}
    assert defined < offered_all
    assert {"get_decision_options", "sql_query", "create_workflow_ticket"} <= offered_all


def test_restricted_agent_context_omits_builtins():
    from sim_harness.prompts import build_agent_context

    pd = _pd()
    restricted = build_agent_context(pd, include_builtin_tools=False)
    assert "PLATFORM TOOLS" not in restricted
    assert "get_decision_options" not in restricted
    full = build_agent_context(pd, include_builtin_tools=True)
    assert "PLATFORM TOOLS" in full


def test_action_tool_returns_schema_shaped_success():
    from sim_harness.mock_env import EntityStore, MockToolRegistry

    pd = _pd()
    reg = MockToolRegistry(pd, EntityStore(pd), restrict_to_defined_tools=True)
    # AuthenticateUser has no real CRUD entity -> deterministic success shaped like its
    # output_schema, NOT a calculator result or an empty lookup.
    out = reg.dispatch("AuthenticateUser", {"username": "agent.rossi", "password": "x"})
    assert out.is_error is False
    assert out.content.get("authenticated") is True
    assert "result" not in out.content  # not the calc.formula backend

    # A genuine data read against an empty store still honestly returns nothing.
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
