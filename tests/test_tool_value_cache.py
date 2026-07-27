"""Tests for the scenario-derived per-tool VALUE cache: build, strict matching, replay."""

import json

from sim_harness.agent_runner import run_scenario
from sim_harness.schema import (
    InjectedFailure,
    ProcessDefinition,
    ProcessStep,
    Scenario,
    Tool,
    ToolCallCheck,
    ToolParam,
)
from sim_harness.tool_value_cache import (
    Hit,
    ToolValueCache,
    build_tool_value_cache,
    default_cache_dir,
    _slugify,
)
from tests.fakes import FakeClient, text_response, tool_response
from tests.test_smoke import _happy_scenario, pd  # noqa: F401


def _lookup_ok_scenario() -> Scenario:
    """Happy path: an expected lookup_order call that succeeds against the seeded Order."""
    return Scenario(
        id="scn_ok", name="Lookup ok", type="happy_path",
        goal_prompt="Look up ORD-1.",
        expected_tool_args=[ToolCallCheck(description="looked up", tool="lookup_order",
                                          args={"order_id": "ORD-1"})],
    )


def _lookup_fail_scenario() -> Scenario:
    """Exception path: lookup_order is forced to error for a specific input."""
    return Scenario(
        id="scn_fail", name="Lookup down", type="exception_path",
        goal_prompt="Look up ORD-9.",
        injected_failures=[InjectedFailure(tool="lookup_order", mode="error",
                                           message="Order service down",
                                           when_args={"order_id": "ORD-9"})],
        expected_tool_args=[ToolCallCheck(description="looked up", tool="lookup_order",
                                          args={"order_id": "ORD-9"})],
    )


def _seed_value_file(cache_dir, tool_name, *, expected=None, error_handling=None):
    """Hand-write a per-tool value file so a later ToolValueCache.load / run replays it."""
    cache_dir.mkdir(parents=True, exist_ok=True)
    (cache_dir / f"{_slugify(tool_name)}.json").write_text(
        json.dumps({"tool": tool_name, "expected": expected or [],
                    "error_handling": error_handling or []}),
        encoding="utf-8",
    )


def test_build_writes_one_file_per_exercised_tool_split_by_outcome(pd, tmp_path):
    """Mocking the scenarios writes a file only for exercised tools; a success lands under
    `expected`, an injected failure under `error_handling`."""
    out = build_tool_value_cache(pd, [_lookup_ok_scenario(), _lookup_fail_scenario()],
                                 cache_dir=tmp_path)
    assert out == tmp_path
    # Only lookup_order was exercised (issue_refund/notify/etc. never appear in the scenarios).
    files = sorted(p.name for p in tmp_path.glob("*.json"))
    assert files == ["lookup-order.json"]

    payload = json.loads((tmp_path / "lookup-order.json").read_text())
    assert payload["tool"] == "lookup_order"
    # The successful ORD-1 lookup is an expected value; its output carries the seeded order.
    assert [c["input"] for c in payload["expected"]] == [{"order_id": "ORD-1"}]
    assert payload["expected"][0]["output"]["result"][0]["order_id"] == "ORD-1"
    # The forced ORD-9 lookup is error handling; its output is a structured API error.
    assert [c["input"] for c in payload["error_handling"]] == [{"order_id": "ORD-9"}]
    assert payload["error_handling"][0]["output"]["error"]["code"]


def test_build_dedupes_identical_pairs_across_scenarios(pd, tmp_path):
    """The same (input, output) expected in two scenarios is recorded once."""
    build_tool_value_cache(pd, [_lookup_ok_scenario(), _lookup_ok_scenario()], cache_dir=tmp_path)
    payload = json.loads((tmp_path / "lookup-order.json").read_text())
    assert len(payload["expected"]) == 1


def test_referenced_tool_without_args_is_synthesized_into_expected(pd, tmp_path):
    """A tool a scenario references (via expected_tool_calls) but gives no args still gets a file,
    with an args-free synthesized call recorded under `expected`."""
    sc = Scenario(id="scn_ref", name="Ref", type="happy_path", goal_prompt="Notify.",
                  expected_tool_calls=["notify_customer"])
    build_tool_value_cache(pd, [sc], cache_dir=tmp_path)
    assert (tmp_path / "notify-customer.json").exists()
    payload = json.loads((tmp_path / "notify-customer.json").read_text())
    assert [c["input"] for c in payload["expected"]] == [{}]
    assert payload["error_handling"] == []


def _auth_pd() -> ProcessDefinition:
    """A minimal PD with a validation tool referenced by a login step."""
    return ProcessDefinition(
        name="Login flow",
        tools=[Tool(
            name="AuthenticateUser", description="Log the user in.",
            parameters=[ToolParam(name="username", type="string"),
                        ToolParam(name="password", type="string")],
            returns_fields={"authenticated": "boolean", "session_token": "string"},
        )],
        steps=[ProcessStep(id="step_login", name="Log in", description="",
                           tools=["AuthenticateUser"])],
    )


def test_step_referenced_auth_tool_synthesized_with_correct_credentials(tmp_path):
    """An auth/validation tool referenced only by an expected step is dispatched with the run's
    correct credentials, so its file shows an authenticated success (not a guess-shaped miss)."""
    sc = Scenario(id="scn_login", name="Login", type="happy_path",
                  goal_prompt="Log in.", expected_step_ids=["step_login"])
    build_tool_value_cache(_auth_pd(), [sc], cache_dir=tmp_path)
    payload = json.loads((tmp_path / "authenticateuser.json").read_text())
    assert len(payload["expected"]) == 1
    call = payload["expected"][0]
    # The synthesized input carries the correct username + password...
    assert call["input"].get("username") and call["input"].get("password")
    # ...so the output is an authenticated success with a revealed session token.
    assert call["output"]["authenticated"] is True and call["output"]["session_token"]


def test_build_wipes_stale_files(pd, tmp_path):
    """A rebuild is a pure function of the current scenarios: stale files are removed."""
    (tmp_path).mkdir(parents=True, exist_ok=True)
    (tmp_path / "ghost.json").write_text("{}", encoding="utf-8")
    build_tool_value_cache(pd, [_lookup_ok_scenario()], cache_dir=tmp_path)
    assert not (tmp_path / "ghost.json").exists()
    assert (tmp_path / "lookup-order.json").exists()


def test_match_expected_only_returns_true_for_exact_expected_input(tmp_path):
    _seed_value_file(
        tmp_path, "lookup_order",
        expected=[{"input": {"order_id": "ORD-1"}, "output": {"result": [{"order_id": "ORD-1"}]}}],
        error_handling=[{"input": {"order_id": "ORD-9"}, "output": {"error": {"code": "x"}}}],
    )
    cache = ToolValueCache.load(tmp_path)
    # Exact expected input -> the recorded output replays.
    hit = cache.match_expected("lookup_order", {"order_id": "ORD-1"})
    assert hit == Hit(output={"result": [{"order_id": "ORD-1"}]}, is_error=False)
    # Reordered keys + a harness nonce still match.
    assert cache.match_expected(
        "lookup_order", {"_trace_nonce": "ab", "order_id": "ORD-1"}) == hit
    # An error-only input is NOT an expected value -> miss.
    assert cache.match_expected("lookup_order", {"order_id": "ORD-9"}) is None
    # A different input, and an unknown tool -> miss.
    assert cache.match_expected("lookup_order", {"order_id": "ORD-404"}) is None
    assert cache.match_expected("nope", {}) is None
    # The error section is separately matchable for inspection.
    err = cache.match_error("lookup_order", {"order_id": "ORD-9"})
    assert err is not None and err.is_error and err.output["error"]["code"] == "x"


def test_missing_cache_dir_loads_empty_and_always_misses(tmp_path):
    cache = ToolValueCache.load(tmp_path / "does_not_exist")
    assert cache.match_expected("lookup_order", {"order_id": "ORD-1"}) is None


def test_run_scenario_replays_expected_value_from_cache(pd, tmp_path, monkeypatch):
    """With a pre-built cache, an exact expected input replays the cached output verbatim (a
    sentinel proves the value came from the cache, not the live mock)."""
    monkeypatch.setenv("SIM_HARNESS_CACHE_DIR", str(tmp_path))
    sentinel = {"result": [{"order_id": "ORD-1", "cached": True}]}
    _seed_value_file(default_cache_dir(), "lookup_order",
                     expected=[{"input": {"order_id": "ORD-1"}, "output": sentinel}])

    client = FakeClient([
        tool_response("lookup_order", {"order_id": "ORD-1"}, id="t1"),
        text_response("Done."),
    ])
    trace, _ = run_scenario(pd, _happy_scenario(), client=client)
    results = [e for e in trace.events if e.kind == "tool_result"]
    assert results and results[0].tool_result == sentinel and results[0].is_error is False


def test_run_scenario_skips_replay_when_scenario_injects_a_fault(pd, tmp_path, monkeypatch):
    """Replay is gated by the scenario's own faults: even with a cached success for the input,
    an injected failure on that call makes the live mock produce the error instead."""
    monkeypatch.setenv("SIM_HARNESS_CACHE_DIR", str(tmp_path))
    _seed_value_file(default_cache_dir(), "lookup_order",
                     expected=[{"input": {"order_id": "ORD-1"},
                                "output": {"result": [{"cached": True}]}}])

    sc = Scenario(
        id="scn_x", name="Faulted", type="exception_path", goal_prompt="Refund ORD-1.",
        injected_failures=[InjectedFailure(tool="lookup_order", mode="error",
                                           message="Order service down")],
    )
    client = FakeClient([
        tool_response("lookup_order", {"order_id": "ORD-1"}, id="t1"),
        text_response("Giving up."),
    ])
    trace, _ = run_scenario(pd, sc, client=client)
    result = next(e for e in trace.events if e.kind == "tool_result")
    assert result.is_error is True and "error" in result.tool_result


# --- enumeration accessors (what the UI displays and pre-fills from) -------------


def test_enumeration_accessors_read_out_the_recorded_values(tmp_path):
    """tool_names / values_for / first_expected_input expose the recorded pairs, so the UI can
    show and pre-fill exactly what the folder holds."""
    expected = [{"input": {"order_id": "ORD-1"}, "output": {"result": [{"order_id": "ORD-1"}]}}]
    error_handling = [{"input": {"order_id": "ORD-9"}, "output": {"error": {"code": "x"}}}]
    _seed_value_file(tmp_path, "lookup_order", expected=expected,
                     error_handling=error_handling)
    _seed_value_file(tmp_path, "notify_customer", expected=[{"input": {}, "output": {"ok": True}}])
    cache = ToolValueCache.load(tmp_path)

    assert cache.tool_names() == ["lookup_order", "notify_customer"]

    values = cache.values_for("lookup_order")
    assert values["expected"] == expected
    assert values["error_handling"] == error_handling
    # Mutating what was handed back must not corrupt the loaded cache.
    values["expected"].clear()
    assert cache.values_for("lookup_order")["expected"] == expected

    # The pre-fill input is the first recorded expected input, as a plain dict.
    assert cache.first_expected_input("lookup_order") == {"order_id": "ORD-1"}
    # An args-free recorded call pre-fills nothing, same as having no file at all.
    assert cache.first_expected_input("notify_customer") == {}


def test_enumeration_accessors_are_empty_for_an_unrecorded_tool(tmp_path):
    """A tool with no file has no expected values — the accessors say so without raising, so the
    UI can render 'nothing recorded yet' unconditionally."""
    cache = ToolValueCache.load(tmp_path / "does_not_exist")
    assert cache.tool_names() == []
    assert cache.values_for("lookup_order") == {"expected": [], "error_handling": []}
    assert cache.first_expected_input("lookup_order") == {}


def test_first_expected_input_skips_a_malformed_entry(tmp_path):
    """A hand-edited file whose first entry has a non-dict input falls through to the next usable
    one rather than pre-filling garbage."""
    _seed_value_file(tmp_path, "lookup_order", expected=[
        {"input": "not-a-dict", "output": {}},
        {"input": {"order_id": "ORD-2"}, "output": {"result": []}},
    ])
    cache = ToolValueCache.load(tmp_path)
    assert cache.first_expected_input("lookup_order") == {"order_id": "ORD-2"}
