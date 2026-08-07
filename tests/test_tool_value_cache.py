"""Tests for the scenario-derived per-tool VALUE cache: build, matching, replay."""

import json
import logging

from sim_harness.agent_runner import run_scenario
from sim_harness.evaluator import evaluate
from sim_harness.mock_env import EntityStore, MockToolRegistry
from sim_harness.schema import (
    Entity,
    InjectedFailure,
    ProcessDefinition,
    ProcessStep,
    Scenario,
    SuccessCheck,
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


def test_build_writes_one_file_per_tool_split_by_outcome(pd, tmp_path):
    """Mocking the scenarios writes a file for EVERY process tool; a success lands under
    `expected`, an injected failure under `error_handling`."""
    out = build_tool_value_cache(pd, [_lookup_ok_scenario(), _lookup_fail_scenario()],
                                 cache_dir=tmp_path)
    assert out == tmp_path
    # Every process tool gets a file, not only the ones the scenarios name: an unreferenced tool
    # is still offered to the agent and still callable in the strict cache-only manual sandbox,
    # so leaving it unrecorded would silently cover just part of the toolset.
    files = sorted(p.name for p in tmp_path.glob("*.json"))
    assert files == sorted(f"{_slugify(t.name)}.json" for t in pd.tools)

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


def test_an_unexercised_tool_is_synthesized_into_expected(pd, tmp_path):
    """A tool no scenario dispatches with real arguments gets an args-free synthesized call under
    `expected`. Naming it in `expected_tool_calls` is not what triggers this — being unexercised
    is; the name only documents that a merely-named tool counts as unexercised."""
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


def test_an_unexercised_auth_tool_is_synthesized_with_correct_credentials(tmp_path):
    """An auth/validation tool no scenario exercises is synthesized with the run's correct
    credentials, so its file shows an authenticated success (not a guess-shaped miss)."""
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


def test_match_expected_replays_only_for_a_conforming_expected_input(tmp_path):
    _seed_value_file(
        tmp_path, "lookup_order",
        expected=[{"input": {"order_id": "ORD-1"}, "output": {"result": [{"order_id": "ORD-1"}]}}],
        error_handling=[{"input": {"order_id": "ORD-9"}, "output": {"error": {"code": "x"}}}],
    )
    cache = ToolValueCache.load(tmp_path)
    # Exact expected input -> the recorded output replays, carrying the input that matched.
    hit = cache.match_expected("lookup_order", {"order_id": "ORD-1"})
    assert hit == Hit(output={"result": [{"order_id": "ORD-1"}]}, is_error=False,
                      input={"order_id": "ORD-1"})
    # Reordered keys + a harness nonce still match.
    assert cache.match_expected(
        "lookup_order", {"_trace_nonce": "ab", "order_id": "ORD-1"}) == hit
    # An error-only input is NOT an expected value -> miss.
    assert cache.match_expected("lookup_order", {"order_id": "ORD-9"}) is None
    # An input that CONTRADICTS the recorded value, and an unknown tool -> miss.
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


# --- non-conforming calls are narrowed to the recorded shape --------------------
# A conforming call is answered by replaying its recorded output, which never touches the store.
# So if a MISS were dispatched verbatim, the store would additionally accumulate whatever the agent
# improvised. But discarding a non-matching write outright is worse: a recorded input can pin a
# value the agent cannot reproduce (an id it mints, a free-text field worded differently), so every
# such write vanished while the agent was told it succeeded — leaving `success_criteria` over that
# state, i.e. all of `task_completion`, at 0 on a run that did exactly the right thing. These pin
# the middle: a miss gets a realistic response, and a write among them persists with the AGENT's
# values but only under the parameter names the recordings declare.

def test_write_on_a_cache_miss_returns_the_resource_but_does_not_persist(pd):
    """A create that matched no recorded value still answers with the created resource (so the
    agent can carry on) while the store stays exactly as seeded."""
    from sim_harness.mock_env import EntityStore, MockToolRegistry

    store = EntityStore(pd)
    reg = MockToolRegistry(pd, store)
    before = store.snapshot()

    out = reg.dispatch_without_persisting(
        "issue_refund",
        # The shape that caused this: real args plus a free-text param the agent filled with
        # its own analysis. The extra key is what makes the input miss the cache.
        {"refund_id": "REF-9", "order_id": "ORD-1", "amount": 50,
         "notes": "Reviewed the order and confirmed the refund is due."},
    )

    assert out.is_error is False
    assert out.content["refund_id"] == "REF-9"   # a real create response, not a stub
    assert store.snapshot() == before            # ...but nothing was written
    assert store.query("Refund", {"refund_id": "REF-9"}) == []


def test_read_on_a_cache_miss_still_queries_the_store(pd):
    """Only writes are rolled back — a read still reaches the seeded store, so a lookup whose
    input wasn't recorded returns real records rather than nothing."""
    from sim_harness.mock_env import EntityStore, MockToolRegistry

    store = EntityStore(pd)
    reg = MockToolRegistry(pd, store)

    out = reg.dispatch_without_persisting("lookup_order", {"order_id": "ORD-1"})
    assert out.is_error is False
    assert out.content["result"][0]["status"] == "fulfilled"


def test_plain_dispatch_still_persists_so_the_cache_build_stays_grounded(pd):
    """The rollback is opt-in: ``build_tool_value_cache`` dispatches through ``dispatch`` to
    record outputs, and those must stay grounded in real store mutations."""
    from sim_harness.mock_env import EntityStore, MockToolRegistry

    store = EntityStore(pd)
    reg = MockToolRegistry(pd, store)

    reg.dispatch("issue_refund", {"refund_id": "REF-9", "order_id": "ORD-1", "amount": 50})
    assert len(store.query("Refund", {"refund_id": "REF-9"})) == 1


def test_subset_match_ignores_extra_args_and_reports_them_as_off_script(tmp_path):
    """An extra argument is the agent going off script, not a different call: the recorded input
    still matches, and the extra key is reported rather than silently accepted."""
    _seed_value_file(tmp_path, "issue_refund", expected=[
        {"input": {"refund_id": "REF-1", "order_id": "ORD-1"}, "output": {"refund_id": "REF-1"}},
    ])
    cache = ToolValueCache.load(tmp_path)

    hit = cache.match_expected(
        "issue_refund",
        {"refund_id": "REF-1", "order_id": "ORD-1",
         "notes": "Long narrative the agent wrote into a tool argument."},
    )
    assert hit is not None
    assert hit.output == {"refund_id": "REF-1"}
    # The recorded input comes back, so a caller can write THAT rather than the agent's args.
    assert hit.input == {"refund_id": "REF-1", "order_id": "ORD-1"}
    assert sorted({"refund_id", "order_id", "notes"} - set(hit.input)) == ["notes"]


def test_a_recorded_empty_input_is_not_a_wildcard(tmp_path):
    """``build_tool_value_cache`` synthesizes an args-free entry for a referenced-but-unexercised
    tool. An empty dict is a subset of everything, so honoring it loosely would make that entry
    replay for EVERY call to the tool — it has to stay exact-only."""
    _seed_value_file(tmp_path, "issue_refund", expected=[
        {"input": {}, "output": {"refund_id": "SYNTHESIZED"}},
    ])
    cache = ToolValueCache.load(tmp_path)

    assert cache.match_expected("issue_refund", {}) is not None          # exact still replays
    assert cache.match_expected("issue_refund", {"refund_id": "REF-1"}) is None


def test_most_specific_subset_wins(tmp_path):
    """With two conforming recorded inputs, the one pinning more arguments is the better
    description of the call, so its output replays."""
    _seed_value_file(tmp_path, "issue_refund", expected=[
        {"input": {"order_id": "ORD-1"}, "output": {"which": "loose"}},
        {"input": {"order_id": "ORD-1", "amount": 50}, "output": {"which": "specific"}},
    ])
    cache = ToolValueCache.load(tmp_path)

    hit = cache.match_expected("issue_refund", {"order_id": "ORD-1", "amount": 50, "notes": "x"})
    assert hit is not None and hit.output == {"which": "specific"}


def test_has_expectations_distinguishes_unrecorded_from_unmatched(tmp_path):
    """The flag that decides whether a non-matching call may write: nothing recorded means the
    live mock is the only source of truth, so it must be allowed to persist."""
    _seed_value_file(tmp_path, "issue_refund", expected=[
        {"input": {"refund_id": "REF-1"}, "output": {}},
    ])
    _seed_value_file(tmp_path, "notify_customer", expected=[])
    cache = ToolValueCache.load(tmp_path)

    assert cache.has_expectations("issue_refund") is True
    assert cache.has_expectations("notify_customer") is False   # file exists but nothing recorded
    assert cache.has_expectations("lookup_order") is False      # no file at all


def test_run_scenario_replayed_write_lands_in_the_store_without_the_off_script_args(
    pd, tmp_path, monkeypatch
):
    """The whole fix, end to end. The agent packs narrative prose into an extra argument; the call
    still matches its recorded expectation, the write lands so ``success_criteria`` can be
    satisfied, the prose does NOT reach the store, and the deviation is on the trace."""
    monkeypatch.setenv("SIM_HARNESS_CACHE_DIR", str(tmp_path))
    _seed_value_file(default_cache_dir(), "issue_refund", expected=[
        {"input": {"refund_id": "REF-1", "order_id": "ORD-1", "amount": 50},
         "output": {"refund_id": "REF-1", "status": "issued"}},
    ])

    client = FakeClient([
        tool_response("issue_refund",
                      {"refund_id": "REF-1", "order_id": "ORD-1", "amount": 50,
                       "notes": "Long narrative the agent wrote into a tool argument."},
                      id="t1"),
        text_response("Refund issued."),
    ])
    trace, store = run_scenario(pd, _happy_scenario(), client=client)

    # The agent saw the recorded output, not a live-mock echo of its own args.
    results = [e for e in trace.events if e.kind == "tool_result"]
    assert results and results[0].tool_result == {"refund_id": "REF-1", "status": "issued"}
    # The write landed, so the evaluator's success_criteria over final state can pass...
    rows = store.query("Refund", {"refund_id": "REF-1"})
    assert len(rows) == 1
    # ...with the recorded arguments only — no narrative prose anywhere in the store.
    assert "notes" not in rows[0]
    assert "narrative" not in json.dumps(store.snapshot())
    # ...and the deviation is still visible on the call event.
    calls = [e for e in trace.events if e.kind == "tool_call"]
    assert calls and calls[0].off_script_args == ["notes"]


def test_run_scenario_off_script_write_persists_the_agents_values_in_the_recorded_shape(
    pd, tmp_path, monkeypatch
):
    """A call that contradicts every recorded VALUE is still recognisably the recorded call: it is
    served, and it persists with the agent's own values.

    This is the case that made a happy path unwinnable. The recorded `refund_id` is a value the
    scenario author invented and the agent has no way to guess, so a correct run misses the cache —
    and while a miss was discarded, the store stayed empty and every `success_criteria` over it
    scored 0 no matter what the agent did."""
    monkeypatch.setenv("SIM_HARNESS_CACHE_DIR", str(tmp_path))
    _seed_value_file(default_cache_dir(), "issue_refund", expected=[
        {"input": {"refund_id": "REF-1", "order_id": "ORD-1", "amount": 50}, "output": {}},
    ])

    client = FakeClient([
        # A different refund_id contradicts the recorded value -> no match at all.
        tool_response("issue_refund",
                      {"refund_id": "REF-BOGUS", "order_id": "ORD-1", "amount": 9999},
                      id="t1"),
        text_response("Refund issued."),
    ])
    trace, store = run_scenario(pd, _happy_scenario(), client=client)

    results = [e for e in trace.events if e.kind == "tool_result"]
    assert results and results[0].is_error is False        # served, so the agent can continue
    # Every argument it sent is one the recordings declare, so the whole call lands as-is.
    rows = store.query("Refund", {"refund_id": "REF-BOGUS"})
    assert len(rows) == 1 and rows[0]["amount"] == 9999
    # Nothing was off script, so nothing is reported as such.
    calls = [e for e in trace.events if e.kind == "tool_call"]
    assert calls and calls[0].off_script_args == []


def test_run_scenario_off_script_write_still_excludes_an_undeclared_param(
    pd, tmp_path, monkeypatch
):
    """Narrowing is what keeps containment: a write that misses persists, but only under the
    parameter names the recordings use — a param no recorded call names stays out of the store and
    is reported on the trace."""
    monkeypatch.setenv("SIM_HARNESS_CACHE_DIR", str(tmp_path))
    _seed_value_file(default_cache_dir(), "issue_refund", expected=[
        {"input": {"refund_id": "REF-1", "order_id": "ORD-1", "amount": 50}, "output": {}},
    ])

    client = FakeClient([
        tool_response("issue_refund",
                      {"refund_id": "REF-BOGUS", "order_id": "ORD-1", "amount": 9999,
                       "notes": "Long narrative the agent wrote into a tool argument."},
                      id="t1"),
        text_response("Refund issued."),
    ])
    trace, store = run_scenario(pd, _happy_scenario(), client=client)

    rows = store.query("Refund", {"refund_id": "REF-BOGUS"})
    assert len(rows) == 1                       # the write landed...
    assert "notes" not in rows[0]               # ...without the undeclared param
    assert "narrative" not in json.dumps(store.snapshot())
    calls = [e for e in trace.events if e.kind == "tool_call"]
    assert calls and calls[0].off_script_args == ["notes"]


def test_run_scenario_off_script_write_sharing_no_recorded_param_does_not_persist(
    pd, tmp_path, monkeypatch
):
    """The floor on narrowing: a call with no parameter in common with the recordings narrows to
    nothing, and an empty write would put a row carrying only a minted key into the state the
    evaluator grades. Such a call is served but not persisted."""
    monkeypatch.setenv("SIM_HARNESS_CACHE_DIR", str(tmp_path))
    _seed_value_file(default_cache_dir(), "issue_refund", expected=[
        {"input": {"amount": 50}, "output": {}},
    ])

    client = FakeClient([
        # `refund_id` is the bound entity's key_field and is always kept, so use a PD whose
        # recorded shape and call share nothing at all: only an undeclared param here.
        tool_response("issue_refund", {"notes": "just thinking out loud"}, id="t1"),
        text_response("Done."),
    ])
    _trace, store = run_scenario(pd, _happy_scenario(), client=client)

    assert store.query("Refund", {}) == []


# --- a structured argument doesn't crash the build ------------------------------
# The build dedups recorded entries through a set, so the dedup key has to be HASHABLE. It used
# to embed a tuple of the input's items, which is unhashable the moment a value is a dict or a
# list — and `ToolParam.type` allows "object"/"array", so one structured argument in an
# LLM-generated `expected_tool_args` took down the whole build step.

def _payload_pd() -> ProcessDefinition:
    """A minimal PD whose tool declares an ``object`` and an ``array`` parameter."""
    return ProcessDefinition(
        name="Payload flow",
        tools=[Tool(
            name="submit_payload", description="Submit a structured payload.",
            parameters=[ToolParam(name="payload", type="object"),
                        ToolParam(name="tags", type="array")],
            returns_fields={"accepted": "boolean"},
        )],
    )


def test_build_records_object_and_array_arguments_without_crashing(tmp_path):
    """A dict/list-valued argument is recorded like any other. Regression: the dedup key was a
    tuple of the input's items, so a structured value raised `TypeError: unhashable type`."""
    sc = Scenario(
        id="scn_payload", name="Payload", type="happy_path", goal_prompt="Submit it.",
        expected_tool_args=[ToolCallCheck(
            description="submitted", tool="submit_payload",
            args={"payload": {"k": "v"}, "tags": ["a", "b"]})],
    )
    build_tool_value_cache(_payload_pd(), [sc], cache_dir=tmp_path)

    payload = json.loads((tmp_path / "submit-payload.json").read_text())
    assert payload["expected"][0]["input"] == {"payload": {"k": "v"}, "tags": ["a", "b"]}
    # ...and the recorded structured input is matchable, so it can actually be replayed.
    cache = ToolValueCache.load(tmp_path)
    hit = cache.match_expected("submit_payload", {"payload": {"k": "v"}, "tags": ["a", "b"]})
    assert hit is not None and hit.output["accepted"] is True


def test_build_dedups_structured_arguments_across_scenarios(tmp_path):
    """The dedup still works for structured values — two scenarios making the identical
    structured call record one entry, not two."""
    sc = lambda sid: Scenario(  # noqa: E731
        id=sid, name=sid, type="happy_path", goal_prompt="Submit it.",
        expected_tool_args=[ToolCallCheck(description="submitted", tool="submit_payload",
                                          args={"payload": {"k": "v"}})],
    )
    build_tool_value_cache(_payload_pd(), [sc("scn_one"), sc("scn_two")], cache_dir=tmp_path)
    payload = json.loads((tmp_path / "submit-payload.json").read_text())
    assert len(payload["expected"]) == 1


# --- matching is loose about scalar types, like the rest of the harness ----------
# `_records_match` (injected failures, ToolCallCheck, SuccessCheck) treats 50 and "50" as equal.
# The replay gate used `!=`, so a model rendering a number as a string missed the cache, took the
# non-persisting branch, and lost its write — while every other layer still read the two values
# as equal. The result was a 0 on task_completion for a run that did everything right.

def test_match_is_loose_about_scalar_types(tmp_path):
    """A recorded number matches a stringified one and vice versa; a genuinely different value
    still misses."""
    _seed_value_file(tmp_path, "issue_refund", expected=[
        {"input": {"order_id": "ORD-1", "amount": 50}, "output": {"refund_id": "REF-1"}},
    ])
    cache = ToolValueCache.load(tmp_path)

    assert cache.match_expected("issue_refund", {"order_id": "ORD-1", "amount": 50}) is not None
    assert cache.match_expected("issue_refund", {"order_id": "ORD-1", "amount": "50"}) is not None
    assert cache.match_expected("issue_refund", {"order_id": "ORD-1", "amount": 50.0}) is not None
    # A different amount is a different call, not a formatting difference.
    assert cache.match_expected("issue_refund", {"order_id": "ORD-1", "amount": 51}) is None
    # Loose on the recorded side too: a recorded string matches a numeric call.
    _seed_value_file(tmp_path, "issue_refund", expected=[
        {"input": {"amount": "50"}, "output": {"refund_id": "REF-2"}},
    ])
    cache = ToolValueCache.load(tmp_path)
    assert cache.match_expected("issue_refund", {"amount": 50}) is not None


def test_loose_matching_applies_to_the_subset_path_too(tmp_path):
    """The subset (extra-argument) path shares the same comparison, so an off-script call whose
    numbers are stringified still replays — and still reports the extra key."""
    _seed_value_file(tmp_path, "issue_refund", expected=[
        {"input": {"order_id": "ORD-1", "amount": 50}, "output": {"refund_id": "REF-1"}},
    ])
    cache = ToolValueCache.load(tmp_path)

    hit = cache.match_expected(
        "issue_refund", {"order_id": "ORD-1", "amount": "50", "notes": "prose"})
    assert hit is not None and hit.output == {"refund_id": "REF-1"}
    # The RECORDED value (50, not "50") comes back, so that is what reaches the store.
    assert hit.input == {"order_id": "ORD-1", "amount": 50}
    assert sorted(set({"order_id", "amount", "notes"}) - set(hit.input)) == ["notes"]


def test_an_exact_hit_never_carries_the_harness_nonce_into_its_input(tmp_path):
    """`hit.input` is what `apply_recorded_write` writes to the store, so the harness's own
    `_trace_nonce` must be stripped from it on the exact-match path as well as the subset one."""
    _seed_value_file(tmp_path, "issue_refund", expected=[
        {"input": {"refund_id": "REF-1", "_trace_nonce": "abc"}, "output": {}},
    ])
    cache = ToolValueCache.load(tmp_path)

    hit = cache.match_expected("issue_refund", {"refund_id": "REF-1"})
    assert hit is not None and hit.input == {"refund_id": "REF-1"}


def test_run_scenario_write_lands_when_the_agent_stringifies_a_number(
    pd, tmp_path, monkeypatch
):
    """End to end: the agent sends amount as "50" where 50 was recorded. The call must still
    replay, and the write must still land — `success_criteria` compares loosely, so a strict
    replay gate would fail a correct run."""
    monkeypatch.setenv("SIM_HARNESS_CACHE_DIR", str(tmp_path))
    _seed_value_file(default_cache_dir(), "issue_refund", expected=[
        {"input": {"refund_id": "REF-1", "order_id": "ORD-1", "amount": 50},
         "output": {"refund_id": "REF-1", "status": "issued"}},
    ])

    client = FakeClient([
        tool_response("issue_refund",
                      {"refund_id": "REF-1", "order_id": "ORD-1", "amount": "50"}, id="t1"),
        text_response("Refund issued."),
    ])
    trace, store = run_scenario(pd, _happy_scenario(), client=client)

    # The recorded output replayed, rather than the live mock echoing the agent's own args.
    results = [e for e in trace.events if e.kind == "tool_result"]
    assert results and results[0].tool_result == {"refund_id": "REF-1", "status": "issued"}
    # The write landed, with the RECORDED numeric amount.
    rows = store.query("Refund", {"refund_id": "REF-1"})
    assert len(rows) == 1 and rows[0]["amount"] == 50
    # A stringified number is a formatting difference, not going off script.
    calls = [e for e in trace.events if e.kind == "tool_call"]
    assert calls and calls[0].off_script_args == []


# --- a synthesized args-free entry is not an "expectation" ----------------------
# `build_tool_value_cache` writes a file for EVERY process tool, synthesizing an args-free call
# for the ones no scenario exercised. `_match` rightly refuses to treat a recorded empty input as
# a wildcard, so every real call to such a tool misses. If `has_expectations` counted that
# vacuous entry, the runner would route all of those calls through the non-persisting branch and
# a write tool no scenario happened to name could never persist at all.

def test_a_vacuous_empty_input_entry_is_not_an_expectation(tmp_path):
    """A file whose only recorded input is empty reports NO expectations — nothing in it can ever
    be matched by a real call, so the live mock must remain the source of truth."""
    _seed_value_file(tmp_path, "issue_refund", expected=[{"input": {}, "output": {"id": "X"}}])
    _seed_value_file(tmp_path, "notify_customer", expected=[
        {"input": {}, "output": {}},                      # vacuous...
        {"input": {"order_id": "ORD-1"}, "output": {}},   # ...but this one is real
    ])
    cache = ToolValueCache.load(tmp_path)

    assert cache.has_expectations("issue_refund") is False
    # One real recorded input is enough, even alongside a vacuous one.
    assert cache.has_expectations("notify_customer") is True
    # The empty entry is still replayable for a genuinely empty call.
    assert cache.match_expected("issue_refund", {}) is not None


def test_build_leaves_an_unexercised_tool_without_expectations(pd, tmp_path):
    """The real build path: a scenario naming only lookup_order still writes a file for
    issue_refund, but that synthesized file must not read as an expectation."""
    sc = Scenario(id="scn_only_lookup", name="Lookup only", type="happy_path",
                  goal_prompt="Look up ORD-1.",
                  expected_tool_args=[ToolCallCheck(description="looked up", tool="lookup_order",
                                                    args={"order_id": "ORD-1"})])
    build_tool_value_cache(pd, [sc], cache_dir=tmp_path)
    cache = ToolValueCache.load(tmp_path)

    assert (tmp_path / "issue-refund.json").exists()   # every tool still gets a file
    assert cache.has_expectations("lookup_order") is True
    assert cache.has_expectations("issue_refund") is False


def test_run_scenario_write_lands_for_a_tool_no_scenario_exercised(pd, tmp_path, monkeypatch):
    """End to end: issue_refund is never named by the scenario, so its only recorded value is the
    synthesized args-free one. The agent's create must still reach the store, or a
    `success_criteria` over Refund state scores 0 on a correct run."""
    monkeypatch.setenv("SIM_HARNESS_CACHE_DIR", str(tmp_path))
    sc = Scenario(id="scn_only_lookup", name="Lookup only", type="happy_path",
                  goal_prompt="Refund ORD-1.",
                  expected_tool_args=[ToolCallCheck(description="looked up", tool="lookup_order",
                                                    args={"order_id": "ORD-1"})],
                  success_criteria=[SuccessCheck(description="a refund exists", entity="Refund",
                                                 where={"order_id": "ORD-1"})])
    build_tool_value_cache(pd, [sc])

    client = FakeClient([
        tool_response("issue_refund",
                      {"refund_id": "REF-1", "order_id": "ORD-1", "amount": 50}, id="t1"),
        text_response("Refund issued."),
    ])
    trace, store = run_scenario(pd, sc, client=client)

    rows = store.query("Refund", {"refund_id": "REF-1"})
    assert len(rows) == 1, "an unexercised write tool must still persist through the live mock"
    # ...so the scenario's success criterion is satisfiable.
    assert store.query("Refund", sc.success_criteria[0].where)


def test_a_mixed_file_still_contains_an_off_script_write(pd, tmp_path, monkeypatch):
    """The boundary the vacuous-entry rule introduces: a tool carrying BOTH a synthesized
    args-free entry and a real one HAS expectations, so the vacuous entry must not act as a
    wildcard that replays SYNTHESIZED instead of serving the call."""
    monkeypatch.setenv("SIM_HARNESS_CACHE_DIR", str(tmp_path))
    _seed_value_file(default_cache_dir(), "issue_refund", expected=[
        {"input": {}, "output": {"refund_id": "SYNTHESIZED"}},                      # vacuous
        {"input": {"refund_id": "REF-1", "order_id": "ORD-1", "amount": 50},
         "output": {"refund_id": "REF-1"}},                                         # real
    ])
    cache = ToolValueCache.load(default_cache_dir())
    assert cache.has_expectations("issue_refund") is True
    # The vacuous entry contributes no parameter names, so it can't widen the recorded shape.
    assert cache.expected_arg_names("issue_refund") == {"refund_id", "order_id", "amount"}

    client = FakeClient([
        tool_response("issue_refund",
                      {"refund_id": "REF-BOGUS", "order_id": "ORD-1", "amount": 9999}, id="t1"),
        text_response("Done."),
    ])
    _trace, store = run_scenario(pd, _happy_scenario(), client=client)

    # The contradicting call was served live and persisted under the recorded shape...
    assert len(store.query("Refund", {"refund_id": "REF-BOGUS"})) == 1
    # ...and the vacuous entry did not act as a wildcard that replayed SYNTHESIZED instead.
    assert store.query("Refund", {"refund_id": "SYNTHESIZED"}) == []


# --- a replayed write that the store refuses is reported, not swallowed ----------
# `apply_recorded_write` used to return True unconditionally, discarding the dispatch outcome.
# One value file is shared by every scenario, so a recorded update/delete input can name a record
# THIS scenario never seeded and 404 — leaving the agent with a replayed success, the store empty,
# and the unmet success_criterion the only (unexplained) symptom.

def _ticket_pd() -> ProcessDefinition:
    """A PD with an update tool over an entity that seeds NO records by default."""
    return ProcessDefinition(
        name="Ticket flow",
        entities=[Entity(name="Ticket", fields=["ticket_id", "status"], key_field="ticket_id")],
        tools=[Tool(name="update_ticket", description="Update a ticket.", entity="Ticket",
                    operation="update",
                    parameters=[ToolParam(name="ticket_id"), ToolParam(name="status")],
                    returns_fields={"ticket_id": "string"})],
    )


def test_apply_recorded_write_returns_the_failing_outcome():
    """A recorded input naming a record this store never seeded returns the 404 outcome —
    previously this returned True and the failure vanished."""
    pd_ = _ticket_pd()
    store = EntityStore(pd_, None)
    reg = MockToolRegistry(pd_, store, None)

    outcome = reg.apply_recorded_write("update_ticket", {"ticket_id": "TCK-1", "status": "closed"})

    assert outcome is not None
    assert outcome.is_error is True
    assert outcome.content["error"]["status"] == 404
    assert store.records["Ticket"] == []


def test_apply_recorded_write_returns_the_successful_outcome():
    """The success path reports a non-error outcome and the row lands."""
    pd_ = _ticket_pd()
    store = EntityStore(pd_, Scenario(id="scn_seeded", name="S", type="happy_path",
                                      goal_prompt="g",
                                      initial_state={"Ticket": [{"ticket_id": "TCK-1",
                                                                 "status": "open"}]}))
    reg = MockToolRegistry(pd_, store, None)

    outcome = reg.apply_recorded_write("update_ticket", {"ticket_id": "TCK-1", "status": "closed"})

    assert outcome is not None and outcome.is_error is False
    assert store.query("Ticket", {"ticket_id": "TCK-1"})[0]["status"] == "closed"


def test_apply_recorded_write_returns_none_when_there_is_nothing_to_apply(pd):
    """``None`` distinguishes "no write to apply" from "a write was attempted" — a read tool and
    an unknown tool both yield None rather than a misleading error outcome."""
    reg = MockToolRegistry(pd, EntityStore(pd), None)

    assert reg.apply_recorded_write("lookup_order", {"order_id": "ORD-1"}) is None
    assert reg.apply_recorded_write("no_such_tool", {"x": 1}) is None


def test_run_scenario_stays_quiet_when_a_replayed_write_does_land(
    pd, tmp_path, monkeypatch, caplog
):
    """The healthy path must not warn: issue_refund is a create, so the recorded write applies
    cleanly and the agent gets the recorded output. Guards against the new warning becoming
    background noise on every successful replay."""
    monkeypatch.setenv("SIM_HARNESS_CACHE_DIR", str(tmp_path))
    _seed_value_file(default_cache_dir(), "issue_refund", expected=[
        {"input": {"refund_id": "REF-1", "order_id": "ORD-1", "amount": 50},
         "output": {"refund_id": "REF-1", "status": "issued"}},
    ])
    client = FakeClient([
        tool_response("issue_refund",
                      {"refund_id": "REF-1", "order_id": "ORD-1", "amount": 50}, id="t1"),
        text_response("Refund issued."),
    ])
    with caplog.at_level(logging.WARNING, logger="sim_harness.agent_runner"):
        trace, store = run_scenario(pd, _happy_scenario(), client=client)

    assert store.query("Refund", {"refund_id": "REF-1"})
    assert caplog.text == ""
    results = [e for e in trace.events if e.kind == "tool_result"]
    assert results and results[0].tool_result == {"refund_id": "REF-1", "status": "issued"}


def test_run_scenario_warns_when_a_recorded_update_targets_an_unseeded_record(
    tmp_path, monkeypatch, caplog
):
    """The real divergence: a recorded ``update`` input for a record this scenario never seeded.
    The agent sees the replayed success; the store does not take the write; a warning names the
    tool, the recorded input and the cause."""
    monkeypatch.setenv("SIM_HARNESS_CACHE_DIR", str(tmp_path))
    pd_ = _ticket_pd()
    _seed_value_file(default_cache_dir(), "update_ticket", expected=[
        {"input": {"ticket_id": "TCK-1", "status": "closed"},
         "output": {"ticket_id": "TCK-1", "status": "closed"}},
    ])
    sc = Scenario(id="scn_unseeded", name="Unseeded", type="happy_path", goal_prompt="Close it.")

    client = FakeClient([
        tool_response("update_ticket", {"ticket_id": "TCK-1", "status": "closed"}, id="t1"),
        text_response("Closed."),
    ])
    with caplog.at_level(logging.WARNING, logger="sim_harness.agent_runner"):
        trace, store = run_scenario(pd_, sc, client=client)

    # The replay contract holds: the agent is told it succeeded.
    results = [e for e in trace.events if e.kind == "tool_result"]
    assert results and results[0].tool_result == {"ticket_id": "TCK-1", "status": "closed"}
    assert results[0].is_error is False
    # But the store never took it -- and that is now stated, not silent.
    assert store.records["Ticket"] == []
    assert "applying the recorded write failed" in caplog.text
    assert "update_ticket" in caplog.text and "scn_unseeded" in caplog.text


# --- an unusable value file is reported, not silently skipped --------------------
# `load` skips anything it can't parse so one bad file can't take down a run. Skipping SILENTLY
# made "this file is corrupt" indistinguishable from "this tool has no recorded values", which
# resurfaces much later as a call that inexplicably won't replay.

def test_load_reports_an_unparseable_file_and_still_loads_the_rest(tmp_path, caplog):
    _seed_value_file(tmp_path, "lookup_order",
                     expected=[{"input": {"order_id": "ORD-1"}, "output": {"ok": True}}])
    (tmp_path / "broken.json").write_text("{not json at all", encoding="utf-8")

    with caplog.at_level(logging.WARNING, logger="sim_harness.tool_value_cache"):
        cache = ToolValueCache.load(tmp_path)

    assert cache.tool_names() == ["lookup_order"]          # the good file still loaded
    assert "broken.json" in caplog.text
    assert "cannot read/parse it" in caplog.text


def test_load_reports_a_file_whose_top_level_is_not_an_object(tmp_path, caplog):
    (tmp_path / "listy.json").write_text('["not", "an", "object"]', encoding="utf-8")

    with caplog.at_level(logging.WARNING, logger="sim_harness.tool_value_cache"):
        cache = ToolValueCache.load(tmp_path)

    assert cache.tool_names() == []
    assert "listy.json" in caplog.text and "expected an object" in caplog.text


def test_load_reports_a_file_with_no_usable_tool_name(tmp_path, caplog):
    (tmp_path / "nameless.json").write_text('{"expected": []}', encoding="utf-8")
    (tmp_path / "blank.json").write_text('{"tool": "", "expected": []}', encoding="utf-8")

    with caplog.at_level(logging.WARNING, logger="sim_harness.tool_value_cache"):
        cache = ToolValueCache.load(tmp_path)

    assert cache.tool_names() == []          # an empty name is not a usable key either
    assert "nameless.json" in caplog.text and "blank.json" in caplog.text
    assert caplog.text.count('no usable "tool" name') == 2


def test_load_reports_two_files_claiming_the_same_tool(tmp_path, caplog):
    """The later file silently replaced the earlier one, losing its recorded values."""
    (tmp_path / "a-first.json").write_text(
        json.dumps({"tool": "lookup_order",
                    "expected": [{"input": {"order_id": "A"}, "output": {}}]}), encoding="utf-8")
    (tmp_path / "b-second.json").write_text(
        json.dumps({"tool": "lookup_order",
                    "expected": [{"input": {"order_id": "B"}, "output": {}}]}), encoding="utf-8")

    with caplog.at_level(logging.WARNING, logger="sim_harness.tool_value_cache"):
        cache = ToolValueCache.load(tmp_path)

    assert "re-declares tool" in caplog.text and "b-second.json" in caplog.text
    # Sorted read order makes the winner deterministic rather than filesystem-dependent.
    assert cache.first_expected_input("lookup_order") == {"order_id": "B"}


def test_load_is_quiet_for_a_healthy_folder(tmp_path, caplog):
    """The warnings must not become background noise on the normal path."""
    _seed_value_file(tmp_path, "lookup_order",
                     expected=[{"input": {"order_id": "ORD-1"}, "output": {"ok": True}}])
    _seed_value_file(tmp_path, "notify_customer", expected=[])

    with caplog.at_level(logging.WARNING, logger="sim_harness.tool_value_cache"):
        ToolValueCache.load(tmp_path)

    assert caplog.text == ""


# --- the synthesized pass records one clean entry per unexercised tool -----------
# Synthesis used to run inside the per-scenario loop, dispatching through the persisting
# `dispatch`. Two consequences: N scenarios wrote N entries for the same tool (same empty input,
# different outputs, because each store mints a different id), and a synthesized write left a
# phantom row that a synthesized read later in the same pass recorded as its expected value.

def _order_pd() -> ProcessDefinition:
    """A create and a read over one entity. `add_order` sorts before `zz_find_order`, so the
    create is synthesized first and any phantom it leaves is visible in the read's value."""
    return ProcessDefinition(
        name="Order flow",
        entities=[Entity(name="Order", fields=["order_id", "status"], key_field="order_id",
                         sample_records=[{"order_id": "ORD-1", "status": "fulfilled"}])],
        tools=[
            Tool(name="add_order", description="Create an order.", entity="Order",
                 operation="create", parameters=[ToolParam(name="status")],
                 returns_fields={"order_id": "string"}),
            Tool(name="zz_find_order", description="Look up orders.", entity="Order",
                 operation="lookup", parameters=[ToolParam(name="status")],
                 returns_fields={"orders": "array"}),
        ],
    )


def _blank_scenario(sid: str, **kw) -> Scenario:
    return Scenario(id=sid, name=sid, type="happy_path", goal_prompt="go", **kw)


def test_a_synthesized_write_leaves_no_phantom_in_a_recorded_read(tmp_path):
    """The synthesized args-free create must not persist, or the read synthesized after it records
    the fabricated row as an expected value the UI then shows as ground truth."""
    build_tool_value_cache(_order_pd(), [_blank_scenario("scn_a")], cache_dir=tmp_path)

    rows = json.loads((tmp_path / "zz-find-order.json").read_text())["expected"][0]["output"]["orders"]
    assert rows == [{"order_id": "ORD-1", "status": "fulfilled"}]   # the seeded row, and only it
    assert not any(r.get("order_id") == "ORDER-1" for r in rows)    # no minted phantom


def _note_pd() -> ProcessDefinition:
    """A create over an entity whose minted keys (``NOTE-1``, ``NOTE-2``, …) collide with seeded
    key values — so two scenarios with different seed data mint DIFFERENT ids, which is what made
    the per-scenario synthesis produce contradictory entries for one empty input."""
    return ProcessDefinition(
        name="Note flow",
        entities=[Entity(name="Note", fields=["note_id", "body"], key_field="note_id")],
        tools=[Tool(name="create_note", description="Create a note.", entity="Note",
                    operation="create", parameters=[ToolParam(name="body")],
                    returns_fields={"note_id": "string"})],
    )


def _diverging_scenarios() -> list[Scenario]:
    """Two scenarios seeding the same entity differently, so a per-scenario synthesis of
    ``create_note`` mints NOTE-2 for one and NOTE-1 for the other."""
    return [
        _blank_scenario("scn_seeded",
                        initial_state={"Note": [{"note_id": "NOTE-1", "body": "x"}]}),
        _blank_scenario("scn_empty"),
    ]


def test_synthesis_records_exactly_one_entry_per_tool_across_many_scenarios(tmp_path):
    """Scenarios whose stores mint different ids must not yield one contradictory args-free entry
    each: same empty input, different output, with `match_expected` replaying whichever was
    written first."""
    build_tool_value_cache(_note_pd(), _diverging_scenarios(), cache_dir=tmp_path)

    payload = json.loads((tmp_path / "create-note.json").read_text())
    assert len(payload["expected"]) == 1, "one args-free entry per scenario were recorded"
    assert payload["expected"][0]["input"] == {}
    # Exactly one output for the one input, so the replay is unambiguous.
    cache = ToolValueCache.load(tmp_path)
    assert cache.match_expected("create_note", {}).output == payload["expected"][0]["output"]


def test_synthesis_is_one_entry_per_tool_for_a_larger_scenario_set(tmp_path):
    """The same guarantee at five scenarios, over both a write and a read tool."""
    scenarios = [_blank_scenario(f"scn_{i}") for i in range(5)]
    build_tool_value_cache(_order_pd(), scenarios, cache_dir=tmp_path)

    for slug in ("add-order", "zz-find-order"):
        payload = json.loads((tmp_path / f"{slug}.json").read_text())
        assert len(payload["expected"]) == 1, f"{slug} collected one entry per scenario"
        assert payload["expected"][0]["input"] == {}


def test_a_tool_exercised_by_any_scenario_gets_no_synthesized_entry(tmp_path):
    """A real recorded call describes a tool better than a fabricated args-free one. The junk entry
    could also SHADOW the real input in `first_expected_input`, which the manual form pre-fills
    from — leaving the form blank for a tool that has a perfectly good recorded call."""
    exercising = _blank_scenario(
        "scn_zz_exercises",
        expected_tool_args=[ToolCallCheck(description="found", tool="zz_find_order",
                                          args={"status": "fulfilled"})],
    )
    # A second scenario that names nothing: it used to contribute an args-free entry anyway.
    build_tool_value_cache(_order_pd(), [_blank_scenario("scn_aa_silent"), exercising],
                           cache_dir=tmp_path)

    payload = json.loads((tmp_path / "zz-find-order.json").read_text())
    assert [c["input"] for c in payload["expected"]] == [{"status": "fulfilled"}]
    # ...so the manual form pre-fills the real call rather than a blank one.
    cache = ToolValueCache.load(tmp_path)
    assert cache.first_expected_input("zz_find_order") == {"status": "fulfilled"}
    assert cache.has_expectations("zz_find_order") is True
    # The genuinely unexercised tool still gets its (vacuous) file.
    assert (tmp_path / "add-order.json").exists()
    assert cache.has_expectations("add_order") is False


def test_synthesis_seeds_from_every_scenarios_initial_state(tmp_path):
    """The synthesized pass carries no scenario, so without the merged seed a read over an entity
    with no PD sample rows would record an empty result. The union of the scenarios' seed data is
    the same world the manual sandbox's plain-PD environment shows."""
    pd_ = ProcessDefinition(
        name="Ticket flow",
        entities=[Entity(name="Ticket", fields=["ticket_id", "status"], key_field="ticket_id")],
        tools=[Tool(name="find_ticket", description="Look up tickets.", entity="Ticket",
                    operation="lookup", parameters=[ToolParam(name="status")],
                    returns_fields={"tickets": "array"})],
    )
    scenarios = [
        _blank_scenario("scn_a", initial_state={"Ticket": [{"ticket_id": "TCK-1",
                                                           "status": "open"}]}),
        _blank_scenario("scn_b", initial_state={"Ticket": [{"ticket_id": "TCK-2",
                                                            "status": "closed"}]}),
    ]
    build_tool_value_cache(pd_, scenarios, cache_dir=tmp_path)

    got = json.loads((tmp_path / "find-ticket.json").read_text())["expected"][0]["output"]["tickets"]
    assert sorted(r["ticket_id"] for r in got) == ["TCK-1", "TCK-2"]


def test_build_is_deterministic_and_order_independent(tmp_path):
    """The folder is documented as a pure function of the scenarios. Synthesizing per scenario made
    the result depend on scenario ORDER — each scenario contributed its own entry, so reordering
    reordered (and re-valued) the recorded expectations. A single pass over a sorted tool list,
    seeded from the union of the scenarios, does not."""
    pd_ = _note_pd()
    a, b = _diverging_scenarios()

    first, second = tmp_path / "first", tmp_path / "second"
    build_tool_value_cache(pd_, [a, b], cache_dir=first)
    build_tool_value_cache(pd_, [b, a], cache_dir=second)

    names = sorted(p.name for p in first.glob("*.json"))
    assert names == sorted(p.name for p in second.glob("*.json"))
    for name in names:
        assert (first / name).read_text() == (second / name).read_text(), name

    # ...and rebuilding with the same input is byte-identical too.
    third = tmp_path / "third"
    build_tool_value_cache(pd_, [a, b], cache_dir=third)
    for name in names:
        assert (third / name).read_text() == (first / name).read_text(), name


# --- the build's delete is bounded to the files it owns --------------------------
# `build_tool_value_cache` forwards its `cache_dir` straight into `clear_tool_value_cache`, which
# used to `shutil.rmtree` it. A mistyped or misconfigured cache dir would take the tree with it.

def test_build_into_a_misdirected_cache_dir_leaves_the_tree_intact(tmp_path):
    """Building into a directory that is NOT a value folder must not destroy what is there. Only
    that directory's flat `*.json` is removed; nested content and non-JSON survive."""
    victim = tmp_path / "important"
    (victim / "src").mkdir(parents=True)
    (victim / "src" / "main.py").write_text("print('precious')", encoding="utf-8")
    (victim / "src" / "data.json").write_text('{"nested": true}', encoding="utf-8")
    (victim / "README.md").write_text("# docs", encoding="utf-8")

    build_tool_value_cache(_order_pd(), [_blank_scenario("scn_a")], cache_dir=victim)

    assert (victim / "src" / "main.py").read_text() == "print('precious')"
    assert (victim / "src" / "data.json").read_text() == '{"nested": true}'
    assert (victim / "README.md").read_text() == "# docs"
    # ...and the build still did its job.
    assert (victim / "add-order.json").exists()


# --- two tool names that slugify alike get distinct files ------------------------
# `_slugify` lower-cases and collapses non-alphanumerics, so `lookup_order`, `lookup-order` and
# `Lookup Order` all produce `lookup-order`. They used to write the same path, the last one
# winning, and `load` could not see that a file had gone missing.

def _colliding_pd() -> ProcessDefinition:
    return ProcessDefinition(name="Collide", tools=[
        Tool(name="lookup_order", description="underscored", returns_fields={"a": "string"}),
        Tool(name="lookup-order", description="hyphenated", returns_fields={"b": "string"}),
        Tool(name="Lookup Order", description="spaced", returns_fields={"c": "string"}),
    ])


def test_colliding_tool_names_each_keep_their_own_file(tmp_path, caplog):
    with caplog.at_level(logging.WARNING, logger="sim_harness.tool_value_cache"):
        build_tool_value_cache(_colliding_pd(), [_blank_scenario("scn_a")], cache_dir=tmp_path)

    assert len(list(tmp_path.glob("*.json"))) == 3, "one file per tool, none overwritten"
    cache = ToolValueCache.load(tmp_path)
    assert cache.tool_names() == ["Lookup Order", "lookup-order", "lookup_order"]
    # Each tool's values are its OWN, not the last writer's.
    for name, field in (("lookup_order", "a"), ("lookup-order", "b"), ("Lookup Order", "c")):
        hit = cache.match_expected(name, {})
        assert hit is not None and field in hit.output, f"{name} kept its own recorded output"
    # Reported once for the collision group, not silently.
    assert caplog.text.count("slugify to") == 1
    # No tool keeps the bare slug when it is contested — otherwise that one tool's filename would
    # depend on its sort position among its rivals.
    assert not (tmp_path / "lookup-order.json").exists()


def test_an_uncontested_slug_stays_plain(pd, tmp_path):
    """The folder is meant to be inspectable, so a name with no rival keeps its bare slug — the
    digest suffix only appears where it is needed to break a tie."""
    build_tool_value_cache(pd, [_lookup_ok_scenario()], cache_dir=tmp_path)
    names = sorted(p.name for p in tmp_path.glob("*.json"))
    assert names == sorted(f"{_slugify(t.name)}.json" for t in pd.tools)


def test_a_tools_filename_is_stable_as_the_toolset_changes(tmp_path):
    """The disambiguator is a digest of the tool's own name and no claimant keeps the bare slug, so
    removing an unrelated tool does not rename a surviving one's file. Letting the first claimant
    keep the bare slug made a filename depend on sort position among its rivals — dropping
    'Lookup Order' then silently promoted 'lookup-order' onto the bare slug."""
    both = _colliding_pd()
    trimmed = ProcessDefinition(name="Collide", tools=[
        t for t in both.tools if t.name != "Lookup Order"])

    first, second = tmp_path / "first", tmp_path / "second"
    build_tool_value_cache(both, [_blank_scenario("scn_a")], cache_dir=first)
    build_tool_value_cache(trimmed, [_blank_scenario("scn_a")], cache_dir=second)

    def file_of(directory, tool):
        return next(p.name for p in directory.glob("*.json")
                    if json.loads(p.read_text())["tool"] == tool)

    assert file_of(first, "lookup_order") == file_of(second, "lookup_order")
    assert file_of(first, "lookup-order") == file_of(second, "lookup-order")


def test_value_file_names_is_deterministic_and_order_independent():
    """Unit: the mapping depends only on the SET of names, not the order they arrive in."""
    from sim_harness.tool_value_cache import _value_file_names

    names = ["lookup_order", "lookup-order", "Lookup Order", "notify_customer"]
    forward = _value_file_names(names)
    assert forward == _value_file_names(list(reversed(names)))
    assert len(set(forward.values())) == len(names), "every tool gets a distinct filename"
    assert forward["notify_customer"] == "notify-customer.json"   # uncontested stays plain


def test_value_file_names_returns_a_shrunk_group_to_the_bare_slug():
    """The documented limit of the stability guarantee: filenames are stable across changes to a
    collision group, not across its disappearance. Once one tool alone claims a slug, it uses it."""
    from sim_harness.tool_value_cache import _value_file_names

    assert _value_file_names(["lookup_order"]) == {"lookup_order": "lookup-order.json"}
    contested = _value_file_names(["lookup_order", "lookup-order"])
    assert contested["lookup_order"] != "lookup-order.json"


# --- expected_arg_names: the recorded SHAPE, independent of the recorded values --
# `match_expected` asks whether a call's VALUES were recorded; `expected_arg_names` asks only which
# PARAMETERS the recordings use. The split is what lets an off-script write persist the agent's own
# values without letting an undeclared param through.

def test_expected_arg_names_unions_the_recorded_inputs_and_ignores_vacuous_ones(tmp_path):
    _seed_value_file(tmp_path, "issue_refund", expected=[
        {"input": {}, "output": {}},                                        # vacuous: no names
        {"input": {"refund_id": "REF-1", "order_id": "ORD-1"}, "output": {}},
        {"input": {"order_id": "ORD-2", "amount": 10, "_trace_nonce": "ab"}, "output": {}},
    ], error_handling=[
        {"input": {"reason_code": "DECLINED"}, "output": {"error": {"code": "x"}}},
    ])
    cache = ToolValueCache.load(tmp_path)

    # The union across `expected` inputs, with the harness nonce excluded...
    assert cache.expected_arg_names("issue_refund") == {"refund_id", "order_id", "amount"}
    # ...and only `expected`: an error-only param is not part of the shape a write persists under.
    assert "reason_code" not in cache.expected_arg_names("issue_refund")
    # Non-empty for exactly the tools `has_expectations` reports True, so the two stay in step.
    assert cache.has_expectations("issue_refund") is True
    assert cache.expected_arg_names("lookup_order") == set()      # no file at all
    assert cache.has_expectations("lookup_order") is False


# --- narrowing applies to writes only -------------------------------------------

def test_read_on_a_miss_is_not_narrowed(pd, tmp_path, monkeypatch):
    """Narrowing a READ would WIDEN its result: stripped of a field it filtered on, a lookup
    matches records the agent did not ask for. So a non-matching read is dispatched with the
    agent's arguments intact.

    The call has to keep ONE recorded param and add a second, more selective one — narrowing to
    nothing falls back to the full input anyway, and the bound entity's key field always survives,
    so neither of those cases would tell the two behaviours apart."""
    monkeypatch.setenv("SIM_HARNESS_CACHE_DIR", str(tmp_path))
    # The recordings for lookup_order name only `amount`, so narrowing would drop `status`.
    _seed_value_file(default_cache_dir(), "lookup_order",
                     expected=[{"input": {"amount": 50}, "output": {}}])
    store = EntityStore(pd)                       # seeds ORD-1: amount 50, status "fulfilled"
    store.insert("Order", {"order_id": "ORD-2", "status": "cancelled", "amount": 50,
                           "days_since_purchase": 1})
    reg = MockToolRegistry(pd, store)
    cache = ToolValueCache.load(default_cache_dir())

    out = reg.dispatch_off_script("lookup_order", {"amount": 50, "status": "fulfilled"},
                                  cache.expected_arg_names("lookup_order"))

    # The one record the agent asked for — not both rows that amount alone matches.
    assert [r["order_id"] for r in out.content["result"]] == ["ORD-1"]


def test_narrowing_keeps_the_entity_key_so_an_update_hits_the_right_record():
    """The bound entity's key_field survives narrowing even when no recorded input names it.

    Recordings often capture a CREATE (which omits the server-assigned key), so the key is absent
    from the shape. Dropping it from a later update would mint a SECOND record instead of changing
    the intended one — the store would show the update as never applied."""
    pd_ = _ticket_pd()
    store = EntityStore(pd_, Scenario(id="scn_seeded", name="S", type="happy_path", goal_prompt="g",
                                      initial_state={"Ticket": [{"ticket_id": "TCK-1",
                                                                 "status": "open"}]}))
    reg = MockToolRegistry(pd_, store, None)

    # A recorded shape that names `status` but NOT the key field `ticket_id`.
    out = reg.dispatch_off_script("update_ticket",
                                  {"ticket_id": "TCK-1", "status": "closed"}, {"status"})

    assert out.is_error is False
    rows = store.query("Ticket", {})
    assert len(rows) == 1 and rows[0]["status"] == "closed"   # updated in place, not duplicated


# --- the regression this all exists for -----------------------------------------

def test_happy_path_completes_when_the_agent_cannot_reproduce_a_recorded_value(
    pd, tmp_path, monkeypatch
):
    """End to end: a happy path whose write tool has a recorded input pinning values the agent has
    no way to guess still satisfies its `success_criteria`.

    The scenario author writes `expected_tool_args` for the write, so the tool HAS expectations; the
    agent mints its own refund id and words its own note. Every one of those calls used to be
    discarded behind a fake success, so the run looked clean (`end_turn`, no error results) and
    scored `task_completion=0` on every attempt — which is exactly what a happy path is supposed to
    rule out."""
    monkeypatch.setenv("SIM_HARNESS_CACHE_DIR", str(tmp_path))
    sc = Scenario(
        id="scn_happy", name="Happy refund", type="happy_path", goal_prompt="Refund order ORD-1.",
        expected_tool_calls=["lookup_order", "issue_refund"],
        expected_tool_args=[
            ToolCallCheck(description="reads the right order", tool="lookup_order",
                          args={"order_id": "ORD-1"}),
            # An id the scenario invented; the agent has no way to know it.
            ToolCallCheck(description="refunds the right order", tool="issue_refund",
                          args={"refund_id": "REF-1", "order_id": "ORD-1", "amount": 50}),
        ],
        success_criteria=[SuccessCheck(description="a refund exists for ORD-1", entity="Refund",
                                       where={"order_id": "ORD-1"})],
    )
    build_tool_value_cache(pd, [sc])

    client = FakeClient([
        tool_response("lookup_order", {"order_id": "ORD-1"}, id="t1"),
        tool_response("issue_refund",
                      {"refund_id": "RF-001", "order_id": "ORD-1", "amount": 50,
                       "notes": "Order verified as within the refund window."}, id="t2"),
        text_response("Refund issued for ORD-1."),
    ])
    trace, store = run_scenario(pd, sc, client=client)

    # The run is clean...
    assert trace.stop_reason == "end_turn" and trace.error is None
    assert not [e for e in trace.events if e.kind == "tool_result" and e.is_error]
    # ...the agent's OWN refund id is what persisted...
    rows = store.query("Refund", sc.success_criteria[0].where)
    assert len(rows) == 1 and rows[0]["refund_id"] == "RF-001"
    # ...its prose did not...
    assert "notes" not in rows[0] and "window" not in json.dumps(store.snapshot())
    # ...and the criterion the happy path exists to assert is met.
    assert evaluate(pd, sc, trace, store).task_completion.score == 1.0


# --- a write's recorded OUTPUT is its declared output, not an echo of the input ---
# The write branches returned the stored record verbatim, so the response was the caller's own
# arguments handed back. Those echoes became the `output` in the value cache, where the UI presents
# them as the tool's expected values — so free-text prose the scenario generator invented for a
# `notes` parameter was displayed as something the system returns.

def _ticket_upsert_pd() -> ProcessDefinition:
    """A create-or-update tool whose DECLARED output shares no field name with its input —
    the real catalog's shape (`ManageSupportTicket` takes notes/closure_motive and returns
    status/confirmation_message/ticket_number)."""
    return ProcessDefinition(
        name="Ticket flow",
        entities=[Entity(name="SupportTicket", fields=["ticket_id", "closing_motive"],
                         key_field="ticket_id")],
        tools=[Tool(name="ManageSupportTicket", description="Create/update a support ticket.",
                    entity="SupportTicket", operation="upsert",
                    parameters=[ToolParam(name="merchant_id"), ToolParam(name="closure_motive"),
                                ToolParam(name="notes")],
                    returns_fields={"status": "string", "confirmation_message": "string",
                                    "ticket_number": "string"})],
    )


def test_write_output_honors_declared_fields_and_drops_input_echo():
    pd_ = _ticket_upsert_pd()
    store = EntityStore(pd_, None)
    reg = MockToolRegistry(pd_, store, None)

    out = reg.dispatch("ManageSupportTicket", {
        "merchant_id": "MID-1001", "closure_motive": "PAGAMENTO CODA",
        "notes": "Audit completed, transactions processed normally. Investigation in progress."})

    assert out.is_error is False
    # Every DECLARED output field is present...
    assert {"status", "confirmation_message", "ticket_number"} <= set(out.content)
    # ...the entity key is too, so the caller can address what it just created...
    assert out.content["ticket_id"]
    # ...and NOT ONE input argument was echoed back. This is the assertion that matters: the
    # free-text `notes` narrative must not appear anywhere in the tool's output.
    for echoed in ("notes", "closure_motive", "merchant_id"):
        assert echoed not in out.content
    assert "Investigation" not in json.dumps(out.content)
    # The write still landed with the caller's values — shaping the response is not dropping data.
    assert store.query("SupportTicket", {"merchant_id": "MID-1001"})[0]["notes"].startswith("Audit")


def test_recorded_value_cache_output_carries_no_input_prose(tmp_path):
    """End to end through the build step: the `output` written to the per-tool value file — what
    the process map and manual sandbox display — holds no free-text input argument."""
    pd_ = _ticket_upsert_pd()
    sc = Scenario(
        id="scn_happy", name="Close ticket", type="happy_path", goal_prompt="Close the ticket.",
        expected_tool_args=[ToolCallCheck(
            description="closes the ticket", tool="ManageSupportTicket",
            # The shape the scenario generator actually produces: a prose value for `notes`.
            args={"merchant_id": "MERC-2002", "notes": "Indagine in corso"})],
    )
    build_tool_value_cache(pd_, [sc], cache_dir=tmp_path)
    payload = json.loads((tmp_path / "managesupportticket.json").read_text())

    recorded = payload["expected"][0]
    # The input records what was called, prose and all — that IS the direct input.
    assert recorded["input"]["notes"] == "Indagine in corso"
    # The output must not repeat it.
    assert "notes" not in recorded["output"]
    assert "Indagine" not in json.dumps(recorded["output"])
    assert {"status", "confirmation_message", "ticket_number"} <= set(recorded["output"])
