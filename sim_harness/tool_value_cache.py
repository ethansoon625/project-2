"""Per-tool VALUE cache, derived from the scenarios (not from live agent behavior).

For each tool the scenarios exercise, this module keeps ONE standalone JSON file recording the
concrete input/output **values** that tool is expected to produce. The data source is the
scenarios themselves: after scenarios are built they are "mocked" — each scenario's expected
tool inputs are dispatched through the deterministic :class:`~sim_harness.mock_env.MockToolRegistry`
(seeded from that scenario) to obtain the expected outputs — and those input/output pairs are
written here. So an id like ``TID-5501`` has one clear, inspectable place it came from: the
tool's value file.

Each file is::

    {"tool": <name>,
     "expected": [{"input": {...}, "output": {...}}, ...],
     "error_handling": [{"input": {...}, "output": {"error": {...}}}, ...]}

``expected`` holds successful (input, output) pairs; ``error_handling`` holds the outputs of
injected-failure / error calls. EVERY process tool gets a file: via its explicit
``expected_tool_args`` / injected failures where a scenario exercises it, otherwise via ONE
synthesized representative call recorded after all the scenarios are mocked (correct credentials
for auth/validation tools, else an args-free call). A file whose only recorded input is that
args-free one is *vacuous*: nothing a real call sends can match it (an empty recorded input is
never treated as a wildcard), so :meth:`~ToolValueCache.has_expectations` reports such a tool as
having no expectation and the live mock stays its source of truth.

Lifecycle:

* :func:`build_tool_value_cache` is a dedicated build step run right after scenarios are built.
  It wipes and rewrites the ``tool_values/`` folder, deterministically derived from the current
  scenarios (no cross-run accumulation).
* :func:`clear_tool_value_cache` removes the folder. The app calls it when the last browser tab
  closes, so recorded values don't outlive the session that produced them.
* At agent-run time :class:`ToolValueCache` loads the files and :meth:`~ToolValueCache.match_expected`
  is the matching function: it replays a recorded output ONLY for a call whose input conforms to
  a recorded expected input (normalized for key order / harness nonce, compared with the same
  loose scalar equality the rest of the harness uses). Everything else is a miss and the caller
  falls through to the live mock — where a write is narrowed to
  :meth:`~ToolValueCache.expected_arg_names`, the parameter names the recordings declare, so the
  cache governs the SHAPE of an off-script write while the agent supplies its values.

Both building and matching use ``mock_env`` — the former to dispatch, the latter for its
:func:`~sim_harness.mock_env._records_match` comparison, so a recorded value is matched by the
same rule that gates injected failures and grades success criteria. ``mock_env`` never imports
this module (it only references it in a comment), so there is no import cycle.
"""

from __future__ import annotations

import hashlib
import json
import logging
import os
import re
from collections.abc import Iterable
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from sim_harness.mock_env import (
    EntityStore,
    MockToolRegistry,
    _records_match,
    merge_initial_states,
)
from sim_harness.schema import ProcessDefinition, Scenario

#: Warnings go through the stdlib logger, so they are inert until the host configures logging
#: (Streamlit does) and never interfere with a headless/scripted build.
_LOG = logging.getLogger(__name__)

#: Subfolder (under the cache dir) the per-tool value files live in, isolated from other cache
#: artifacts (e.g. saved store snapshots) so wiping it never touches anything else.
_VALUES_SUBDIR = "tool_values"


def default_cache_dir() -> Path:
    """The stable, inspectable location the per-tool value files are written to.

    Honors ``SIM_HARNESS_CACHE_DIR`` (same override the app uses for its cache), else a
    ``cache/`` folder at the repo root; the value files go in a dedicated ``tool_values/``
    subfolder. This directory is git-ignored and rebuilt from the scenarios on each build.
    """
    base = os.environ.get("SIM_HARNESS_CACHE_DIR") or (
        Path(__file__).resolve().parent.parent / "cache"
    )
    return Path(base) / _VALUES_SUBDIR


def clear_tool_value_cache(cache_dir: str | Path | None = None) -> bool:
    """Remove the per-tool value files, and the folder itself once it is empty.

    The one place that deletes value files, used both by :func:`build_tool_value_cache` (which
    rebuilds fresh on every build) and by the app's tab-close cleanup. Returns whether there was
    anything to remove; a missing folder is a no-op, so calling it twice is safe.

    Deletes ONLY ``*.json`` directly inside the given folder, then ``rmdir``s the folder if that
    emptied it. It used to ``shutil.rmtree`` the folder outright, which made the promise "only the
    dedicated ``tool_values/`` subfolder is touched" true only when called with the default path —
    :func:`build_tool_value_cache` forwards whatever ``cache_dir`` it was given straight here, so a
    stray ``cache_dir="."`` would have recursively deleted the working tree. A bounded, flat delete
    means the implementation honors the docstring's promise for ANY path: nothing nested is
    touched, and the worst a misdirected call can do is remove that one directory's JSON files.
    """
    directory = Path(cache_dir) if cache_dir is not None else default_cache_dir()
    if not directory.exists():
        return False
    for path in directory.glob("*.json"):
        if path.is_file():
            path.unlink(missing_ok=True)
    try:
        directory.rmdir()
    except OSError:
        # Still holds something that is not a value file — precisely the case the old rmtree
        # would have destroyed. Leave it (and its contents) alone and say so.
        leftover = sorted(p.name for p in directory.iterdir())
        _LOG.warning("tool value cache: kept %s — it still holds non-value entries (%s)",
                     directory, ", ".join(leftover[:10]) or "?")
    return True


def _slugify(text: str) -> str:
    """A filesystem-safe slug: lower-case, non-alphanumerics collapsed to single dashes.

    Lossy by design (it also neutralizes path traversal — ``../../etc/passwd`` becomes
    ``etc-passwd``), so two distinct tool names can share a slug. :func:`_value_file_names` is what
    turns slugs into distinct filenames; don't build a path from this alone.
    """
    slug = re.sub(r"[^a-z0-9]+", "-", (text or "").lower()).strip("-")
    return slug or "tool"


def _value_file_names(tool_names: Iterable[str]) -> dict[str, str]:
    """Map each tool name to the distinct file its values are written to.

    Because :func:`_slugify` lower-cases and collapses every run of non-alphanumerics,
    ``lookup_order``, ``lookup-order`` and ``Lookup Order`` all slug to ``lookup-order``. Those
    tools used to write the same path and the last one won, so the others lost every recorded value
    — invisible from :meth:`ToolValueCache.load`, which reads whatever files exist and keys them by
    the ``"tool"`` field inside, and so cannot tell that a file was never written.
    (``ProcessDefinition`` validates duplicate tool *names*, which these are not.)

    A slug claimed by exactly one tool is used bare, so the folder stays inspectable in the
    overwhelmingly common case. When a slug is contested, EVERY claimant gets a short digest of its
    own name appended — none of them keeps the bare slug. Letting the first claimant keep it would
    make a filename depend on sort position among its rivals, so deleting an unrelated tool
    silently renamed a surviving one's file; here a tool's filename depends only on its own name
    plus whether its slug is shared. (A group shrinking to a single tool does return that tool to
    the bare slug — filenames are stable across changes to a collision group, not across its
    disappearance.)
    """
    names = sorted(tool_names)
    claimants: dict[str, list[str]] = {}
    for name in names:
        claimants.setdefault(_slugify(name), []).append(name)

    out: dict[str, str] = {}
    for slug, group in sorted(claimants.items()):
        if len(group) == 1:
            out[group[0]] = f"{slug}.json"
            continue
        _LOG.warning(
            "tool value cache: %d tools slugify to %r (%s); each is written to a digest-suffixed "
            "file so none overwrites another",
            len(group), slug, ", ".join(repr(n) for n in group),
        )
        used: set[str] = set()
        for name in group:
            digest = hashlib.sha1(name.encode()).hexdigest()[:6]
            stem = f"{slug}-{digest}"
            suffix = 2
            while stem in used:  # digest collision too: keep both rather than overwrite one
                stem = f"{slug}-{digest}-{suffix}"
                suffix += 1
            used.add(stem)
            out[name] = f"{stem}.json"
    return out


def _without_nonce(args: Any) -> dict[str, Any]:
    """A call's arguments as a plain dict with the harness nonce dropped.

    The one normalization applied before any comparison: ``_trace_nonce`` is a harness field, not
    a tool argument, so it must never make a call look different from its recorded expectation.
    Key ORDER needs no normalization — comparison is by dict/key-set, not by sequence. A non-dict
    input yields ``{}``; callers guard that case explicitly rather than relying on it.
    """
    if isinstance(args, dict):
        return {k: v for k, v in args.items() if k != "_trace_nonce"}
    return {}


def _dedup_key(value: Any) -> str:
    """A canonical, HASHABLE string for one recorded input or output, for build-time dedup.

    ``json.dumps(sort_keys=True)`` rather than a tuple of items: a tool parameter may be declared
    ``object`` or ``array`` (see :class:`~sim_harness.schema.ToolParam`), and a tuple containing a
    dict or list is unhashable — which crashed the whole build step the moment a scenario passed a
    structured argument. Serializing sidesteps that and normalizes key order at the same time.

    Deliberately EXACT (``50`` and ``"50"`` key differently) even though matching is loose: this
    decides whether two recorded entries are the same entry, and erring toward keeping both never
    silently discards a recorded value.
    """
    return json.dumps(value, sort_keys=True, default=str)


@dataclass
class Hit:
    """A matched call: the recorded output, its error flag, and the recorded INPUT that matched.

    ``input`` is carried so the caller can (a) apply a replayed write to the store using the
    recorded arguments rather than whatever the agent sent, and (b) report which of the agent's
    arguments were off script (the keys it supplied that the recorded input doesn't declare).
    """

    output: Any
    is_error: bool = False
    input: dict[str, Any] | None = None


# --- build (mock the scenarios -> per-tool value files) -------------------------


@dataclass
class _ToolValues:
    """Accumulator for one tool while building the cache: dedup'd expected + error entries."""

    tool: str
    expected: list[dict[str, Any]] = field(default_factory=list)
    error_handling: list[dict[str, Any]] = field(default_factory=list)
    _seen_expected: set = field(default_factory=set)
    _seen_error: set = field(default_factory=set)

    def add(self, tool_input: dict[str, Any], output: Any, is_error: bool) -> None:
        bucket, seen = (
            (self.error_handling, self._seen_error)
            if is_error
            else (self.expected, self._seen_expected)
        )
        # Dedup on (canonical input, canonical output) so the same (input, output) isn't
        # recorded twice across scenarios that share it.
        key = (_dedup_key(_without_nonce(tool_input)), _dedup_key(output))
        if key in seen:
            return
        seen.add(key)
        bucket.append(
            {"input": dict(tool_input) if isinstance(tool_input, dict) else tool_input,
             "output": output}
        )

    def to_payload(self) -> dict[str, Any]:
        return {"tool": self.tool, "expected": self.expected, "error_handling": self.error_handling}


def build_tool_value_cache(
    pd: ProcessDefinition,
    scenarios: list[Scenario],
    cache_dir: str | Path | None = None,
) -> Path:
    """Mock the scenarios and write one per-tool value file into the cache folder.

    Two passes, because the two kinds of recorded value have different sources of truth.

    **Per scenario** — a fresh :class:`EntityStore` + :class:`MockToolRegistry` seeded from that
    scenario, so its ``injected_failures`` are active:

    * every ``expected_tool_args`` check is dispatched with its explicit args — a success lands
      under ``expected``, an error under ``error_handling``;
    * each injected failure whose tool wasn't already exercised with a failing outcome is
      dispatched with its ``when_args`` so its error output is captured too.

    These dispatches PERSIST, so a scenario's own calls compose the way they would at run time
    (a create, then a lookup that sees it).

    **Once, afterwards** — every tool no scenario exercised at all gets ONE synthesized
    representative call so it still has a file: an auth/validation tool with the run's correct
    credentials (:meth:`MockToolRegistry.credential_defaults`, an authenticated success),
    everything else args-free. Three properties of this pass matter:

    * It runs a single time, not per scenario. Synthesizing per scenario wrote one entry per
      scenario for the same tool — all with the same empty input but DIFFERENT outputs, since each
      scenario's store mints a different id — so the file held contradictory expectations for one
      input and :meth:`ToolValueCache.match_expected` replayed whichever happened to be written
      first. It also meant a tool exercised in one scenario collected a junk args-free entry from
      every other one, which could shadow its real recorded input in
      :meth:`ToolValueCache.first_expected_input` (what the manual form pre-fills from).
    * It dispatches through
      :meth:`~sim_harness.mock_env.MockToolRegistry.dispatch_without_persisting`, so a synthesized
      write leaves no phantom record. While these writes persisted, a synthesized read dispatched
      later in the same pass returned the fabricated row as part of its RECORDED value — which the
      UI then presents as ground truth. The order was alphabetical, so which reads were
      contaminated was arbitrary.
    * It carries no scenario, because a tool no scenario models has no scenario-specific state to
      be recorded against: picking one scenario's store would make the entry depend on scenario
      order. It seeds instead from the union of every scenario's ``initial_state`` — as the manual
      sandbox's plain-PD environment does — so a synthesized read returns real records rather than
      an empty result. (Injected faults are moot here: a fault targeting a tool would itself have
      exercised that tool, so nothing reaching this pass has one.)

    The ``tool_values/`` folder is wiped and rewritten, deterministically derived from the current
    scenarios, so nothing accumulates across runs. Every process tool gets a file. Returns the
    folder path.
    """
    directory = Path(cache_dir) if cache_dir is not None else default_cache_dir()
    # Rebuild fresh: the cache is a pure function of the current scenarios.
    clear_tool_value_cache(directory)
    directory.mkdir(parents=True, exist_ok=True)

    pd_tool_names = {t.name for t in pd.tools}
    by_tool: dict[str, _ToolValues] = {}
    # Tools some scenario dispatched with real arguments, across ALL scenarios. Whatever is left
    # over is synthesized once below: a real recorded call is always a better description of a
    # tool than a fabricated args-free one, so a tool exercised anywhere gets no synthesized entry.
    exercised: set[str] = set()

    def _values(name: str) -> _ToolValues:
        return by_tool.setdefault(name, _ToolValues(tool=name))

    for sc in scenarios:
        store = EntityStore(pd, sc)
        registry = MockToolRegistry(pd, store, sc)
        # Tools that already produced a failing outcome from an expected-arg dispatch, so we
        # don't double-record the same injected failure below.
        errored_tools: set[str] = set()

        for chk in sc.expected_tool_args:
            outcome = registry.dispatch(chk.tool, chk.args)
            _values(chk.tool).add(chk.args, outcome.content, outcome.is_error)
            exercised.add(chk.tool)
            if outcome.is_error:
                errored_tools.add(chk.tool)

        for failure in sc.injected_failures:
            if failure.tool in errored_tools:
                continue  # an expected-arg dispatch already captured this tool's error output
            outcome = registry.dispatch(failure.tool, failure.when_args)
            _values(failure.tool).add(failure.when_args, outcome.content, outcome.is_error)
            exercised.add(failure.tool)

    unexercised = sorted(pd_tool_names - exercised)
    if unexercised:
        store = EntityStore(pd, None)
        for entity, records in merge_initial_states(scenarios).items():
            for record in records:
                store.insert(entity, record)
        registry = MockToolRegistry(pd, store, None)
        for name in unexercised:
            args = registry.credential_defaults(name) or {}
            outcome = registry.dispatch_without_persisting(name, args)
            _values(name).add(args, outcome.content, outcome.is_error)

    file_names = _value_file_names(by_tool)
    for tool_name, values in by_tool.items():
        path = directory / file_names[tool_name]
        path.write_text(json.dumps(values.to_payload(), indent=2, default=str), encoding="utf-8")

    return directory


# --- load + match (strict string matching, expected-only replay) ----------------


class ToolValueCache:
    """Load per-tool value files and match a call's input against the recorded expectations.

    Built by :meth:`load`; queried by :meth:`match_expected` (the replay path — only an exact
    expected input returns a hit) and :meth:`match_error` (inspection over the error section),
    and enumerated by :meth:`tool_names` / :meth:`values_for` / :meth:`first_expected_input`
    (what the UI displays and pre-fills from).
    A missing / empty folder yields an empty cache whose matchers always miss, so the harness
    degrades gracefully to live mock dispatch.
    """

    def __init__(self, tools: dict[str, dict[str, list[dict[str, Any]]]]) -> None:
        # tool name -> {"expected": [...], "error_handling": [...]}
        self._tools = tools

    @classmethod
    def load(cls, cache_dir: str | Path | None = None) -> ToolValueCache:
        """Load every value file in the folder, skipping (and REPORTING) any it can't use.

        A malformed file is skipped rather than raised on, so one bad file can't take down a run —
        but each skip is logged at WARNING with the path and the reason. Silence here used to be
        indistinguishable from "this tool has no recorded values", which surfaces much later and
        much more confusingly as a call that inexplicably won't replay or won't persist.

        Files are read in sorted order so a folder always loads the same way, and so the winner of
        a duplicate ``tool`` name is deterministic rather than filesystem-dependent.
        """
        directory = Path(cache_dir) if cache_dir is not None else default_cache_dir()
        tools: dict[str, dict[str, list[dict[str, Any]]]] = {}
        if directory.is_dir():
            for path in sorted(directory.glob("*.json")):
                try:
                    payload = json.loads(path.read_text(encoding="utf-8"))
                except (OSError, ValueError) as exc:
                    _LOG.warning("tool value cache: skipping %s — cannot read/parse it (%s: %s)",
                                 path, type(exc).__name__, exc)
                    continue
                if not isinstance(payload, dict):
                    _LOG.warning("tool value cache: skipping %s — top level is %s, expected an "
                                 "object", path, type(payload).__name__)
                    continue
                name = payload.get("tool")
                if not isinstance(name, str) or not name:
                    _LOG.warning('tool value cache: skipping %s — no usable "tool" name (got %r)',
                                 path, name)
                    continue
                if name in tools:
                    # Two files claiming one tool: the later silently replaced the earlier, which
                    # loses recorded values with no other trace. (`_slugify` can also collapse two
                    # distinct tool names onto one FILE at build time — same class of problem, but
                    # that one is invisible from here because only one file survives to be read.)
                    _LOG.warning("tool value cache: %s re-declares tool %r, overriding the values "
                                 "already loaded for it", path, name)
                tools[name] = {
                    "expected": _calls(payload.get("expected")),
                    "error_handling": _calls(payload.get("error_handling")),
                }
        return cls(tools)

    def _match(self, section: str, tool_name: str, tool_input: dict[str, Any]) -> Hit | None:
        entry = self._tools.get(tool_name)
        if not entry or not isinstance(tool_input, dict):
            return None
        calls = entry.get(section, [])
        want = _without_nonce(tool_input)
        is_error = section == "error_handling"

        # Both passes compare with `_records_match` — the harness's own loose scalar equality, the
        # same rule that gates injected failures (MockToolRegistry.matching_failure) and grades
        # ToolCallCheck / SuccessCheck. A model that renders a `number` argument as "50" instead of
        # 50 has not called a different tool, and must not be pushed off the replay path onto the
        # live mock: that would drop the write while every other layer still reads the two as
        # equal, silently failing success_criteria on an otherwise correct run.

        # 1. An exact match — the same argument NAMES, each value loosely equal — always wins.
        for call in calls:
            recorded = call.get("input")
            if not isinstance(recorded, dict):
                continue
            recorded = _without_nonce(recorded)
            if set(recorded) == set(want) and _records_match(want, recorded):
                return Hit(output=call.get("output"), is_error=is_error, input=recorded)

        # 2. Otherwise the most specific recorded input that is a SUBSET of the call: every
        #    recorded key/value is present in the call, and the call may carry extra keys.
        #    An extra argument is the agent going off script, not a different call, so it
        #    shouldn't push the call off the replay path and onto the live mock.
        #
        #    A recorded EMPTY input is excluded: it is a subset of everything, so honoring it
        #    here would make the args-free entry that ``build_tool_value_cache`` synthesizes for
        #    an unexercised tool match every call to that tool. Empty stays exact.
        best: dict[str, Any] | None = None
        best_call: dict[str, Any] | None = None
        for call in calls:
            recorded = call.get("input")
            if not isinstance(recorded, dict):
                continue
            recorded = _without_nonce(recorded)
            if not recorded or not _records_match(want, recorded):
                continue
            if best is None or len(recorded) > len(best):
                best, best_call = recorded, call
        if best_call is not None:
            return Hit(output=best_call.get("output"), is_error=is_error, input=best)
        return None

    def has_expectations(self, tool_name: str) -> bool:
        """Whether this tool has a recorded ``expected`` input that a real call could match.

        The difference between "the harness has no expectation for this tool" and "it has
        expectations and this call matched none" is what decides whether a non-matching call may
        write to the entity store — see the dispatch branch in
        :func:`sim_harness.agent_runner.run_scenario`.

        An entry whose input is EMPTY does not count. ``build_tool_value_cache`` synthesizes an
        args-free call for every tool no scenario exercised, and :meth:`_match` deliberately
        refuses to treat an empty recorded input as a wildcard — so counting it here would report
        "this tool has expectations" for a tool whose every real call is guaranteed to miss. The
        runner would then route all of them through
        :meth:`~sim_harness.mock_env.MockToolRegistry.dispatch_off_script`, which narrows a write
        to :meth:`expected_arg_names` — empty for such a tool, so nothing would persist and a
        ``success_criteria`` over the state it produces would score 0 on a run that did everything
        right. A vacuous entry means the harness has no real expectation, so the live mock stays
        the source of truth.
        """
        calls = (self._tools.get(tool_name) or {}).get("expected") or []
        return any(_without_nonce(c.get("input")) for c in calls)

    def expected_arg_names(self, tool_name: str) -> set[str]:
        """Every argument name the tool's recorded ``expected`` inputs declare — its SHAPE.

        The complement of :meth:`match_expected`, which asks whether a call's *values* were
        recorded. This asks only which *parameters* the recorded calls use, and it is what a
        non-matching write is narrowed to before it reaches the store (see
        :meth:`~sim_harness.mock_env.MockToolRegistry.dispatch_off_script`): the cache defines
        the shape of the write, the agent supplies the values.

        That split exists because a recorded input can pin a value the agent has no way to
        reproduce — an id it mints itself, or a free-text field like a closure motive that the
        scenario author worded one way and the agent words another. Requiring the values to match
        before a write may persist made ``success_criteria`` over that state unsatisfiable for
        such a tool: a correct run scored 0. Requiring only the shape to match keeps the agent's
        real identifiers while still excluding a parameter no expectation ever names.

        An entry with an EMPTY input contributes nothing, so the args-free entry
        :func:`build_tool_value_cache` synthesizes for an unexercised tool never widens the
        shape — which makes this non-empty for exactly the tools :meth:`has_expectations`
        reports ``True``.
        """
        names: set[str] = set()
        for call in (self._tools.get(tool_name) or {}).get("expected") or []:
            names.update(_without_nonce(call.get("input")))
        return names

    def match_expected(self, tool_name: str, tool_input: dict[str, Any]) -> Hit | None:
        """Replay the recorded output for a conforming expected input, else ``None``.

        A call conforms when its input equals a recorded ``expected`` input, or CONTAINS one:
        every recorded key/value must be present with an equal value, while extra arguments the
        agent added are ignored for matching (and reported as ``off_script_args``). Exact matches
        win, then the most specific subset.

        Values compare with the harness's loose scalar equality (``50`` matches ``"50"``), the
        same rule ``ToolCallCheck`` / ``SuccessCheck`` / injected failures use — so a model that
        stringifies a number still lands on the replay path. A recorded empty input matches only
        an empty call, so the synthesized args-free entry never acts as a wildcard. Unknown tools,
        error-only inputs, and any input that contradicts a recorded value still miss.
        """
        return self._match("expected", tool_name, tool_input)

    def match_error(self, tool_name: str, tool_input: dict[str, Any]) -> Hit | None:
        """Match against the ``error_handling`` section (for validation/inspection)."""
        return self._match("error_handling", tool_name, tool_input)

    # --- enumeration (for UI surfaces that display what's recorded) ---------------
    # The matchers above answer "does THIS input have a recorded output?"; the UI also needs
    # to read out the recorded values themselves, so the process map and the manual sandbox
    # can show/pre-fill exactly what the folder holds and nothing else.

    def tool_names(self) -> list[str]:
        """Sorted names of the tools that have a value file (i.e. the scenarios exercised)."""
        return sorted(self._tools)

    def values_for(self, tool_name: str) -> dict[str, list[dict[str, Any]]]:
        """The recorded call pairs for one tool: ``{"expected": [...], "error_handling": [...]}``.

        Returns shallow copies of the lists so a caller iterating them can't mutate the loaded
        cache. A tool with no file yields both sections empty (never ``None``), so callers can
        render unconditionally.
        """
        entry = self._tools.get(tool_name) or {}
        return {
            "expected": list(entry.get("expected", [])),
            "error_handling": list(entry.get("error_handling", [])),
        }

    def first_expected_input(self, tool_name: str) -> dict[str, Any]:
        """The first recorded ``expected`` input for this tool, or ``{}`` if it has none.

        The manual form pre-fills from this, so the offered call is one :meth:`match_expected`
        will actually replay. ``{}`` means "nothing recorded" — the form stays blank rather
        than inventing values.
        """
        for call in self._tools.get(tool_name, {}).get("expected", []):
            tool_input = call.get("input")
            if isinstance(tool_input, dict):
                return dict(tool_input)
        return {}


def _calls(value: Any) -> list[dict[str, Any]]:
    """Coerce a loaded section to a list of call dicts (``[]`` if malformed)."""
    return [c for c in value if isinstance(c, dict)] if isinstance(value, list) else []
