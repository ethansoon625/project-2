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
injected-failure / error calls. Every tool a scenario references gets a file — via its explicit
``expected_tool_args`` where given, otherwise a synthesized representative call (correct
credentials for auth/validation tools, else an args-free call). A tool no scenario references
anywhere gets no file.

Lifecycle:

* :func:`build_tool_value_cache` is a dedicated build step run right after scenarios are built.
  It wipes and rewrites the ``tool_values/`` folder, deterministically derived from the current
  scenarios (no cross-run accumulation).
* :func:`clear_tool_value_cache` removes the folder. The app calls it when the last browser tab
  closes, so recorded values don't outlive the session that produced them.
* At agent-run time :class:`ToolValueCache` loads the files and :meth:`~ToolValueCache.match_expected`
  is the strict string-matching function: it replays a recorded output ONLY for an exact
  expected-input match (normalized for key order / harness nonce), so only the expected value
  can return true. Everything else is a miss and the caller falls through to the live mock.

Building imports the mock env (to dispatch); loading/matching is stdlib-only. ``mock_env`` never
imports this module (it only references it in a comment), so there is no import cycle.
"""

from __future__ import annotations

import json
import os
import re
import shutil
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from sim_harness.mock_env import EntityStore, MockToolRegistry
from sim_harness.schema import ProcessDefinition, Scenario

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
    """Remove the ``tool_values/`` folder entirely. Returns whether it had anything to remove.

    The one place that deletes value files, used both by :func:`build_tool_value_cache` (which
    rebuilds fresh on every build) and by the app's tab-close cleanup. Only the dedicated
    ``tool_values/`` subfolder is touched — sibling cache artifacts (saved store snapshots) are
    left alone. Missing folder is a no-op, so calling it twice is safe.
    """
    directory = Path(cache_dir) if cache_dir is not None else default_cache_dir()
    if not directory.exists():
        return False
    shutil.rmtree(directory, ignore_errors=True)
    return True


def _slugify(text: str) -> str:
    """A filesystem-safe slug: lower-case, non-alphanumerics collapsed to single dashes."""
    slug = re.sub(r"[^a-z0-9]+", "-", (text or "").lower()).strip("-")
    return slug or "tool"


def _normalize_args(args: Any) -> Any:
    """Make a call's input comparable regardless of key order / harness nonce.

    Drops any ``_trace_nonce`` key and normalizes a dict to a sorted tuple of items so ordering
    differences don't cause spurious mismatches. Mirrors ``tool_tracing._normalize_args`` — kept
    local so match/load stays stdlib-only.
    """
    if isinstance(args, dict):
        return tuple(sorted((k, v) for k, v in args.items() if k != "_trace_nonce"))
    return args


@dataclass
class Hit:
    """A matched call: the recorded output and error flag for an exact-input match."""

    output: Any
    is_error: bool = False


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
        # Dedup on (normalized input, JSON-serialized output) so the same (input, output) isn't
        # recorded twice across scenarios that share it.
        key = (_normalize_args(tool_input), json.dumps(output, sort_keys=True, default=str))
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

    For each scenario a fresh :class:`EntityStore` + :class:`MockToolRegistry` (seeded from that
    scenario, so its ``injected_failures`` are active) is built, then:

    * every ``expected_tool_args`` check is dispatched with its explicit args — a success lands
      under ``expected``, an error under ``error_handling``;
    * each injected failure whose tool wasn't already exercised with a failing outcome is
      dispatched with its ``when_args`` so its error output is captured too;
    * every other tool the scenario *references* (``expected_tool_calls`` names + the tools on
      its ``expected_step_ids`` steps) is dispatched with a synthesized representative input so
      it too gets a file: an auth/validation tool is called with the run's correct credentials
      (:meth:`MockToolRegistry.credential_defaults`, an authenticated success), everything else
      with an args-free call. These synthesized successes go into the normal ``expected`` list.

    The ``tool_values/`` folder is wiped and rewritten (deterministically derived from the
    scenarios, so no accumulation across runs). Every tool the scenarios reference gets a file
    (a tool no scenario references anywhere still gets none). Returns the folder path.
    """
    directory = Path(cache_dir) if cache_dir is not None else default_cache_dir()
    # Rebuild fresh: the cache is a pure function of the current scenarios.
    clear_tool_value_cache(directory)
    directory.mkdir(parents=True, exist_ok=True)

    pd_tool_names = {t.name for t in pd.tools}
    by_tool: dict[str, _ToolValues] = {}

    def _values(name: str) -> _ToolValues:
        return by_tool.setdefault(name, _ToolValues(tool=name))

    for sc in scenarios:
        store = EntityStore(pd, sc)
        registry = MockToolRegistry(pd, store, sc)
        # Tools already dispatched (with explicit args or an injected failure) this scenario, so
        # a referenced-tool synthesis below doesn't re-dispatch or duplicate them.
        exercised: set[str] = set()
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

        # Referenced-but-unexercised tools: give each a file via a synthesized representative
        # call. Auth/validation tools are called with the run's correct credentials (so the file
        # shows an authenticated success + revealed token); other tools with an args-free call.
        referenced: set[str] = set(sc.expected_tool_calls)
        for sid in sc.expected_step_ids:
            step = pd.step(sid)
            if step is not None:
                referenced.update(step.tools)
        for name in sorted(referenced - exercised):
            if name not in pd_tool_names:
                continue  # skip control/unknown names — only the process's own tools get files
            args = registry.credential_defaults(name) or {}
            outcome = registry.dispatch(name, args)
            _values(name).add(args, outcome.content, outcome.is_error)

    for values in by_tool.values():
        path = directory / f"{_slugify(values.tool)}.json"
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
        directory = Path(cache_dir) if cache_dir is not None else default_cache_dir()
        tools: dict[str, dict[str, list[dict[str, Any]]]] = {}
        if directory.is_dir():
            for path in directory.glob("*.json"):
                try:
                    payload = json.loads(path.read_text(encoding="utf-8"))
                except (OSError, ValueError):
                    continue
                if not isinstance(payload, dict):
                    continue
                name = payload.get("tool")
                if not isinstance(name, str):
                    continue
                tools[name] = {
                    "expected": _calls(payload.get("expected")),
                    "error_handling": _calls(payload.get("error_handling")),
                }
        return cls(tools)

    def _match(self, section: str, tool_name: str, tool_input: dict[str, Any]) -> Hit | None:
        entry = self._tools.get(tool_name)
        if not entry:
            return None
        want = _normalize_args(tool_input)
        for call in entry.get(section, []):
            if _normalize_args(call.get("input")) == want:
                return Hit(output=call.get("output"), is_error=(section == "error_handling"))
        return None

    def match_expected(self, tool_name: str, tool_input: dict[str, Any]) -> Hit | None:
        """Replay the recorded output for an exact expected-input match, else ``None``.

        The strict string-matching function: only an input that (after normalization) equals a
        recorded ``expected`` input returns a hit — so only the expected value can return true.
        Unknown tools, error-only inputs, and any other input miss.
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
