"""Tests for deleting the per-tool value cache when the last browser tab closes.

The risk being guarded against is deleting a cache the user is still using (rebuilding it costs
an LLM round-trip), so these pin down both halves of the policy: a wipe DOES happen once every
tab has been closed for the grace period, and does NOT happen on a refresh, before any tab has
been confirmed live, or when the runtime can't honestly answer whether a session is active.
"""

import logging
import threading

from session_cleanup import (
    DEFAULT_GRACE_SECONDS,
    IdleWipeGate,
    SessionRegistry,
    active_session_count,
)
from sim_harness.tool_value_cache import clear_tool_value_cache


# --- the wipe itself -------------------------------------------------------------


def test_clear_removes_the_value_folder_and_nothing_beside_it(tmp_path):
    """Only the dedicated tool_values/ subfolder goes; sibling cache artifacts (saved store
    snapshots) survive."""
    values = tmp_path / "tool_values"
    values.mkdir()
    (values / "lookup-order.json").write_text("{}", encoding="utf-8")
    sibling = tmp_path / "store_snapshot.json"
    sibling.write_text("{}", encoding="utf-8")

    assert clear_tool_value_cache(values) is True
    assert not values.exists()
    assert sibling.exists()


def test_clear_is_a_noop_when_there_is_nothing_to_remove(tmp_path):
    """Wiping twice (or before any build) is harmless — the watcher may fire on an empty dir."""
    assert clear_tool_value_cache(tmp_path / "never_built") is False


# The wipe is BOUNDED: flat `*.json` only, never recursive. `build_tool_value_cache` forwards
# whatever `cache_dir` it was handed straight into this function, so when it was a `shutil.rmtree`
# a stray `cache_dir="."` would have deleted the working tree. These pin the bound.

def test_clear_never_recurses_into_subdirectories(tmp_path, caplog):
    """A nested tree inside the target survives untouched, including nested `.json`."""
    target = tmp_path / "tool_values"
    (target / "src").mkdir(parents=True)
    (target / "lookup-order.json").write_text("{}", encoding="utf-8")
    (target / "src" / "main.py").write_text("print('precious')", encoding="utf-8")
    (target / "src" / "nested.json").write_text('{"keep": true}', encoding="utf-8")

    with caplog.at_level(logging.WARNING, logger="sim_harness.tool_value_cache"):
        assert clear_tool_value_cache(target) is True

    assert not (target / "lookup-order.json").exists()          # the value file went
    assert (target / "src" / "main.py").read_text() == "print('precious')"
    assert (target / "src" / "nested.json").read_text() == '{"keep": true}'
    # The folder itself is kept, because emptying it of value files did not empty it.
    assert target.exists()
    assert "still holds non-value entries" in caplog.text


def test_clear_keeps_a_non_value_file_sitting_in_the_folder(tmp_path):
    """Only `*.json` is removed; anything else in the folder stays (and keeps the folder)."""
    target = tmp_path / "tool_values"
    target.mkdir()
    (target / "lookup-order.json").write_text("{}", encoding="utf-8")
    (target / "notes.txt").write_text("hand-written", encoding="utf-8")

    assert clear_tool_value_cache(target) is True
    assert not (target / "lookup-order.json").exists()
    assert (target / "notes.txt").read_text() == "hand-written"


# --- when to wipe ----------------------------------------------------------------


def test_wipes_once_the_last_tab_has_been_closed_for_the_grace_period():
    gate = IdleWipeGate(grace_seconds=20.0)
    # A tab is open.
    assert gate.observe(1, now=100.0) is False
    # It closes: the idle streak starts, but nothing is deleted yet.
    assert gate.observe(0, now=102.0) is False
    assert gate.observe(0, now=115.0) is False
    # Once the streak outlasts the grace period, wipe.
    assert gate.observe(0, now=122.0) is True


def test_a_refresh_does_not_wipe():
    """A page refresh briefly reports zero sessions before the new one connects; reconnecting
    inside the grace period must clear the idle streak rather than delete the cache."""
    gate = IdleWipeGate(grace_seconds=20.0)
    gate.observe(1, now=100.0)
    assert gate.observe(0, now=101.0) is False   # websocket dropped
    assert gate.observe(1, now=103.0) is False   # new session connected
    # Well past the original grace window, with a tab open the whole time: still no wipe.
    assert gate.observe(1, now=140.0) is False


def test_never_wipes_before_a_live_tab_has_been_confirmed():
    """Zero active sessions at startup means nothing was ever opened — not that a tab closed.
    Without this the watcher would delete a cache built by a script or a previous run."""
    gate = IdleWipeGate(grace_seconds=1.0)
    assert gate.armed is False
    for tick in range(10):
        assert gate.observe(0, now=float(tick) * 10.0) is False
    assert gate.armed is False


def test_rearms_for_a_reopened_tab_so_it_can_wipe_again():
    """The watcher runs for the life of the server, so the open-close cycle must repeat."""
    gate = IdleWipeGate(grace_seconds=5.0)
    gate.observe(1, now=0.0)
    gate.observe(0, now=1.0)
    assert gate.observe(0, now=10.0) is True
    # Disarmed after wiping: further idle ticks don't re-wipe.
    assert gate.observe(0, now=50.0) is False
    # A reopened tab arms it again.
    gate.observe(1, now=60.0)
    gate.observe(0, now=61.0)
    assert gate.observe(0, now=80.0) is True


def test_default_grace_outlasts_a_refresh():
    """Sanity-check the shipped constant: a refresh reconnects in about a second."""
    assert DEFAULT_GRACE_SECONDS >= 10.0


# --- counting active sessions ----------------------------------------------------


class _FakeRuntime:
    def __init__(self, answers):
        self._answers = answers

    def is_active_session(self, session_id):
        answer = self._answers[session_id]
        if isinstance(answer, Exception):
            raise answer
        return answer


def _patch_runtime(monkeypatch, *, exists=True, instance=None):
    from streamlit import runtime

    monkeypatch.setattr(runtime, "exists", lambda: exists)
    if instance is not None:
        monkeypatch.setattr(runtime, "get_instance", lambda: instance)


def test_counts_only_sessions_the_runtime_calls_active(monkeypatch):
    registry = SessionRegistry()
    for sid in ("live", "closed", "unknown"):
        registry.add(sid)
    _patch_runtime(monkeypatch, instance=_FakeRuntime(
        {"live": True, "closed": False, "unknown": RuntimeError("gone")}))
    # The raising lookup counts as not-active rather than propagating out of the watcher.
    assert active_session_count(registry) == 1


def test_a_truthy_non_true_answer_counts_as_no_session(monkeypatch):
    """Under Streamlit's AppTest the runtime is a MagicMock whose every call is truthy. Counting
    those as live would arm the gate on phantom sessions, so only a literal True counts — an
    environment that can't answer honestly reports zero and stays unarmed."""
    from unittest.mock import MagicMock

    registry = SessionRegistry()
    registry.add("test session id")
    _patch_runtime(monkeypatch, instance=MagicMock())
    assert active_session_count(registry) == 0


def test_no_runtime_means_no_active_sessions(monkeypatch):
    registry = SessionRegistry()
    registry.add("live")
    _patch_runtime(monkeypatch, exists=False)
    assert active_session_count(registry) == 0


# --- the registry ----------------------------------------------------------------


def test_registry_dedupes_and_hands_out_a_copy():
    registry = SessionRegistry()
    registry.add("a")
    registry.add("a")
    registry.add("b")
    registry.add("")  # a missing session id is ignored
    snapshot = registry.snapshot()
    assert sorted(snapshot) == ["a", "b"]
    # Mutating the snapshot must not touch the registry the watcher reads.
    snapshot.clear()
    assert sorted(registry.snapshot()) == ["a", "b"]
    registry.clear()
    assert registry.snapshot() == []


def test_registry_is_safe_under_concurrent_writes_and_reads():
    """Reruns add ids while the watcher thread iterates; an unguarded set would raise."""
    registry = SessionRegistry()
    errors: list[BaseException] = []

    def writer():
        try:
            for i in range(500):
                registry.add(f"s{i}")
        except BaseException as exc:  # pragma: no cover - the assertion below reports it
            errors.append(exc)

    def reader():
        try:
            for _ in range(500):
                list(registry.snapshot())
        except BaseException as exc:  # pragma: no cover
            errors.append(exc)

    threads = [threading.Thread(target=writer), threading.Thread(target=reader)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    assert not errors
    assert len(registry.snapshot()) == 500
