"""Delete the per-tool value cache when the last browser tab closes.

Closing a tab ends a Streamlit *session*; it does NOT stop the server, so there's no process
exit to hang cleanup off. What this module does instead: the app registers each session id it
renders for, a daemon thread polls whether any of them is still active, and once none are —
and that has held for a grace period — it wipes ``cache/tool_values/``.

Two deliberate safety properties, because the failure mode is destroying a cache the user is
still using (rebuilding it costs an LLM round-trip):

* **Grace period.** A page refresh drops to zero active sessions for a moment before the new
  session connects, so the idle state must hold for :data:`DEFAULT_GRACE_SECONDS` before
  anything is deleted. Refreshing, or reopening the tab quickly, keeps the cache.
* **Arm only on a confirmed live tab.** :class:`IdleWipeGate` never wipes until it has seen at
  least one genuinely active session, and :func:`active_session_count` counts a session only
  when the runtime answers a literal ``True``. Under Streamlit's ``AppTest`` the runtime is a
  ``MagicMock`` whose every call is truthy, so a loose check would count phantom sessions;
  requiring ``is True`` means an environment that can't answer honestly reports zero, stays
  unarmed, and deletes nothing.

The mechanics live here (importable and testable without a running server); ``app.py`` owns the
per-process wiring — it holds the registry and the thread as ``st.cache_resource`` singletons.
"""

from __future__ import annotations

import threading
import time
from pathlib import Path

#: How long "no tabs open" must hold before the cache is wiped. Comfortably longer than a page
#: refresh's reconnect, short enough that a closed tab cleans up promptly.
DEFAULT_GRACE_SECONDS = 20.0

#: How often to check whether any registered session is still active.
DEFAULT_POLL_SECONDS = 2.0


class SessionRegistry:
    """The set of Streamlit session ids the app has rendered for.

    Written from script-run threads (one per rerun) and read from the watcher thread, so it's
    lock-guarded and hands out a copy rather than the live set.
    """

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._ids: set[str] = set()

    def add(self, session_id: str) -> None:
        if not session_id:
            return
        with self._lock:
            self._ids.add(session_id)

    def snapshot(self) -> list[str]:
        with self._lock:
            return list(self._ids)

    def clear(self) -> None:
        with self._lock:
            self._ids.clear()


class IdleWipeGate:
    """Decides when "every tab is closed" has held long enough to delete the cache.

    Pure state machine — :meth:`observe` is fed an active-session count and the current
    monotonic time and answers whether to wipe now, so the policy is testable without threads
    or a real server.
    """

    def __init__(self, grace_seconds: float = DEFAULT_GRACE_SECONDS) -> None:
        self._grace = grace_seconds
        self._seen_live_tab = False
        self._idle_since: float | None = None

    @property
    def armed(self) -> bool:
        """Whether a live tab has been confirmed, so a later idle period can trigger a wipe."""
        return self._seen_live_tab

    def observe(self, active_count: int, now: float) -> bool:
        """Record one observation; return True exactly when the cache should be wiped now."""
        if active_count > 0:
            # A tab is open: arm the gate and forget any idle streak (this is what makes a
            # refresh harmless — the new session re-arms before the grace period elapses).
            self._seen_live_tab = True
            self._idle_since = None
            return False
        if not self._seen_live_tab:
            # Never confirmed a live tab, so nothing was opened that could have been closed.
            return False
        if self._idle_since is None:
            self._idle_since = now
            return False
        if now - self._idle_since < self._grace:
            return False
        # Wipe once. Disarm so a reopened tab must be confirmed live again before the next one.
        self._seen_live_tab = False
        self._idle_since = None
        return True


def active_session_count(registry: SessionRegistry) -> int:
    """How many registered sessions the Streamlit runtime still reports as active.

    Counts only a literal ``True`` (see the module docstring): a missing runtime, a raising
    lookup, or a mock that returns a truthy stand-in all count as not-active, which keeps the
    gate unarmed rather than guessing that a tab is gone.
    """
    from streamlit import runtime

    if not runtime.exists():
        return 0
    try:
        instance = runtime.get_instance()
    except Exception:
        return 0
    count = 0
    for session_id in registry.snapshot():
        try:
            state = instance.is_active_session(session_id)
        except Exception:
            state = None
        if state is True:
            count += 1
    return count


def watch_for_tab_close(
    registry: SessionRegistry,
    cache_dir: str | Path | None = None,
    *,
    grace_seconds: float = DEFAULT_GRACE_SECONDS,
    poll_seconds: float = DEFAULT_POLL_SECONDS,
) -> None:
    """Poll until every tab is closed, wipe the value cache, then keep watching.

    Runs forever on a daemon thread (started once per server process by ``app.py``), so it also
    handles the reopen-then-close-again cycle. Returns when the runtime is gone — i.e. the
    server is shutting down, at which point the process is going away anyway.
    """
    from sim_harness.tool_value_cache import clear_tool_value_cache

    gate = IdleWipeGate(grace_seconds)
    from streamlit import runtime

    while runtime.exists():
        time.sleep(poll_seconds)
        if gate.observe(active_session_count(registry), time.monotonic()):
            clear_tool_value_cache(cache_dir)
            registry.clear()
