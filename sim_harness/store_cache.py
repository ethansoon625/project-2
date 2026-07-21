"""Persist a manual-sandbox session to a cache folder as a self-describing JSON file.

Stdlib-only and dependency-light: :func:`save_store_state` takes the manual sandbox's call
log (a list of ``{tool, input, output, is_error}`` entries), so this module imports nothing
from the harness and stays free of import cycles.
"""

from __future__ import annotations

import json
import re
from datetime import datetime
from pathlib import Path
from typing import Any


def _slugify(text: str) -> str:
    """A filesystem-safe slug: lower-case, non-alphanumerics collapsed to single dashes."""
    slug = re.sub(r"[^a-z0-9]+", "-", (text or "").lower()).strip("-")
    return slug or "store"


def save_store_state(
    calls: list[dict[str, Any]] | None = None,
    *,
    cache_dir: str | Path,
    label: str = "manual",
    process: str | None = None,
    now: datetime | None = None,
) -> Path:
    """Write the run's tool inputs/outputs to ``cache_dir`` as a timestamped JSON file.

    The saved content is every tool's inputs and outputs — NOT the entity store. The payload
    is self-describing so a cached file is understandable on its own::

        {"saved_at": <iso>, "process": <name>, "environment": <label>,
         "tool_calls": {<tool>: [<call>, ...], ...}}

    ``calls`` is the manual sandbox's call log — one entry per tool call recording its
    ``tool`` name, ``input`` arguments, ``output`` result, and ``is_error`` flag. It is saved
    **grouped by tool**: ``tool_calls`` is an object keyed by tool name, and under each tool a
    list of that tool's calls; each call is a FLAT object of its field values — the input
    arguments and the output values merged (e.g. ``AuthenticateUser`` -> ``{username, password,
    otp, authenticated, session_token}``). So a saved file shows, per tool, every value it took
    and produced during the run. Defaults to ``{}`` when omitted.

    The folder is created if needed. ``now`` is injectable for deterministic tests. Returns
    the path written (``store_<label-slug>_<YYYYmmdd-HHMMSS>.json``).
    """
    now = now or datetime.now()
    stamp = now.strftime("%Y%m%d-%H%M%S")
    directory = Path(cache_dir)
    directory.mkdir(parents=True, exist_ok=True)

    # Group the call log by tool, flattening each call to its field values (input + output
    # merged). The call log is newest-first, so reverse to store calls in the order they ran.
    calls_by_tool: dict[str, list[dict[str, Any]]] = {}
    for call in reversed(calls or []):
        tool = call.get("tool", "unknown")
        merged: dict[str, Any] = {}
        for part in ("input", "output"):
            values = call.get(part)
            if isinstance(values, dict):
                merged.update(values)
        if call.get("is_error"):
            merged["is_error"] = True
        calls_by_tool.setdefault(tool, []).append(merged)

    payload = {
        "saved_at": now.isoformat(timespec="seconds"),
        "process": process,
        "environment": label,
        "tool_calls": calls_by_tool,
    }
    path = directory / f"store_{_slugify(label)}_{stamp}.json"
    path.write_text(json.dumps(payload, indent=2, default=str), encoding="utf-8")
    return path
