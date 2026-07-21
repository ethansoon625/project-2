"""Tests for saving a manual-sandbox session (every tool's inputs/outputs) to the cache."""

import json
from datetime import datetime

from sim_harness.store_cache import save_store_state


def test_save_store_state_writes_self_describing_json(tmp_path):
    now = datetime(2026, 7, 9, 14, 30, 5)

    path = save_store_state([], cache_dir=tmp_path, label="Happy path", process="P", now=now)

    assert path.exists() and path.parent == tmp_path
    assert path.name == "store_happy-path_20260709-143005.json"  # slugified + stamped

    payload = json.loads(path.read_text())
    # The saved content is tool inputs/outputs — NOT an entity store.
    assert "store" not in payload
    assert payload["tool_calls"] == {}
    assert payload["process"] == "P"
    assert payload["environment"] == "Happy path"
    assert payload["saved_at"] == "2026-07-09T14:30:05"


def test_save_store_state_groups_tool_calls_by_tool(tmp_path):
    # Call log is newest-first, as the manual sandbox stores it.
    calls = [
        {"tool": "AuthenticateUser", "input": {"username": "u1", "password": "p1", "otp": "o1"},
         "output": {"authenticated": True, "session_token": "tok"}, "is_error": False},
        {"tool": "issue_refund", "input": {"order_id": "ORD-1", "amount": 50},
         "output": {"refund_id": "REF-1"}, "is_error": False},
        {"tool": "AuthenticateUser", "input": {"username": "u0", "password": "bad", "otp": "o0"},
         "output": {"authenticated": False}, "is_error": False},
    ]
    now = datetime(2026, 7, 14, 15, 7, 2)

    path = save_store_state(calls, cache_dir=tmp_path, label="manual", now=now)

    tc = json.loads(path.read_text())["tool_calls"]
    # Grouped by tool: one category per tool, each holding its calls in call order.
    assert set(tc) == {"AuthenticateUser", "issue_refund"}
    assert len(tc["AuthenticateUser"]) == 2 and len(tc["issue_refund"]) == 1
    # Each call is a FLAT object: the tool name, then its field values (input + output merged).
    # Reversed to chronological order: the failed attempt (u0) is first.
    assert tc["AuthenticateUser"][0] == {
        "username": "u0", "password": "bad", "otp": "o0", "authenticated": False}
    assert tc["AuthenticateUser"][1] == {
        "username": "u1", "password": "p1", "otp": "o1",
        "authenticated": True, "session_token": "tok"}
    assert tc["issue_refund"][0] == {"order_id": "ORD-1", "amount": 50, "refund_id": "REF-1"}


def test_save_store_state_tool_calls_default_empty(tmp_path):
    now = datetime(2026, 7, 14, 15, 7, 2)
    path = save_store_state(cache_dir=tmp_path, label="x", now=now)
    # Omitting calls yields an empty object, so the key is always present and self-describing.
    assert json.loads(path.read_text())["tool_calls"] == {}


def test_save_store_state_label_slug_is_filesystem_safe(tmp_path):
    now = datetime(2026, 7, 9, 14, 30, 5)
    path = save_store_state(cache_dir=tmp_path, label="None (plain PD — no seed)", now=now)
    # No spaces / slashes / punctuation leak into the filename.
    assert path.name == "store_none-plain-pd-no-seed_20260709-143005.json"


def test_save_store_state_distinct_files_per_label(tmp_path):
    now = datetime(2026, 7, 9, 14, 30, 5)
    a = save_store_state(cache_dir=tmp_path, label="alpha", now=now)
    b = save_store_state(cache_dir=tmp_path, label="beta", now=now)
    assert a != b and a.exists() and b.exists()


def test_save_store_state_creates_missing_cache_dir(tmp_path):
    target = tmp_path / "cache" / "nested"
    now = datetime(2026, 7, 9, 14, 30, 5)
    path = save_store_state(cache_dir=target, label="x", now=now)
    assert path.exists() and path.parent == target
