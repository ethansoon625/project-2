"""Minimal fakes mimicking the Anthropic SDK response shape for offline tests.

The harness only depends on ``client.messages.create(...)`` returning an object with
``.content`` (a list of blocks) and ``.stop_reason``. These fakes reproduce exactly
that, so the whole pipeline runs deterministically without network or an API key.
"""

from __future__ import annotations

from typing import Any


class Block:
    def __init__(self, type: str, text: str = "", id: str = "", name: str = "", input: dict | None = None):
        self.type = type
        self.text = text
        self.id = id
        self.name = name
        self.input = input or {}


class Response:
    def __init__(self, content: list[Block], stop_reason: str):
        self.content = content
        self.stop_reason = stop_reason


class _Messages:
    def __init__(self, responses: list[Response]):
        self._responses = list(responses)
        self._i = 0

    def create(self, **kwargs: Any) -> Response:
        r = self._responses[min(self._i, len(self._responses) - 1)]
        self._i += 1
        return r


class FakeClient:
    """Replays a scripted list of responses on each ``messages.create`` call."""

    def __init__(self, responses: list[Response]):
        self.messages = _Messages(responses)


def tool_response(name: str, tool_input: dict, *, id: str = "tu_1", text: str = "") -> Response:
    content = [Block("text", text=text)] if text else []
    content.append(Block("tool_use", id=id, name=name, input=tool_input))
    return Response(content, stop_reason="tool_use")


def wrapped_tool_response(name: str, tool_input: dict, *, id: str = "tu_1", text: str = "") -> Response:
    """A `tool_call`-wrapped tool_use, as the agent now emits every tool call.

    The real tool name/args are nested under the single `tool_call` function's
    tool_name/arguments — exactly what MockToolRegistry.unwrap_call resolves."""
    return tool_response("tool_call", {"tool_name": name, "arguments": tool_input}, id=id, text=text)


def text_response(text: str) -> Response:
    return Response([Block("text", text=text)], stop_reason="end_turn")
