"""Thin Anthropic client helpers + a validated structured-generation loop.

Everything that talks to Claude depends only on an object exposing
``messages.create(...)`` — the shape of ``anthropic.Anthropic()``. Tests inject a
fake with the same shape, so the package imports and the deterministic core runs
with no network or API key. Prompt caching is applied to the (stable) system prompt
and tool schema, so it pays off across retries and across scenarios.
"""

from __future__ import annotations

from typing import Any, Protocol, TypeVar

from pydantic import BaseModel, ValidationError

T = TypeVar("T", bound=BaseModel)


class MessagesAPI(Protocol):
    def create(self, **kwargs: Any) -> Any: ...


class LLMClient(Protocol):
    messages: MessagesAPI


def get_client(
    api_key: str | None = None,
    *,
    base_url: str | None = None,
    auth_token: str | None = None,
    default_headers: dict[str, str] | None = None,
) -> "LLMClient":
    """Construct a real Anthropic client (lazy import so offline use needs no SDK key).

    Supports a proxy/gateway that authenticates with a **Bearer token** instead of an
    ``sk-ant`` API key: pass ``base_url`` + ``auth_token`` (+ optional ``default_headers``).
    When an ``auth_token`` is supplied the ``api_key`` is deliberately NOT sent, so the SDK
    uses ``Authorization: Bearer`` rather than an ``x-api-key`` header (which such proxies
    reject with 401). With no arguments the SDK falls back to its own env-var resolution.
    """
    import anthropic

    kwargs: dict[str, Any] = {}
    if base_url:
        kwargs["base_url"] = base_url
    if default_headers:
        kwargs["default_headers"] = default_headers
    if auth_token:
        kwargs["auth_token"] = auth_token  # Bearer auth; do not also send api_key
    elif api_key:
        kwargs["api_key"] = api_key
    return anthropic.Anthropic(**kwargs)


def cached_system(text: str) -> list[dict[str, Any]]:
    """Wrap a system prompt as a single cache-eligible block."""
    return [{"type": "text", "text": text, "cache_control": {"type": "ephemeral"}}]


def cached_tool(tool: dict[str, Any]) -> dict[str, Any]:
    """Mark a tool definition cache-eligible (use on the last/only tool in the list)."""
    return {**tool, "cache_control": {"type": "ephemeral"}}


def text_of(response: Any) -> str:
    """Concatenate all text blocks of a response."""
    return "\n".join(
        b.text for b in getattr(response, "content", []) if getattr(b, "type", None) == "text"
    ).strip()


def tool_uses_of(response: Any) -> list[Any]:
    return [b for b in getattr(response, "content", []) if getattr(b, "type", None) == "tool_use"]


def extract_tool_use(response: Any, tool_name: str) -> tuple[str, dict[str, Any]] | None:
    """Return ``(tool_use_id, input)`` for the named tool block, or ``None``."""
    for block in getattr(response, "content", []):
        if getattr(block, "type", None) == "tool_use" and getattr(block, "name", None) == tool_name:
            return block.id, dict(block.input)
    return None


def serialize_content(content: Any) -> list[dict]:
    """Convert SDK content blocks back into request-shaped dicts for the next turn."""
    out: list[dict] = []
    for b in content:
        btype = getattr(b, "type", None)
        if btype == "text":
            out.append({"type": "text", "text": b.text})
        elif btype == "tool_use":
            out.append({"type": "tool_use", "id": b.id, "name": b.name, "input": dict(b.input)})
    return out


def _format_errors(exc: ValidationError) -> list[str]:
    msgs: list[str] = []
    for err in exc.errors():
        ctx_error = err.get("ctx", {}).get("error")
        violations = getattr(ctx_error, "violations", None)
        if violations:
            msgs.extend(violations)
            continue
        loc = ".".join(str(p) for p in err["loc"]) or "(root)"
        msgs.append(f"{loc}: {err['msg']}")
    return msgs


class StructuredGenerationFailed(RuntimeError):
    """Raised when generation never produced a schema-valid object within the bound."""

    def __init__(self, attempts: int, errors: list[str]) -> None:
        self.attempts = attempts
        self.errors = errors
        joined = "\n".join(f"  - {e}" for e in errors)
        super().__init__(f"Generation failed after {attempts} attempt(s). Last errors:\n{joined}")


def generate_structured(
    client: "LLMClient",
    *,
    model: str,
    system: str,
    user_message: str,
    tool_name: str,
    schema: type[T],
    tool_description: str = "Emit the result.",
    max_tokens: int = 8000,
    max_retries: int = 3,
    temperature: float | None = None,
) -> T:
    """Force a tool call whose input is validated against ``schema``, retrying on errors.

    On a validation failure the collected errors are fed back as an ``is_error``
    tool_result and the model retries. The system prompt + tool schema are stable
    across retries, so caching is effective on every attempt after the first.
    """
    tool = cached_tool(
        {
            "name": tool_name,
            "description": tool_description,
            "input_schema": schema.model_json_schema(),
        }
    )
    messages: list[dict] = [{"role": "user", "content": user_message}]
    last_errors: list[str] = []

    for attempt in range(max_retries + 1):
        create_kwargs = dict(
            model=model,
            max_tokens=max_tokens,
            system=cached_system(system),
            tools=[tool],
            tool_choice={"type": "tool", "name": tool_name},
            messages=messages,
        )
        # Omit temperature unless configured — current models reject the deprecated param.
        if temperature is not None:
            create_kwargs["temperature"] = temperature
        response = client.messages.create(**create_kwargs)
        extracted = extract_tool_use(response, tool_name)
        if extracted is None:
            last_errors = [f"model did not call {tool_name}"]
            break
        tool_use_id, raw = extracted
        try:
            return schema.model_validate(raw)
        except ValidationError as exc:
            last_errors = _format_errors(exc)
            if attempt == max_retries:
                break
            messages.append(
                {
                    "role": "assistant",
                    "content": [
                        {"type": "tool_use", "id": tool_use_id, "name": tool_name, "input": raw}
                    ],
                }
            )
            messages.append(
                {
                    "role": "user",
                    "content": [
                        {
                            "type": "tool_result",
                            "tool_use_id": tool_use_id,
                            "is_error": True,
                            "content": _retry_feedback(tool_name, last_errors),
                        }
                    ],
                }
            )

    raise StructuredGenerationFailed(attempts=max_retries + 1, errors=last_errors)


def _retry_feedback(tool_name: str, errors: list[str], limit: int = 40) -> str:
    shown = errors[:limit]
    lines = "\n".join(f"- {e}" for e in shown)
    extra = "" if len(errors) <= limit else f"\n(and {len(errors) - limit} more)"
    return (
        f"The output you emitted failed validation. Fix every issue below and call "
        f"{tool_name} again with a corrected, complete result.\n\n{lines}{extra}\n\n"
        "Remember: only schema fields are allowed, ids must use their required prefix, "
        "and every referenced id/name must be defined."
    )
