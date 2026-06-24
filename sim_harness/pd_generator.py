"""Free-text workflow description -> validated normalized PD output.

Wraps the structured-generation-with-retry loop in :mod:`sim_harness.llm`: Claude
emits a ProcessDefinition via a forced tool call, it is validated against the schema
(including referential integrity), and on failure the errors are fed back for a retry.
"""

from __future__ import annotations

from sim_harness import llm
from sim_harness.config import get_settings
from sim_harness.prompts import (
    EMIT_PD_TOOL,
    PD_SYSTEM_PROMPT,
    build_pd_user_message,
)
from sim_harness.schema import ProcessDefinition


def generate_pd(
    workflow_text: str,
    client: llm.LLMClient | None = None,
    api_key: str | None = None,
    model: str | None = None,
    max_retries: int | None = None,
) -> ProcessDefinition:
    """Generate a validated :class:`ProcessDefinition` from a free-text workflow."""
    settings = get_settings()
    client = client or llm.get_client(api_key)
    return llm.generate_structured(
        client,
        model=model or settings.pd_model,
        system=PD_SYSTEM_PROMPT,
        user_message=build_pd_user_message(workflow_text),
        tool_name=EMIT_PD_TOOL,
        schema=ProcessDefinition,
        tool_description="Emit the complete, internally consistent normalized PD output.",
        max_tokens=12000,
        max_retries=settings.pd_max_retries if max_retries is None else max_retries,
    )
