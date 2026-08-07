"""Runtime configuration, loaded from environment / .env.

Mirrors the conventions of the sibling Agent-Ready Ontology project: a cached
``Settings`` object with an ``SIMHARNESS_`` env prefix and a helper to check whether
an API key is available (the Anthropic SDK reads ``ANTHROPIC_API_KEY`` itself).
"""

from __future__ import annotations

import os
from functools import lru_cache

from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_prefix="SIMHARNESS_", env_file=".env", extra="ignore")

    # Higher-quality model for generating PD output; cheaper/faster for the agent + judge.
    pd_model: str = "claude-opus-4-8"
    agent_model: str = "claude-sonnet-4-6"
    judge_model: str = "claude-sonnet-4-6"

    # Optional sampling temperature for every LLM call (agent loop, scenario generation,
    # judge, readiness narrative). Left as None by default because the current Claude models
    # (opus-4-8, sonnet-4-6) DEPRECATE the `temperature` param and reject any value with a
    # 400. When None the param is omitted entirely; set SIMHARNESS_TEMPERATURE only for an
    # older model that still accepts it. (temperature 0 reduces but never fully eliminates
    # model nondeterminism anyway.)
    temperature: float | None = None

    # Bounds.
    pd_max_retries: int = 3
    # Allow headroom for the standard ticket-open / SQL-verify / ticket-close bookkeeping
    # the agent performs around the process's own steps.
    agent_max_turns: int = 16
    default_exception_scenarios: int = 2

    def llm_available(self) -> bool:
        """Whether ANTHROPIC_API_KEY is present (read by the Anthropic SDK directly)."""
        return bool(os.environ.get("ANTHROPIC_API_KEY"))


@lru_cache
def get_settings() -> Settings:
    return Settings()
