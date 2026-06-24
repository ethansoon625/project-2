"""Agent Simulation Harness for Process Discovery.

Turns a plain-English workflow description into a normalized Process Discovery (PD)
output, converts that into executable agent simulation scenarios with a mock tool /
entity environment, runs a Claude agent through happy- and exception-path scenarios,
scores the runs, and produces an automation-readiness report.

The package is import-clean offline: every module that talks to Claude accepts an
injected client, so the deterministic core (schema, mock env, evaluator) can be unit
tested without an API key.
"""

from __future__ import annotations

__all__ = ["__version__"]

__version__ = "0.1.0"
