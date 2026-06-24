# Agent Simulation Harness for Process Discovery

A prototype **browser app** that tests whether an LLM agent can actually execute a
discovered business process — and whether that process is ready for automation.

You type a workflow in plain English. The harness:

1. **Synthesizes a normalized Process Discovery (PD) output** with Claude — a process
   map of ordered steps, decision points, tools, entities (with sample records), and
   skills.
2. **Builds executable simulation scenarios** — one happy path plus exception paths
   derived from the decision points and injected faults — each with a mock tool/entity
   environment, expected steps/tools, and objective success criteria.
3. **Runs a Claude agent** through each scenario in a tool-use loop against the mock
   environment, capturing a full execution trace.
4. **Scores each run** on four dimensions: task completion (programmatic), tool usage,
   process adherence, and failure handling (LLM-as-judge).
5. **Produces an automation-readiness report**: Ready / Needs work / Not ready, with a
   narrative, strengths, gaps, and missing tools/data.

```
text box ──► PD generator ──► normalized PD ──► scenario builder ──┐
(workflow)   (Claude)         (steps, tools,     (scenarios +       │
                               entities,           mock tools +     │
                               decisions)          rubric)          │
                                                                    ▼
 readiness report ◄── evaluator ◄── agent runner (tool-use loop) ◄── mock env
                     (programmatic   + execution traces             (entity store
                      + LLM judge)                                   + mock tools)
```

## Setup

Requires **Python 3.10+** (developed on 3.12).

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
cp .env.example .env        # then set ANTHROPIC_API_KEY
```

## Run

```bash
streamlit run app.py
```

This opens the app in your browser. Enter a workflow (e.g. *"Process a customer refund
request"*), then step through: **Generate PD output → Build scenarios → Run simulation
→ Evaluate → Build readiness report**. You can also paste/override the model names and
API key in the sidebar.

## Project layout

```
app.py                  Streamlit UI (the browser app)
sim_harness/
  schema.py             Pydantic models: PD output + harness models, with
                        referential-integrity validation
  config.py             Settings (models, bounds) from env / .env
  llm.py                Anthropic wrapper: prompt caching + validated structured
                        generation with retry
  prompts.py            Prompt templates + tool names
  pd_generator.py       free text -> validated ProcessDefinition
  scenario_builder.py   ProcessDefinition -> scenarios (+ PD reconciliation)
  mock_env.py           EntityStore + MockToolRegistry (deterministic, injectable faults)
  agent_runner.py       Claude tool-use loop + trace capture
  evaluator.py          4-dimension scoring
  readiness.py          aggregate -> automation-readiness report
tests/                  offline smoke tests (fake LLM client, no API calls)
```

## Tests

The deterministic core (schema, mock env, scenario reconciliation, agent loop,
evaluator, readiness) is testable offline — Claude is mocked with a fake client, so no
API key or network is needed:

```bash
pip install pytest
pytest -q
```

## Design notes

- Everything that calls Claude depends only on an object exposing `messages.create(...)`,
  so a fake client can be injected for tests and the package imports offline.
- PD generation and scenario building use a **forced tool call validated against the
  Pydantic schema**, with errors fed back for a bounded retry — including
  referential-integrity violations (every referenced id/name must resolve).
- The mock environment is **deterministic-first**: tools bound to an entity perform real
  CRUD against an in-memory store; faults are injected per-scenario to drive exception
  paths. This keeps runs reproducible.
- Conventions (Pydantic `extra="forbid"`, prefixed ids, referential-integrity
  validators, the `LLMClient` protocol, `cached_system`, and the validated-retry
  generation loop) are cross-referenced from the sibling **Agent Ready Ontology Pack
  Generator** project to stay consistent.

## Out of scope

Real enterprise integrations, production deployment, multi-agent simulation, browser/UI
automation of target systems, real customer data, and a full policy/permission engine.
