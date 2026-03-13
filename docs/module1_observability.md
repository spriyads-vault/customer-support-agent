# Module 1: Observability with LangSmith

## Overview

This module implements full observability for the Customer Support Intelligence Agent using LangSmith as the tracing backend. Every agent run, tool call, and LLM invocation is traced with structured metadata, enabling performance analysis, debugging, and quality monitoring.

## Architecture

```
                    ┌──────────────────────┐
                    │   trace_agent_run    │  Root span (type: chain)
                    │   (observability.py) │
                    └──────────┬───────────┘
                               │
              ┌────────────────┼────────────────┐
              │                │                │
    ┌─────────▼──────┐ ┌──────▼───────┐ ┌──────▼───────┐
    │ trace_llm_call │ │trace_tool_call│ │trace_llm_call│  Child spans
    │ (LLM type)     │ │ (tool type)  │ │ (LLM type)   │
    └────────────────┘ └──────────────┘ └──────────────┘
```

## Components

### `observability.py`

- **`get_langsmith_client()`** — Creates a configured LangSmith Client from environment variables. Returns `None` if credentials are unavailable.
- **`@trace_agent_run`** — Decorator for the top-level `process_ticket` method. Creates a root chain span encompassing the entire pipeline.
- **`@trace_tool_call`** — Decorator for individual tool executions. Creates child tool spans with timing and input/output logging.
- **`@trace_llm_call`** — Decorator for Anthropic API calls. Creates child LLM spans with message content, token usage, and stop reason.
- **`TracingContext`** — Context manager for creating nested spans manually. Uses `contextvars` for parent propagation.
- **`build_run_metadata()`** — Constructs structured metadata dicts attached to every trace.

### `analysis.py`

- **`get_run_stats()`** — Queries LangSmith for latency percentiles (p50/p95/p99), success rate, and tool usage breakdown.
- **`find_failed_runs()`** — Retrieves recent failed runs with error details for debugging.
- **`print_analysis_report()`** — Renders a Rich table with performance metrics.

## Trace Structure

Each agent run produces this span hierarchy in LangSmith:

```
customer_support_agent (chain)
├── claude-3-5-sonnet (llm)         # Intent classification call
├── classify_intent (tool)           # Tool execution
├── claude-3-5-sonnet (llm)         # KB search call
├── search_knowledge_base (tool)     # Tool execution
├── claude-3-5-sonnet (llm)         # Draft response call
├── draft_response (tool)            # Tool execution
├── claude-3-5-sonnet (llm)         # Optional: escalation call
├── escalate_ticket (tool)           # Optional: escalation
└── claude-3-5-sonnet (llm)         # Final response
```

## Metadata Attached to Traces

| Field | Description |
|-------|-------------|
| `ticket_id` | Unique ticket identifier |
| `customer_id` | Customer identifier |
| `channel` | Originating channel (email/chat/api) |
| `environment` | Runtime environment (dev/staging/prod) |
| `model` | Anthropic model used |
| `prompt_version` | Current prompt template version |
| `intent` | Classified intent (post-classification) |
| `confidence` | Classification confidence score |
| `escalated` | Whether the ticket was escalated |
| `cache_hit` | Whether the response was served from cache |
| `tools_used` | List of tools invoked |
| `latency_ms` | Total processing time |

## Configuration

Tracing is controlled by these config fields:

- `tracing_enabled` — Master toggle (default: `true`)
- `tracing_sample_rate` — Fraction of requests to trace (default: `1.0`)
- `langsmith_project` — Project name for trace grouping

## Environment Variables

| Variable | Required | Description |
|----------|----------|-------------|
| `LANGSMITH_API_KEY` | Yes | LangSmith API key |
| `LANGSMITH_PROJECT` | No | Project name (default: `customer-support-agent`) |
| `LANGSMITH_TRACING_V2` | No | Enable v2 tracing (default: `true`) |
