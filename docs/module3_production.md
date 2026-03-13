# Module 3: Production

## Overview

This module covers production deployment features: environment-aware configuration, rate limiting, response caching, online evaluation, the insights meta-agent, and LangSmith automations. Together these capabilities enable safe, observable, and continuously improving production operation.

## Production Architecture

```
┌─────────────────────────────────────────────────────────┐
│                    Production Agent                      │
│                                                          │
│  ┌──────────┐  ┌──────────┐  ┌───────────┐             │
│  │  Config   │  │  Rate    │  │ Response  │             │
│  │ Manager   │  │ Limiter  │  │  Cache    │             │
│  │(config.py)│  │          │  │(in-memory)│             │
│  └──────────┘  └──────────┘  └───────────┘             │
│                                                          │
│  ┌──────────────────────────────────────────┐           │
│  │        CustomerSupportAgent              │           │
│  │        (core.py)                         │           │
│  └─────────────────┬────────────────────────┘           │
│                    │                                     │
│           ┌────────┴────────┐                           │
│           ▼                 ▼                            │
│  ┌────────────────┐  ┌──────────────┐                   │
│  │  Online Evals  │  │  LangSmith   │                   │
│  │(online_evals.py│  │  Tracing     │                   │
│  │  async, fast)  │  │              │                   │
│  └───────┬────────┘  └──────────────┘                   │
│          │                                               │
│  ┌───────▼────────┐  ┌──────────────┐                   │
│  │  Automations   │  │  Insights    │                   │
│  │(automations.py)│  │  Agent       │                   │
│  │ alerts, tags   │  │(insights.py) │                   │
│  └────────────────┘  └──────────────┘                   │
└─────────────────────────────────────────────────────────┘
```

## Components

### Configuration Management (`config.py`)

Three environment presets with cascading overrides:

| Setting | Dev | Staging | Production |
|---------|-----|---------|------------|
| Cache | Off | On | On |
| Online Evals | Off | On | On |
| Log Level | DEBUG | INFO | INFO |
| Rate Limit | 10 RPM | 30 RPM | 50 RPM |
| Trace Sample Rate | 100% | 100% | 100% |

Override chain: defaults -> `.env` file -> environment variables -> CLI flags.

### Rate Limiting

- Token bucket algorithm configured per-user
- Default: 50 requests per minute (production)
- Returns 429 with retry-after header when exceeded

### Response Caching

- In-memory cache with configurable TTL (default: 3600s)
- Cache key: hash of (ticket_text, model_id)
- Reduces latency and API costs for duplicate tickets
- Cache hits are tagged in LangSmith traces

### Online Evaluations (`online_evals.py`)

Lightweight evaluators that run asynchronously after every production request:

- **Non-blocking**: Runs in a background task, no latency impact
- **Fast evaluators only**: `response_length_check`, `no_hallucinated_links`
- **Feedback loop**: Writes eval results back to LangSmith as run feedback
- **Alerting**: Triggers alerts if rolling error rate exceeds 5% over 100 requests

### Insights Agent (`insights.py`)

A meta-agent that analyses LangSmith traces to identify patterns:

1. Queries runs from a configurable time window
2. Groups failures by error type and intent category
3. Uses Claude to hypothesise root causes
4. Generates specific, actionable prompt improvement suggestions
5. Outputs an `InsightsReport` with failure patterns and suggestions

### Automations (`automations.py`)

Event-driven actions triggered by trace events:

| Automation | Trigger | Action |
|------------|---------|--------|
| Quality Alert | `llm_judge_score < 0.4` | Log critical alert |
| Auto-Annotate | Run has error | Add `needs-review` tag |
| Dataset Expansion | All eval scores > 0.95 | Add to golden dataset |
| Weekly Digest | Monday schedule | Generate insights report |

## Deployment

### Docker

Multi-stage build for minimal production image:

```bash
docker build -t customer-support-agent .
docker run -d --env-file .env -e AGENT_ENVIRONMENT=prod -p 8080:8080 customer-support-agent
```

### Health Check

```bash
curl http://localhost:8080/health
# {"status": "healthy", "version": "1.0.0", "environment": "prod"}
```

### Production Checklist

- [ ] Set `AGENT_ENVIRONMENT=prod`
- [ ] Configure `ANTHROPIC_API_KEY` and `LANGSMITH_API_KEY`
- [ ] Verify rate limits match Anthropic API quota
- [ ] Enable response caching
- [ ] Enable online evaluations
- [ ] Verify tracing is active at 100% sample rate
- [ ] Set up log aggregation for structured JSON logs
- [ ] Run `validate_production_config()` at startup
- [ ] Seed evaluation dataset: `python scripts/create_dataset.py`
- [ ] Run baseline evaluation: `python evals/run_evals.py run -n baseline`
