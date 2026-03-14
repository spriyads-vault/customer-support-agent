# Customer Support Intelligence Agent

A production-grade AI agent that processes customer support tickets through a four-stage pipeline:
intent classification, knowledge base retrieval, response drafting, and conditional escalation.
Every stage is traced via LangSmith for full observability.

## Architecture

```
                         +---------------------+
                         |   CLI / API Entry   |
                         | (Typer / HTTP POST) |
                         +----------+----------+
                                    |
                                    v
                         +----------+----------+
                         | CustomerSupportAgent |
                         |     (core.py)        |
                         +----------+----------+
                                    |
              +---------------------+---------------------+
              |                     |                     |
              v                     v                     v
     +--------+-------+   +--------+-------+   +---------+------+
     | classify_intent|   | search_kb      |   | draft_response |
     | (tools.py)     |   | (tools.py)     |   | (tools.py)     |
     +--------+-------+   +--------+-------+   +---------+------+
              |                     |                     |
              +---------------------+---------------------+
                                    |
                                    v
                         +----------+----------+
                         | escalate_ticket     |
                         | (conditional)       |
                         +----------+----------+
                                    |
              +---------------------+---------------------+
              |                     |                     |
              v                     v                     v
     +--------+-------+   +--------+-------+   +---------+------+
     | LangSmith      |   | Online Evals   |   | Automations    |
     | Tracing        |   | (async,        |   | (webhooks,     |
     | (observability)|   |  non-blocking) |   |  alerts)       |
     +----------------+   +----------------+   +----------------+
```

## Prerequisites

- Python 3.11 or higher
- An Anthropic API key (for Claude model access)
- A LangSmith API key (for tracing and evaluation)
- Docker (optional, for containerized deployment)

## Quick Start

```bash
# 1. Clone and navigate
git clone <repo-url>
cd customer-support-agent

# 2. Create virtual environment and install
python -m venv .venv
source .venv/bin/activate
pip install -e ".[dev]"

# 3. Configure environment
cp .env.example .env
# Edit .env with your API keys

# 4. Run the agent on a single ticket
python scripts/run_agent.py run --ticket "I need a refund for my last payment"

# 5. Run the evaluation suite
python evals/run_evals.py run --experiment-name "baseline-v1"
```

## Environment Variables

| Variable | Description | Required | Default |
|----------|-------------|----------|---------|
| `ANTHROPIC_API_KEY` | Anthropic API key for Claude | Yes | -- |
| `LANGSMITH_API_KEY` | LangSmith API key for tracing | Yes | -- |
| `LANGSMITH_PROJECT` | LangSmith project name | No | `customer-support-agent` |
| `LANGSMITH_TRACING_V2` | Enable LangSmith v2 tracing | No | `true` |
| `AGENT_ENVIRONMENT` | Runtime environment | No | `dev` |
| `AGENT_MODEL` | Main agent model | No | `claude-3-5-sonnet-20241022` |
| `AGENT_JUDGE_MODEL` | Judge/insights model | No | `claude-3-5-haiku-20241022` |
| `AGENT_RATE_LIMIT_RPM` | Max requests per minute | No | `50` |
| `AGENT_CACHE_ENABLED` | Enable response caching | No | `true` |
| `AGENT_LOG_LEVEL` | Logging level | No | `INFO` |

## Running the Agent

### Single Ticket

```bash
python scripts/run_agent.py run \
  --ticket "My API integration keeps returning 500 errors" \
  --customer-id "cust-123" \
  --channel "api" \
  --env "dev"
```

### Batch Processing

```bash
python scripts/run_agent.py batch --input tickets.json --output results.json
```

### Performance Analysis

```bash
python scripts/run_agent.py analyze --project "customer-support-agent" --last "24h"
```

### Insights Agent

```bash
python scripts/run_agent.py insights --project "customer-support-agent" --last "24h"
```

## Running Evaluations

### Full Evaluation Suite

```bash
python evals/run_evals.py run --experiment-name "v1-baseline"
```

### Compare Experiments

```bash
python evals/run_evals.py compare \
  --experiment-a "v1-baseline" \
  --experiment-b "v1-improved" \
  --pairwise
```

### Seed Evaluation Dataset

```bash
python scripts/create_dataset.py
```

## LangSmith Setup

1. Create a LangSmith account at [smith.langchain.com](https://smith.langchain.com).
2. Create a new project named `customer-support-agent`.
3. Copy your API key to the `.env` file.
4. Enable tracing by setting `LANGSMITH_TRACING_V2=true`.

All agent runs, tool calls, and evaluations will appear in the LangSmith dashboard with full input/output traces, latency metrics, and evaluation scores.

## Deployment

### Docker

```bash
# Build
docker build -t customer-support-agent .

# Run
docker run -d \
  --name support-agent \
  -p 8080:8080 \
  --env-file .env \
  -e AGENT_ENVIRONMENT=prod \
  customer-support-agent
```

### Health Check

```bash
curl http://localhost:8080/health
# {"status": "healthy", "version": "1.0.0", "environment": "prod"}
```

### fly.io

```bash
# Install flyctl and authenticate
fly launch --name customer-support-agent
fly secrets set ANTHROPIC_API_KEY=sk-ant-... LANGSMITH_API_KEY=ls-...
fly secrets set AGENT_ENVIRONMENT=prod LANGSMITH_PROJECT=customer-support-agent
fly deploy
```

### Railway

```bash
# Connect your GitHub repository in Railway dashboard, then:
# 1. Add environment variables in the Railway UI
# 2. Railway auto-detects the Dockerfile and deploys
# 3. Custom domain and health checks are configured automatically
```

## Project Structure

```
customer-support-agent/
├── src/agent/           # Core agent implementation
│   ├── core.py          # CustomerSupportAgent class
│   ├── models.py        # Pydantic data models
│   ├── tools.py         # Tool definitions + mock knowledge base
│   ├── prompts.py       # Versioned system prompts
│   ├── config.py        # Configuration management
│   ├── observability.py # LangSmith tracing decorators
│   ├── analysis.py      # Trace analysis and reporting
│   ├── insights.py      # Meta-agent for failure analysis
│   ├── online_evals.py  # Real-time async evaluation
│   └── automations.py   # Event-driven automations
├── evals/               # Evaluation framework
│   ├── datasets.py      # 20-ticket evaluation dataset
│   ├── evaluators.py    # Code, LLM-judge, pairwise evaluators
│   └── run_evals.py     # Evaluation runner CLI
├── scripts/             # CLI entry points
│   ├── run_agent.py     # Main agent CLI
│   └── create_dataset.py # Dataset seeding
├── tests/               # Test suite
├── docs/                # Documentation
├── Dockerfile           # Production container
└── pyproject.toml       # Project config
```

## Contributing

1. Fork the repository.
2. Create a feature branch: `git checkout -b feature/my-feature`.
3. Install dev dependencies: `pip install -e ".[dev]"`.
4. Run tests: `pytest`.
5. Run linter: `ruff check src/ tests/ evals/`.
6. Submit a pull request.

## Licence

MIT
