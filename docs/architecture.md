# Architecture Specification: Customer Support Intelligence Agent

**Version**: 1.0.0
**Date**: 2026-03-16
**Status**: Approved for implementation

---

## Table of Contents

1. [System Overview](#1-system-overview)
2. [Project Structure](#2-project-structure)
3. [Tech Stack](#3-tech-stack)
4. [Data Models](#4-data-models)
5. [Component Architecture](#5-component-architecture)
6. [API Schema and Data Flow](#6-api-schema-and-data-flow)
7. [Database and Storage](#7-database-and-storage)
8. [Observability Architecture](#8-observability-architecture)
9. [Evaluation Framework](#9-evaluation-framework)
10. [Production Deployment](#10-production-deployment)
11. [GPU Optimization Patterns](#11-gpu-optimization-patterns)
12. [Configuration and Environment](#12-configuration-and-environment)
13. [Dependency Specification](#13-dependency-specification)
14. [Error Handling Strategy](#14-error-handling-strategy)
15. [Security Considerations](#15-security-considerations)
16. [Implementation Notes for Engineering Agent](#16-implementation-notes-for-engineering-agent)

---

## 1. System Overview

### 1.1 Purpose

The Customer Support Intelligence Agent is a Python-based AI system that processes support tickets through a four-stage pipeline: intent classification, knowledge base retrieval, response drafting, and conditional escalation. Every stage is traced via LangSmith. The system supports offline evaluation experiments and online (real-time) evaluation in production.

### 1.2 High-Level Architecture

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

### 1.3 Agent Loop Sequence

```
1. RECEIVE ticket (SupportTicket)
2. TRACE  open root span via LangSmith
3. CALL   Anthropic API with tools=[classify_intent, search_knowledge_base,
          draft_response, escalate_ticket]
4. LOOP   process tool_use responses:
   a. Execute requested tool
   b. Return tool_result to Anthropic
   c. Continue until model emits final text (end_turn)
5. PARSE  final AgentResponse from model output
6. EMIT   online evaluation (async, non-blocking)
7. CLOSE  root span with metadata
8. RETURN AgentResponse
```

The agent delegates orchestration to the Anthropic tool_use loop. The model decides which tools to call and in what order. The agent code simply executes the requested tools and feeds results back. This keeps the agent logic minimal and the model in control of reasoning.

---

## 2. Project Structure

```
customer-support-agent/
├── src/
│   └── agent/
│       ├── __init__.py          # Package init, version export
│       ├── core.py              # CustomerSupportAgent class
│       ├── tools.py             # Tool definitions and implementations
│       ├── prompts.py           # System prompts (versioned strings)
│       ├── config.py            # AgentConfig, environment management
│       ├── observability.py     # LangSmith tracing decorators and helpers
│       ├── analysis.py          # Trace querying and CLI reporting
│       ├── insights.py          # Meta-agent for failure analysis
│       ├── online_evals.py      # Async real-time evaluators
│       └── automations.py       # Webhook handlers and scheduled actions
├── evals/
│   ├── __init__.py
│   ├── datasets.py              # LangSmith dataset creation with 20 tickets
│   ├── evaluators.py            # Code-based, LLM-judge, pairwise evaluators
│   └── run_evals.py             # CLI evaluation runner
├── scripts/
│   ├── create_dataset.py        # Seed LangSmith datasets from CLI
│   └── run_agent.py             # Main CLI entry point
├── tests/
│   ├── __init__.py
│   ├── test_agent.py            # Agent integration tests
│   ├── test_tools.py            # Tool unit tests
│   └── test_evaluators.py       # Evaluator unit tests
├── docs/
│   ├── architecture.md          # This file
│   ├── module1_observability.md # Observability deep-dive
│   ├── module2_evals.md         # Evaluation framework deep-dive
│   └── module3_production.md    # Production deployment deep-dive
├── .env.example                 # Template for required environment variables
├── .gitignore
├── pyproject.toml               # Project metadata and dependencies
├── Dockerfile                   # Production container
└── README.md                    # Getting started guide
```

---

## 3. Tech Stack

| Layer | Technology | Rationale |
|-------|-----------|-----------|
| Language | Python 3.11+ | Async support, type hints, ecosystem maturity |
| LLM (main agent) | Anthropic claude-3-5-sonnet | Best reasoning for tool orchestration |
| LLM (judge/insights) | Anthropic claude-3-5-haiku | Cost-effective for scoring and analysis |
| Observability | LangSmith SDK (langsmith >= 0.1.0) | Native tracing, datasets, experiments |
| Data Validation | Pydantic v2 (>= 2.0.0) | Runtime validation, JSON schema generation |
| HTTP Client | httpx (>= 0.27.0) | Async support, connection pooling |
| CLI | Typer (>= 0.12.0) + Rich (>= 13.0.0) | Declarative CLI with rich terminal output |
| Testing | pytest (>= 8.0.0) + pytest-asyncio (>= 0.23.0) | Async test support |
| Environment | python-dotenv (>= 1.0.0) | .env file loading |
| Deployment | Docker | Reproducible builds |

---

## 4. Data Models

All models use Pydantic v2 BaseModel. Every model must be defined in a single `src/agent/models.py` file (add this to the project structure) and imported where needed. This keeps validation logic centralized.

### 4.1 SupportTicket

```python
class SupportTicket(BaseModel):
    """Inbound customer support ticket."""
    id: str = Field(default_factory=lambda: str(uuid4()))
    text: str = Field(..., min_length=1, max_length=5000)
    customer_id: str | None = None
    channel: Literal["email", "chat", "api"] = "api"
    priority: Literal["low", "medium", "high"] | None = None
    created_at: datetime = Field(default_factory=datetime.utcnow)
    metadata: dict[str, Any] = Field(default_factory=dict)
```

### 4.2 AgentResponse

```python
class AgentResponse(BaseModel):
    """Complete agent output for a single ticket."""
    ticket_id: str
    response_text: str
    intent: Literal["billing", "technical", "general", "escalation"]
    confidence: float = Field(ge=0.0, le=1.0)
    tools_used: list[str] = Field(default_factory=list)
    knowledge_articles: list[str] = Field(default_factory=list)
    escalated: bool = False
    escalation_reason: str | None = None
    trace_id: str | None = None
    latency_ms: float | None = None
    model: str = "claude-3-5-sonnet-20241022"
    created_at: datetime = Field(default_factory=datetime.utcnow)
```

### 4.3 ToolResult

```python
class ToolResult(BaseModel):
    """Standardized result from any tool invocation."""
    tool_name: str
    success: bool
    data: dict[str, Any] = Field(default_factory=dict)
    error: str | None = None
    latency_ms: float | None = None
```

### 4.4 EvaluationResult

```python
class EvaluationResult(BaseModel):
    """Result from a single evaluator on a single example."""
    key: str          # e.g., "intent_match", "empathy", "completeness"
    score: float = Field(ge=0.0, le=1.0)
    reasoning: str | None = None
    evaluator_type: Literal["code", "llm_judge", "pairwise"]
```

### 4.5 PairwiseEvaluationResult

```python
class PairwiseEvaluationResult(BaseModel):
    """Result from a pairwise (A/B) comparison."""
    key: str = "pairwise_preference"
    winner: Literal["A", "B", "tie"]
    score_a: float = Field(ge=0.0, le=1.0)
    score_b: float = Field(ge=0.0, le=1.0)
    reasoning: str
    position_randomized: bool = True
```

### 4.6 RunStats

```python
class RunStats(BaseModel):
    """Aggregated statistics from LangSmith trace analysis."""
    total_runs: int
    success_rate: float = Field(ge=0.0, le=1.0)
    latency_p50_ms: float
    latency_p95_ms: float
    latency_p99_ms: float
    avg_tools_per_run: float
    tool_breakdown: dict[str, int]   # tool_name -> invocation count
    error_patterns: list[dict[str, Any]] = Field(default_factory=list)
    time_range_start: datetime | None = None
    time_range_end: datetime | None = None
```

### 4.7 AgentConfig

```python
class AgentConfig(BaseModel):
    """Runtime configuration for the agent."""
    environment: Literal["dev", "staging", "prod"] = "dev"
    main_model: str = "claude-3-5-sonnet-20241022"
    judge_model: str = "claude-3-5-haiku-20241022"
    max_tokens: int = 1024
    temperature: float = 0.0
    rate_limit_rpm: int = 50          # requests per minute
    rate_limit_tpm: int = 40000       # tokens per minute
    cache_enabled: bool = True
    cache_ttl_seconds: int = 3600
    tracing_enabled: bool = True
    tracing_sample_rate: float = 1.0  # 1.0 = trace everything
    online_evals_enabled: bool = True
    log_level: Literal["DEBUG", "INFO", "WARNING", "ERROR"] = "INFO"
    langsmith_project: str = "customer-support-agent"
```

### 4.8 KnowledgeArticle

```python
class KnowledgeArticle(BaseModel):
    """A single knowledge base article."""
    id: str
    title: str
    content: str
    category: Literal["billing", "technical", "general", "policy"]
    tags: list[str] = Field(default_factory=list)
```

---

## 5. Component Architecture

### 5.1 Agent Core (`src/agent/core.py`)

**Class**: `CustomerSupportAgent`

**Responsibilities**:
- Initialize Anthropic client, LangSmith client, and configuration.
- Execute the full agent loop using Anthropic tool_use.
- Parse final model output into AgentResponse.
- Fire online evaluations asynchronously.

**Key Methods**:

```
class CustomerSupportAgent:
    def __init__(self, config: AgentConfig | None = None)
    async def process_ticket(self, ticket: SupportTicket) -> AgentResponse
    async def _execute_tool(self, tool_name: str, tool_input: dict) -> ToolResult
    async def _run_agent_loop(self, ticket: SupportTicket) -> tuple[str, list[str]]
    def _build_messages(self, ticket: SupportTicket) -> list[dict]
    def _parse_response(self, content: str, tools_used: list[str], ...) -> AgentResponse
```

**Implementation Details**:

1. `__init__`: Read config from environment or accept AgentConfig. Create `anthropic.AsyncAnthropic()` client. Create `langsmith.Client()`. Initialize in-memory cache (dict with TTL).

2. `process_ticket`: The main entry point. Wrapped with the `@trace_agent_run` decorator (from observability.py). Records total latency. Calls `_run_agent_loop`, constructs AgentResponse, fires online eval via `asyncio.create_task`.

3. `_run_agent_loop`: Sends messages to Anthropic with `tools` parameter. Loops on `stop_reason == "tool_use"`: extracts tool name and input from `content` blocks of type `tool_use`, calls `_execute_tool`, appends `tool_result` message, calls Anthropic again. Exits when `stop_reason == "end_turn"`.

4. `_execute_tool`: Dispatches to the correct function in tools.py. Wrapped with `@trace_tool_call`. Returns ToolResult.

5. Cache key: hash of `(ticket.text, config.main_model)`. Check cache before calling Anthropic. Store result on cache hit.

6. Rate limiting: Use a simple token bucket (asyncio.Semaphore + time tracking). Before each Anthropic call, acquire a slot. If bucket is empty, await with backoff.

**Anthropic API Call Pattern**:

```python
response = await self.client.messages.create(
    model=self.config.main_model,
    max_tokens=self.config.max_tokens,
    temperature=self.config.temperature,
    system=SYSTEM_PROMPT,
    tools=TOOL_DEFINITIONS,
    messages=messages,
)
```

### 5.2 Tools (`src/agent/tools.py`)

Each tool has two parts: (a) JSON schema for Anthropic tool_use, (b) Python implementation.

**Tool Definitions** (list of dicts passed to `tools` parameter):

#### classify_intent

```python
{
    "name": "classify_intent",
    "description": "Classify the customer's intent into one of four categories. "
                   "Call this first for every ticket.",
    "input_schema": {
        "type": "object",
        "properties": {
            "ticket_text": {
                "type": "string",
                "description": "The full text of the customer's support ticket"
            },
            "reasoning": {
                "type": "string",
                "description": "Step-by-step reasoning for the classification"
            },
            "intent": {
                "type": "string",
                "enum": ["billing", "technical", "general", "escalation"],
                "description": "The classified intent category"
            },
            "confidence": {
                "type": "number",
                "minimum": 0.0,
                "maximum": 1.0,
                "description": "Confidence score for the classification"
            }
        },
        "required": ["ticket_text", "reasoning", "intent", "confidence"]
    }
}
```

**Implementation**: Pure data extraction -- the model does the classification via its reasoning. The function validates the input, logs the classification, and returns a ToolResult with the intent and confidence.

#### search_knowledge_base

```python
{
    "name": "search_knowledge_base",
    "description": "Search the knowledge base for articles relevant to the customer's issue. "
                   "Returns the top matching articles.",
    "input_schema": {
        "type": "object",
        "properties": {
            "query": {
                "type": "string",
                "description": "Search query derived from the customer's ticket"
            },
            "intent": {
                "type": "string",
                "enum": ["billing", "technical", "general", "escalation"],
                "description": "The classified intent to filter articles"
            },
            "max_results": {
                "type": "integer",
                "default": 3,
                "description": "Maximum number of articles to return"
            }
        },
        "required": ["query", "intent"]
    }
}
```

**Implementation**: Keyword-based search over `KNOWLEDGE_BASE: list[KnowledgeArticle]` (20 hardcoded articles, defined in this file). Scoring: count keyword matches in title + content + tags, boost if category matches intent. Return top-N articles sorted by score.

The 20 knowledge base articles must cover:
- **Billing (5)**: refund policy, subscription plans, payment methods, invoice requests, billing cycle
- **Technical (5)**: password reset, API errors, integration setup, performance issues, data export
- **General (5)**: account deletion, feature requests, contact info, service status, onboarding
- **Policy (5)**: SLA terms, data privacy, acceptable use, escalation procedures, support hours

#### draft_response

```python
{
    "name": "draft_response",
    "description": "Draft a customer-facing response based on the classified intent "
                   "and retrieved knowledge base articles. The response should be "
                   "empathetic, accurate, and actionable.",
    "input_schema": {
        "type": "object",
        "properties": {
            "intent": {
                "type": "string",
                "enum": ["billing", "technical", "general", "escalation"]
            },
            "relevant_articles": {
                "type": "array",
                "items": {"type": "string"},
                "description": "Titles or IDs of relevant KB articles"
            },
            "draft": {
                "type": "string",
                "description": "The drafted customer-facing response"
            },
            "tone": {
                "type": "string",
                "enum": ["empathetic", "professional", "urgent"],
                "description": "The tone of the response"
            }
        },
        "required": ["intent", "relevant_articles", "draft", "tone"]
    }
}
```

**Implementation**: Validates the draft is non-empty, checks that referenced articles exist in the knowledge base, and returns the draft text. The actual generation is done by the model's reasoning.

#### escalate_ticket

```python
{
    "name": "escalate_ticket",
    "description": "Escalate a ticket to human review. Use this when the ticket is "
                   "ambiguous, high-risk (legal, safety), or the confidence is below 0.7.",
    "input_schema": {
        "type": "object",
        "properties": {
            "ticket_id": {
                "type": "string",
                "description": "The ticket ID to escalate"
            },
            "reason": {
                "type": "string",
                "description": "Detailed reason for escalation"
            },
            "severity": {
                "type": "string",
                "enum": ["low", "medium", "high", "critical"],
                "description": "Severity level of the escalation"
            },
            "suggested_team": {
                "type": "string",
                "enum": ["billing", "engineering", "legal", "management"],
                "description": "Suggested team to handle the escalation"
            }
        },
        "required": ["ticket_id", "reason", "severity"]
    }
}
```

**Implementation**: Logs escalation details, returns ToolResult with escalation metadata. In production, this would integrate with a ticketing system.

### 5.3 System Prompts (`src/agent/prompts.py`)

Define as module-level constants. Version them with a `PROMPT_VERSION` string.

```
PROMPT_VERSION = "1.0.0"

SYSTEM_PROMPT = """You are a customer support agent for a SaaS company. Your job is to
help customers by understanding their issue, finding relevant information, and providing
a clear, empathetic response.

For every ticket, follow this process:
1. Call classify_intent to determine the customer's intent category.
2. Call search_knowledge_base with a relevant query to find helpful articles.
3. Call draft_response to compose your answer, referencing the retrieved articles.
4. If the intent is "escalation", confidence is below 0.7, or the issue involves
   legal/safety concerns, also call escalate_ticket.

Guidelines:
- Be empathetic and professional.
- Ground responses in knowledge base articles when possible.
- Never fabricate URLs, article titles, or policy details.
- If unsure, escalate rather than guess.
- Keep responses concise but complete (150-300 words).
"""
```

Also define:
- `JUDGE_SYSTEM_PROMPT`: For LLM-as-Judge evaluations (scoring accuracy, empathy, completeness).
- `PAIRWISE_JUDGE_PROMPT`: For pairwise comparisons.
- `INSIGHTS_SYSTEM_PROMPT`: For the meta-agent analyzing traces.

### 5.4 Observability (`src/agent/observability.py`)

**Dependencies**: `langsmith.Client`, `langsmith.run_trees.RunTree` (or the `@traceable` decorator from langsmith).

**Strategy**: Use LangSmith's `@traceable` decorator where possible. For cases needing manual control, use `RunTree` directly.

**Decorators**:

```python
def trace_agent_run(func):
    """Decorator for the top-level agent process_ticket method.
    Creates a root LangSmith run with:
    - run_type: "chain"
    - name: "customer_support_agent"
    - inputs: serialized SupportTicket
    - outputs: serialized AgentResponse
    - metadata: ticket_id, intent, confidence, environment, model, prompt_version
    - tags: [environment, intent]
    """
    ...

def trace_tool_call(func):
    """Decorator for individual tool executions.
    Creates a child run under the current root with:
    - run_type: "tool"
    - name: tool_name (from ToolResult)
    - inputs: tool input dict
    - outputs: serialized ToolResult
    - metadata: latency_ms
    """
    ...

def trace_llm_call(func):
    """Decorator for Anthropic API calls.
    Creates a child run with:
    - run_type: "llm"
    - name: model name
    - inputs: messages
    - outputs: response content
    - metadata: token counts, stop_reason
    """
    ...
```

**Metadata Helpers**:

```python
def build_run_metadata(
    ticket: SupportTicket,
    config: AgentConfig,
    intent: str | None = None,
    confidence: float | None = None,
) -> dict[str, Any]:
    """Build structured metadata dict for LangSmith runs."""

def get_trace_url(run_id: str, project: str) -> str:
    """Construct a LangSmith trace URL for a given run."""
```

**Context Management**: Use `contextvars` to pass the current `RunTree` through async call chains so child spans nest correctly.

### 5.5 Analysis (`src/agent/analysis.py`)

**Purpose**: Query LangSmith for completed runs, compute aggregate statistics, and render CLI reports.

**Key Functions**:

```python
async def fetch_runs(
    client: langsmith.Client,
    project_name: str,
    run_type: str | None = None,
    start_time: datetime | None = None,
    end_time: datetime | None = None,
    limit: int = 100,
) -> list[Run]:
    """Fetch runs from LangSmith with optional filters."""

def compute_stats(runs: list[Run]) -> RunStats:
    """Compute RunStats from a list of LangSmith Run objects.
    - Latency percentiles via numpy-free manual calculation (sorted list, index lookup).
    - Tool breakdown by counting child runs of type "tool".
    - Error patterns by grouping runs with error status.
    """

def render_report(stats: RunStats) -> None:
    """Render a Rich table/panel to the terminal with:
    - Summary stats (total runs, success rate)
    - Latency distribution (p50/p95/p99)
    - Tool usage breakdown (bar chart via Rich)
    - Top error patterns
    """
```

**CLI Integration**: Expose via Typer in `scripts/run_agent.py`:
```
python scripts/run_agent.py analyze --project "customer-support-agent" --last 24h
```

### 5.6 Insights Agent (`src/agent/insights.py`)

**Purpose**: A meta-agent that analyzes LangSmith traces to identify failure patterns and suggest improvements.

**Design**:

```python
class InsightsAgent:
    def __init__(self, config: AgentConfig):
        # Uses config.judge_model (haiku) for cost efficiency
        ...

    async def analyze_failures(
        self,
        project_name: str,
        time_range_hours: int = 24,
    ) -> InsightsReport:
        """
        1. Fetch all runs from LangSmith for the given project/time range.
        2. Filter to runs with errors or low confidence (< 0.7).
        3. Group by error type / intent category.
        4. For each group, send representative examples to haiku with
           INSIGHTS_SYSTEM_PROMPT asking for:
           - Root cause hypothesis
           - Suggested prompt modifications
           - Suggested tool schema changes
        5. Return InsightsReport with findings.
        """

    async def suggest_prompt_improvements(
        self,
        current_prompt: str,
        failure_examples: list[dict],
    ) -> list[str]:
        """Ask haiku to suggest specific prompt edits based on failure examples."""
```

**Data Model**:

```python
class InsightsReport(BaseModel):
    analyzed_runs: int
    failure_count: int
    patterns: list[FailurePattern]
    prompt_suggestions: list[str]
    generated_at: datetime

class FailurePattern(BaseModel):
    category: str
    count: int
    representative_example: dict[str, Any]
    root_cause: str
    suggestion: str
```

### 5.7 Online Evaluations (`src/agent/online_evals.py`)

**Purpose**: Run lightweight, code-based evaluations on every production request without blocking the response.

**Design Principles**:
- Only code-based evaluators (no LLM calls) to keep latency near zero.
- Fire-and-forget via `asyncio.create_task`.
- Results posted back to LangSmith as feedback on the run.

**Evaluators for Online Use**:

```python
async def evaluate_online(
    client: langsmith.Client,
    run_id: str,
    ticket: SupportTicket,
    response: AgentResponse,
) -> None:
    """Run all online evaluators and post feedback to LangSmith.
    Called as: asyncio.create_task(evaluate_online(...))
    """

def check_response_length(response: AgentResponse) -> EvaluationResult:
    """Score 1.0 if 50 <= word_count <= 500, else 0.0."""

def check_no_hallucinated_links(response: AgentResponse) -> EvaluationResult:
    """Score 1.0 if response contains no URLs, else 0.0.
    (Our KB articles do not contain URLs, so any URL is hallucinated.)"""

def check_intent_present(response: AgentResponse) -> EvaluationResult:
    """Score 1.0 if intent field is populated and valid, else 0.0."""

def check_escalation_consistency(response: AgentResponse) -> EvaluationResult:
    """Score 1.0 if escalated==True implies intent=='escalation' or confidence<0.7."""
```

**Posting Feedback**: Use `client.create_feedback(run_id=run_id, key=result.key, score=result.score, comment=result.reasoning)`.

### 5.8 Automations (`src/agent/automations.py`)

**Purpose**: Event-driven actions triggered by LangSmith data or scheduled intervals.

**Components**:

```python
class AutomationManager:
    def __init__(self, config: AgentConfig, langsmith_client: langsmith.Client):
        ...

    async def handle_low_score_alert(
        self,
        run_id: str,
        score: float,
        threshold: float = 0.5,
    ) -> None:
        """When an online eval score drops below threshold:
        1. Log a structured warning.
        2. Send alert (print to console in v1, webhook in future).
        3. Auto-add the (input, output) to a 'needs-review' LangSmith dataset.
        """

    async def auto_annotate_run(
        self,
        run_id: str,
        annotations: dict[str, Any],
    ) -> None:
        """Attach structured annotations to a LangSmith run.
        Used for tagging runs with review status, corrected labels, etc.
        """

    async def expand_dataset(
        self,
        dataset_name: str,
        ticket: SupportTicket,
        response: AgentResponse,
        ground_truth: dict[str, Any] | None = None,
    ) -> None:
        """Add a (ticket, response) pair to a LangSmith dataset.
        Used to grow the evaluation dataset from production traffic.
        """

    async def generate_weekly_digest(
        self,
        project_name: str,
    ) -> str:
        """Compute weekly stats and format a digest report.
        In production, this would be sent via email or Slack.
        """
```

---

## 6. API Schema and Data Flow

### 6.1 CLI Interface (Typer)

The main CLI is defined in `scripts/run_agent.py`:

```
Commands:
  run       Process a single ticket
  batch     Process multiple tickets from a JSON file
  analyze   Generate performance report from LangSmith traces
  insights  Run the insights meta-agent

Options for 'run':
  --ticket TEXT        Ticket text (required)
  --customer-id TEXT   Optional customer ID
  --channel TEXT       Channel: email|chat|api (default: api)
  --env TEXT           Environment: dev|staging|prod (default: dev)
  --no-cache           Disable response caching
  --verbose            Enable debug logging

Options for 'analyze':
  --project TEXT       LangSmith project name
  --last TEXT          Time range: "1h", "24h", "7d" (default: 24h)
  --format TEXT        Output format: table|json (default: table)
```

The evaluation CLI is in `evals/run_evals.py`:

```
Commands:
  run       Run evaluation experiment
  compare   Compare two experiments

Options for 'run':
  --experiment-name TEXT   Name for this experiment run (required)
  --dataset TEXT           LangSmith dataset name (default: "customer-support-eval-v1")
  --evaluators TEXT        Comma-separated evaluator names (default: all)

Options for 'compare':
  --experiment-a TEXT      First experiment name (required)
  --experiment-b TEXT      Second experiment name (required)
  --pairwise              Run pairwise comparison
```

### 6.2 Internal Data Flow

```
Input: SupportTicket
  |
  v
CustomerSupportAgent.process_ticket(ticket)
  |
  +---> [Cache check] --hit--> return cached AgentResponse
  |         |
  |        miss
  |         |
  +---> [Rate limit check] --blocked--> await + retry
  |         |
  |       allowed
  |         |
  +---> [Anthropic API call #1] messages + tools
  |         |
  |     stop_reason == "tool_use"
  |         |
  +---> [Tool dispatch] classify_intent
  |         |
  +---> [Anthropic API call #2] tool_result + continue
  |         |
  |     stop_reason == "tool_use"
  |         |
  +---> [Tool dispatch] search_knowledge_base
  |         |
  +---> [Anthropic API call #3] tool_result + continue
  |         |
  |     stop_reason == "tool_use"
  |         |
  +---> [Tool dispatch] draft_response
  |         |
  +---> [Anthropic API call #4] tool_result + continue
  |         |
  |     (optional) stop_reason == "tool_use"
  |         |
  +---> [Tool dispatch] escalate_ticket (conditional)
  |         |
  +---> [Anthropic API call #5] tool_result + continue
  |         |
  |     stop_reason == "end_turn"
  |         |
  +---> [Parse AgentResponse]
  |         |
  +---> [Cache store]
  |         |
  +---> [Online eval] asyncio.create_task(evaluate_online(...))
  |         |
  v
Output: AgentResponse
```

### 6.3 LangSmith Trace Structure

Each `process_ticket` call produces this trace tree:

```
[chain] customer_support_agent (root)
  ├── [llm] claude-3-5-sonnet (API call #1)
  ├── [tool] classify_intent
  ├── [llm] claude-3-5-sonnet (API call #2)
  ├── [tool] search_knowledge_base
  ├── [llm] claude-3-5-sonnet (API call #3)
  ├── [tool] draft_response
  ├── [llm] claude-3-5-sonnet (API call #4)
  ├── [tool] escalate_ticket (optional)
  ├── [llm] claude-3-5-sonnet (API call #5, optional)
  └── [chain] online_evaluation
        ├── [evaluator] response_length
        ├── [evaluator] no_hallucinated_links
        ├── [evaluator] intent_present
        └── [evaluator] escalation_consistency
```

### 6.4 Docker Health Check Endpoint

For containerized deployment, expose a minimal health check. This does not need a full web framework. Use a simple `http.server` or `httpx`-based approach in a background thread:

```
GET /health -> 200 {"status": "healthy", "version": "1.0.0", "environment": "prod"}
```

This is secondary to the CLI interface. Implement as a lightweight background HTTP server started when `--serve` flag is passed to the run script.

---

## 7. Database and Storage

### 7.1 Storage Strategy

This system uses **no persistent database** in v1. All storage is handled by:

1. **LangSmith** (cloud): Traces, datasets, experiments, feedback.
2. **In-memory** (local): Knowledge base articles, response cache, rate limit state.

### 7.2 Knowledge Base (In-Memory)

The knowledge base is a Python list of `KnowledgeArticle` objects defined directly in `src/agent/tools.py`.

**Schema** (equivalent ERD):

```
KnowledgeArticle
├── id: str (PK, e.g., "KB-001")
├── title: str
├── content: str (200-500 words)
├── category: enum(billing, technical, general, policy)
└── tags: list[str]
```

**Sample Articles** (the implementation must include all 20):

| ID | Title | Category | Tags |
|----|-------|----------|------|
| KB-001 | Refund Policy and Process | billing | [refund, return, money-back] |
| KB-002 | Subscription Plans Overview | billing | [plans, pricing, upgrade] |
| KB-003 | Payment Methods and Updates | billing | [payment, credit-card, billing] |
| KB-004 | Understanding Your Invoice | billing | [invoice, receipt, charges] |
| KB-005 | Billing Cycle and Proration | billing | [billing-cycle, proration, renewal] |
| KB-006 | Password Reset Guide | technical | [password, reset, login] |
| KB-007 | API Error Troubleshooting | technical | [api, error, 500, timeout] |
| KB-008 | Integration Setup Guide | technical | [integration, setup, webhook] |
| KB-009 | Performance Optimization | technical | [slow, performance, latency] |
| KB-010 | Data Export and Backup | technical | [export, backup, download, csv] |
| KB-011 | Account Deletion Request | general | [delete, account, gdpr] |
| KB-012 | Feature Request Process | general | [feature, request, roadmap] |
| KB-013 | Contact and Support Channels | general | [contact, support, hours] |
| KB-014 | Service Status and Incidents | general | [status, outage, incident] |
| KB-015 | Getting Started Onboarding | general | [onboarding, setup, welcome] |
| KB-016 | Service Level Agreement | policy | [sla, uptime, guarantee] |
| KB-017 | Data Privacy and GDPR | policy | [privacy, gdpr, data-protection] |
| KB-018 | Acceptable Use Policy | policy | [acceptable-use, terms, violations] |
| KB-019 | Escalation Procedures | policy | [escalation, manager, complaint] |
| KB-020 | Support Hours and Response Times | policy | [hours, response-time, availability] |

### 7.3 Response Cache (In-Memory)

```python
# Simple dict-based cache with TTL
_cache: dict[str, tuple[AgentResponse, float]] = {}  # key -> (response, expiry_timestamp)

def cache_get(key: str) -> AgentResponse | None: ...
def cache_set(key: str, response: AgentResponse, ttl: int) -> None: ...
def cache_key(text: str, model: str) -> str:
    return hashlib.sha256(f"{text}:{model}".encode()).hexdigest()
```

### 7.4 LangSmith Datasets (Cloud)

Datasets are stored in LangSmith. The `evals/datasets.py` module creates them via the LangSmith SDK.

**Dataset Schema**:

```
Dataset: "customer-support-eval-v1"
├── Example[0]
│   ├── inputs: {"ticket_text": str, "customer_id": str, "channel": str}
│   └── outputs: {"expected_intent": str, "expected_escalated": bool,
│                  "reference_response": str | None}
├── Example[1]
│   └── ...
└── Example[19]
    └── ...
```

The 20 examples must cover:
- 5 billing tickets (1 edge case: disputed charge)
- 5 technical tickets (1 edge case: data loss scenario)
- 5 general tickets (1 edge case: feature request that sounds like a complaint)
- 3 clear escalation tickets (legal threat, safety concern, executive complaint)
- 2 ambiguous tickets (could be multiple intents)

---

## 8. Observability Architecture

### 8.1 Tracing Strategy

| What | How | Run Type |
|------|-----|----------|
| Full agent invocation | `@trace_agent_run` on `process_ticket` | chain |
| Each Anthropic API call | `@trace_llm_call` wrapper around `client.messages.create` | llm |
| Each tool execution | `@trace_tool_call` on `_execute_tool` | tool |
| Online evaluations | Nested chain under root | chain |

### 8.2 Metadata Taxonomy

Every root run must include:

```python
{
    "ticket_id": str,
    "customer_id": str | None,
    "channel": str,
    "environment": str,        # dev/staging/prod
    "model": str,              # claude-3-5-sonnet-20241022
    "prompt_version": str,     # "1.0.0"
    "intent": str | None,      # populated after classification
    "confidence": float | None, # populated after classification
    "escalated": bool,
    "cache_hit": bool,
    "tools_used": list[str],
}
```

Tags on every run: `[environment, intent]` (for filtering in LangSmith UI).

### 8.3 Context Propagation

Use `contextvars.ContextVar` to store the current `RunTree` so child decorators can access the parent:

```python
_current_run: ContextVar[RunTree | None] = ContextVar("current_run", default=None)
```

The `@trace_agent_run` decorator sets this context var. Child decorators (`@trace_tool_call`, `@trace_llm_call`) read it to create nested spans.

---

## 9. Evaluation Framework

### 9.1 Dataset Creation (`evals/datasets.py`)

**Function**: `create_evaluation_dataset(client: langsmith.Client) -> Dataset`

Creates or updates the "customer-support-eval-v1" dataset with 20 examples. Uses `client.create_dataset()` and `client.create_examples()`.

Each example follows the schema in Section 7.4. The function is idempotent: if the dataset already exists, it skips creation.

### 9.2 Evaluators (`evals/evaluators.py`)

#### Code-Based Evaluators

These are deterministic and fast (no LLM calls).

```python
def intent_match(run_output: dict, example: dict) -> EvaluationResult:
    """Score 1.0 if predicted intent matches expected_intent, else 0.0."""

def response_length_check(run_output: dict, example: dict) -> EvaluationResult:
    """Score 1.0 if 50 <= word_count <= 500, else 0.0."""

def no_hallucinated_links(run_output: dict, example: dict) -> EvaluationResult:
    """Score 1.0 if no URLs in response_text, else 0.0."""

def escalation_match(run_output: dict, example: dict) -> EvaluationResult:
    """Score 1.0 if escalated matches expected_escalated, else 0.0."""
```

#### LLM-as-Judge Evaluators

These use claude-3-5-haiku to score responses.

```python
async def judge_accuracy(
    run_input: dict, run_output: dict, example: dict
) -> EvaluationResult:
    """Prompt haiku to score accuracy (0-1) of the response given
    the ticket text and reference response. Returns score + reasoning."""

async def judge_empathy(
    run_input: dict, run_output: dict, example: dict
) -> EvaluationResult:
    """Prompt haiku to score empathy (0-1). Evaluates tone, acknowledgment
    of customer frustration, and supportive language."""

async def judge_completeness(
    run_input: dict, run_output: dict, example: dict
) -> EvaluationResult:
    """Prompt haiku to score completeness (0-1). Evaluates whether the
    response addresses all aspects of the customer's issue."""
```

**Judge Prompt Template** (used for all three):

```
You are evaluating a customer support agent's response.

Ticket: {ticket_text}
Agent Response: {response_text}
Reference Response: {reference_response}

Score the response on {criterion} from 0.0 to 1.0.
- 1.0: Excellent
- 0.7: Good
- 0.5: Acceptable
- 0.3: Poor
- 0.0: Completely wrong

Respond in JSON: {"score": float, "reasoning": "..."}
```

#### Pairwise Evaluator

```python
async def pairwise_compare(
    run_input: dict,
    output_a: dict,
    output_b: dict,
    example: dict,
) -> PairwiseEvaluationResult:
    """Compare two agent responses head-to-head.
    1. Randomly assign positions (A/B) to avoid position bias.
    2. Prompt haiku with both responses.
    3. Parse winner and reasoning.
    4. Map back to original identities.
    """
```

### 9.3 Evaluation Runner (`evals/run_evals.py`)

```python
async def run_evaluation(
    experiment_name: str,
    dataset_name: str = "customer-support-eval-v1",
    evaluators: list[str] | None = None,
) -> dict:
    """
    1. Load dataset from LangSmith.
    2. For each example:
       a. Create SupportTicket from inputs.
       b. Run agent.process_ticket(ticket).
       c. Run selected evaluators on (input, output, reference).
       d. Log results to LangSmith experiment.
    3. Return aggregate scores.
    """

async def compare_experiments(
    experiment_a: str,
    experiment_b: str,
    pairwise: bool = False,
) -> None:
    """
    1. Fetch results for both experiments from LangSmith.
    2. Compute delta for each metric.
    3. If pairwise: run pairwise_compare on each example.
    4. Render comparison table via Rich.
    """
```

**LangSmith Experiment Integration**: Use `client.run_on_dataset()` or the equivalent from the LangSmith SDK to create a tracked experiment. Each evaluator result is posted as feedback on the corresponding run.

---

## 10. Production Deployment

### 10.1 Dockerfile

```dockerfile
FROM python:3.11-slim

WORKDIR /app

# Install dependencies
COPY pyproject.toml .
RUN pip install --no-cache-dir .

# Copy application code
COPY src/ src/
COPY evals/ evals/
COPY scripts/ scripts/

# Health check
HEALTHCHECK --interval=30s --timeout=5s --retries=3 \
    CMD curl -f http://localhost:8080/health || exit 1

# Default command: run agent in serve mode
CMD ["python", "scripts/run_agent.py", "serve", "--port", "8080"]
```

### 10.2 Environment Variables

```
# .env.example
ANTHROPIC_API_KEY=sk-ant-...
LANGSMITH_API_KEY=lsv2_...
LANGSMITH_PROJECT=customer-support-agent
LANGSMITH_TRACING_V2=true
AGENT_ENVIRONMENT=dev           # dev|staging|prod
AGENT_MODEL=claude-3-5-sonnet-20241022
AGENT_JUDGE_MODEL=claude-3-5-haiku-20241022
AGENT_RATE_LIMIT_RPM=50
AGENT_CACHE_ENABLED=true
AGENT_LOG_LEVEL=INFO
```

### 10.3 Structured Logging

Use Python `logging` with JSON formatter. Every log line includes:

```json
{
    "timestamp": "2026-03-16T12:00:00Z",
    "level": "INFO",
    "message": "Ticket processed",
    "ticket_id": "abc-123",
    "intent": "billing",
    "latency_ms": 2340,
    "environment": "prod",
    "trace_id": "run-xyz"
}
```

Configure via `config.py` based on `AgentConfig.log_level`.

---

## 11. GPU Optimization Patterns

While the Anthropic API is cloud-hosted (no local GPU inference), the architecture is designed for compatibility with Nvidia GPU-accelerated inference patterns in the following ways:

### 11.1 Batched Request Processing

The `batch` command in the CLI processes multiple tickets concurrently using `asyncio.gather`. This mirrors the batching pattern used in GPU inference:

```python
async def process_batch(tickets: list[SupportTicket]) -> list[AgentResponse]:
    """Process tickets concurrently with configurable concurrency limit.
    Uses asyncio.Semaphore to cap concurrent requests (analogous to GPU batch size).
    """
    semaphore = asyncio.Semaphore(config.rate_limit_rpm)
    tasks = [process_with_semaphore(semaphore, ticket) for ticket in tickets]
    return await asyncio.gather(*tasks)
```

### 11.2 Async I/O Throughout

All Anthropic API calls use `AsyncAnthropic`, and all tool executions are async. This ensures the event loop is never blocked, maximizing throughput -- the same principle that drives GPU kernel occupancy.

### 11.3 Model Serving Compatibility

If migrating from Anthropic API to self-hosted models on Nvidia GPUs (e.g., via vLLM or TensorRT-LLM):

1. The `AgentConfig.main_model` and `AgentConfig.judge_model` fields abstract the model identifier.
2. The `httpx.AsyncClient` used internally can be pointed at a local inference server by changing the base URL.
3. The tool_use JSON schema format is compatible with function-calling implementations in open-source serving frameworks.
4. Batched evaluation runs (`run_evaluation`) naturally produce parallel inference requests that benefit from GPU batching.

### 11.4 Inference-Optimized Evaluation

The evaluation framework separates code-based evaluators (zero inference cost) from LLM-judge evaluators (inference required). In a GPU-serving environment:

- Code-based evaluators run on CPU with zero GPU contention.
- LLM-judge evaluators can be batched and sent to a dedicated GPU inference endpoint.
- Online evaluations use only code-based evaluators, reserving GPU capacity for the main agent.

---

## 12. Configuration and Environment

### 12.1 Configuration Loading Order

```
1. Defaults (hardcoded in AgentConfig)
2. .env file (loaded by python-dotenv)
3. Environment variables (override .env)
4. CLI flags (override everything)
```

### 12.2 Environment-Specific Defaults

| Setting | dev | staging | prod |
|---------|-----|---------|------|
| tracing_sample_rate | 1.0 | 1.0 | 1.0 |
| cache_enabled | False | True | True |
| online_evals_enabled | False | True | True |
| log_level | DEBUG | INFO | INFO |
| rate_limit_rpm | 10 | 30 | 50 |

### 12.3 Config Initialization (`src/agent/config.py`)

```python
def load_config(
    env_override: str | None = None,
    **kwargs,
) -> AgentConfig:
    """
    1. Load .env file via dotenv.
    2. Read AGENT_* environment variables.
    3. Apply environment-specific defaults.
    4. Apply kwargs overrides.
    5. Validate with Pydantic.
    6. Return AgentConfig.
    """
```

---

## 13. Dependency Specification

### 13.1 pyproject.toml

```toml
[build-system]
requires = ["hatchling"]
build-backend = "hatchling.build"

[project]
name = "customer-support-agent"
version = "1.0.0"
description = "Production-grade Customer Support Intelligence Agent with LangSmith observability"
requires-python = ">=3.11"
dependencies = [
    "anthropic>=0.40.0",
    "langsmith>=0.1.0",
    "python-dotenv>=1.0.0",
    "pydantic>=2.0.0",
    "httpx>=0.27.0",
    "rich>=13.0.0",
    "typer>=0.12.0",
]

[project.optional-dependencies]
dev = [
    "pytest>=8.0.0",
    "pytest-asyncio>=0.23.0",
    "ruff>=0.5.0",
    "mypy>=1.10.0",
]

[project.scripts]
support-agent = "scripts.run_agent:app"

[tool.pytest.ini_options]
asyncio_mode = "auto"
testpaths = ["tests"]

[tool.ruff]
line-length = 100
target-version = "py311"

[tool.mypy]
python_version = "3.11"
strict = true
```

---

## 14. Error Handling Strategy

### 14.1 Exception Hierarchy

```python
class AgentError(Exception):
    """Base exception for all agent errors."""

class ToolExecutionError(AgentError):
    """A tool failed to execute."""

class LLMError(AgentError):
    """Anthropic API returned an error."""

class RateLimitError(LLMError):
    """Anthropic rate limit hit (429)."""

class ConfigurationError(AgentError):
    """Invalid configuration."""

class CacheError(AgentError):
    """Cache read/write failure (non-fatal)."""
```

### 14.2 Retry Strategy

| Error Type | Retry | Max Attempts | Backoff |
|-----------|-------|-------------|---------|
| RateLimitError (429) | Yes | 3 | Exponential (1s, 2s, 4s) |
| LLMError (5xx) | Yes | 2 | Linear (2s) |
| ToolExecutionError | No | 1 | N/A |
| Timeout | Yes | 2 | Linear (1s) |

Use `httpx` retry or manual async retry loop. Do not use tenacity to minimize dependencies.

### 14.3 Graceful Degradation

- If a tool fails, return a ToolResult with `success=False` and `error` message. The model can decide to retry or proceed without that tool's output.
- If all retries are exhausted, escalate the ticket automatically with `escalation_reason="system_error"`.
- Cache errors are logged but never block the main flow.

---

## 15. Security Considerations

### 15.1 API Key Management

- API keys are loaded exclusively from environment variables, never hardcoded.
- The `.gitignore` must include `.env`, `*.key`, and `*.pem`.
- The `.env.example` contains placeholder values only.

### 15.2 Input Validation

- All ticket text is validated by Pydantic (max 5000 chars).
- Tool inputs are validated against JSON schemas before execution.
- No user input is ever used in shell commands or file paths.

### 15.3 Output Sanitization

- Agent responses are plain text only (no HTML, no executable content).
- URLs in responses are flagged by the `no_hallucinated_links` evaluator.

---

## 16. Implementation Notes for Engineering Agent

This section provides specific guidance for the engineering agent implementing this architecture.

### 16.1 Implementation Order

Implement in this exact order, testing each module before moving to the next:

1. `src/agent/models.py` -- All Pydantic models (new file, add to project structure)
2. `src/agent/config.py` -- Configuration loading
3. `src/agent/prompts.py` -- System prompts
4. `src/agent/tools.py` -- Tool schemas, implementations, and 20 KB articles
5. `src/agent/observability.py` -- Tracing decorators
6. `src/agent/core.py` -- Agent class
7. `src/agent/online_evals.py` -- Online evaluators
8. `src/agent/analysis.py` -- Trace analysis
9. `src/agent/insights.py` -- Meta-agent
10. `src/agent/automations.py` -- Automation handlers
11. `evals/datasets.py` -- Dataset creation
12. `evals/evaluators.py` -- All evaluator types
13. `evals/run_evals.py` -- Evaluation CLI
14. `scripts/run_agent.py` -- Main CLI
15. `scripts/create_dataset.py` -- Dataset seeding script
16. Tests (test_tools.py, test_agent.py, test_evaluators.py)
17. Dockerfile, .env.example, .gitignore, pyproject.toml, README.md

### 16.2 Key Implementation Constraints

- Use `anthropic.AsyncAnthropic` (not sync client) for all LLM calls.
- Use `langsmith.Client` (sync) for LangSmith operations -- it does not have a native async client. Wrap in `asyncio.to_thread()` if calling from async context.
- The `@traceable` decorator from `langsmith` can be used instead of manual `RunTree` management where it simplifies the code. Prefer `@traceable` for simple cases.
- All tool implementations must be synchronous functions (they do no I/O). The async wrapper is in `core.py._execute_tool`.
- The knowledge base search must not use any external libraries -- implement keyword matching with Python stdlib only.
- The rate limiter must use `asyncio.Semaphore` and `time.monotonic`, not external libraries.
- The cache must be a simple dict with TTL, not an external cache.
- Tests must work without API keys by mocking Anthropic and LangSmith clients.

### 16.3 File Naming and Import Conventions

- All imports should be absolute: `from agent.models import SupportTicket` (not relative).
- The `src/agent/__init__.py` should export: `CustomerSupportAgent`, `AgentConfig`, `SupportTicket`, `AgentResponse`.
- Use `__all__` in each module to declare public API.

### 16.4 Testing Strategy

- `test_tools.py`: Unit test each tool function with valid and invalid inputs. No mocks needed (tools are pure functions).
- `test_agent.py`: Integration test `process_ticket` with mocked Anthropic client. Verify the agent loop handles tool_use responses correctly, parses final output, and constructs AgentResponse.
- `test_evaluators.py`: Unit test code-based evaluators with known inputs/outputs. Mock Anthropic for LLM-judge tests.

---

**End of Architecture Specification**

This document is the single source of truth for the Customer Support Intelligence Agent. The engineering agent should implement all components described here without deviation unless a technical constraint requires it, in which case the deviation must be documented.
