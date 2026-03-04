"""
Pydantic data models for the Customer Support Intelligence Agent.

All models used across the system are centralised here for consistency
and single-source validation. Each model uses Pydantic v2 BaseModel with
strict field validation.
"""

from __future__ import annotations

from datetime import datetime, timezone
from typing import Any, Literal
from uuid import uuid4

from pydantic import BaseModel, Field

__all__ = [
    "SupportTicket",
    "AgentResponse",
    "ToolResult",
    "EvaluationResult",
    "PairwiseEvaluationResult",
    "RunStats",
    "AgentConfig",
    "KnowledgeArticle",
    "InsightsReport",
    "FailurePattern",
]


class SupportTicket(BaseModel):
    """Inbound customer support ticket.

    Attributes:
        id: Unique ticket identifier (auto-generated UUID).
        text: Full text of the customer's support request (1-5000 chars).
        customer_id: Optional identifier for the customer.
        channel: Originating channel for the ticket.
        priority: Optional priority level assigned by the customer or system.
        created_at: Timestamp when the ticket was created.
        metadata: Arbitrary key-value metadata attached to the ticket.
    """

    id: str = Field(default_factory=lambda: str(uuid4()))
    text: str = Field(..., min_length=1, max_length=5000)
    customer_id: str | None = None
    channel: Literal["email", "chat", "api"] = "api"
    priority: Literal["low", "medium", "high"] | None = None
    created_at: datetime = Field(default_factory=lambda: datetime.now(timezone.utc))
    metadata: dict[str, Any] = Field(default_factory=dict)


class AgentResponse(BaseModel):
    """Complete agent output for a single ticket.

    Attributes:
        ticket_id: The ID of the ticket this response addresses.
        response_text: The customer-facing response text.
        intent: Classified intent category for the ticket.
        confidence: Confidence score for the intent classification (0-1).
        tools_used: List of tool names invoked during processing.
        knowledge_articles: IDs/titles of KB articles referenced.
        escalated: Whether the ticket was escalated to human review.
        escalation_reason: Reason for escalation, if applicable.
        trace_id: LangSmith trace ID for this run.
        latency_ms: Total processing time in milliseconds.
        model: Model identifier used for the main agent.
        created_at: Timestamp when the response was generated.
    """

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
    created_at: datetime = Field(default_factory=lambda: datetime.now(timezone.utc))


class ToolResult(BaseModel):
    """Standardised result from any tool invocation.

    Every tool in the agent pipeline returns a ToolResult so that the
    agent loop can handle successes and failures uniformly.

    Attributes:
        tool_name: Name of the tool that produced this result.
        success: Whether the tool executed without error.
        data: Arbitrary result data from the tool.
        error: Error message if the tool failed.
        latency_ms: Execution time in milliseconds.
    """

    tool_name: str
    success: bool
    data: dict[str, Any] = Field(default_factory=dict)
    error: str | None = None
    latency_ms: float | None = None


class EvaluationResult(BaseModel):
    """Result from a single evaluator on a single example.

    Attributes:
        key: Evaluator name (e.g., "intent_match", "empathy", "completeness").
        score: Numeric score between 0.0 and 1.0.
        reasoning: Optional textual explanation of the score.
        evaluator_type: Category of evaluator that produced this result.
    """

    key: str
    score: float = Field(ge=0.0, le=1.0)
    reasoning: str | None = None
    evaluator_type: Literal["code", "llm_judge", "pairwise"] = "code"


class PairwiseEvaluationResult(BaseModel):
    """Result from a pairwise (A/B) comparison of two agent responses.

    Attributes:
        key: Evaluator name, typically "pairwise_preference".
        winner: Which response won ("A", "B", or "tie").
        score_a: Score assigned to response A (0-1).
        score_b: Score assigned to response B (0-1).
        reasoning: Textual explanation of the preference decision.
        position_randomized: Whether positions were randomised to reduce bias.
    """

    key: str = "pairwise_preference"
    winner: Literal["A", "B", "tie"]
    score_a: float = Field(ge=0.0, le=1.0)
    score_b: float = Field(ge=0.0, le=1.0)
    reasoning: str
    position_randomized: bool = True


class RunStats(BaseModel):
    """Aggregated statistics from LangSmith trace analysis.

    Attributes:
        total_runs: Total number of runs analysed.
        success_rate: Fraction of runs that completed successfully (0-1).
        latency_p50_ms: 50th percentile latency in milliseconds.
        latency_p95_ms: 95th percentile latency in milliseconds.
        latency_p99_ms: 99th percentile latency in milliseconds.
        avg_tools_per_run: Average number of tool calls per agent run.
        tool_breakdown: Mapping of tool name to invocation count.
        error_patterns: List of error pattern summaries.
        time_range_start: Start of the analysis time window.
        time_range_end: End of the analysis time window.
    """

    total_runs: int
    success_rate: float = Field(ge=0.0, le=1.0)
    latency_p50_ms: float
    latency_p95_ms: float
    latency_p99_ms: float
    avg_tools_per_run: float
    tool_breakdown: dict[str, int] = Field(default_factory=dict)
    error_patterns: list[dict[str, Any]] = Field(default_factory=list)
    time_range_start: datetime | None = None
    time_range_end: datetime | None = None


class KnowledgeArticle(BaseModel):
    """A single knowledge base article.

    Attributes:
        id: Unique article identifier (e.g., "KB-001").
        title: Human-readable title of the article.
        content: Full article body text (200-500 words).
        category: Topical category for filtering.
        tags: Keywords for search matching.
    """

    id: str
    title: str
    content: str
    category: Literal["billing", "technical", "general", "policy"]
    tags: list[str] = Field(default_factory=list)


class FailurePattern(BaseModel):
    """A single identified failure pattern from trace analysis.

    Attributes:
        category: High-level failure category (e.g., "low_confidence", "tool_error").
        count: Number of runs exhibiting this pattern.
        representative_example: A representative run's input/output for context.
        root_cause: Hypothesised root cause from the insights agent.
        suggestion: Suggested remediation action.
    """

    category: str
    count: int
    representative_example: dict[str, Any]
    root_cause: str
    suggestion: str


class InsightsReport(BaseModel):
    """Report generated by the insights meta-agent after analysing traces.

    Attributes:
        analyzed_runs: Total number of runs examined.
        failure_count: Number of runs flagged as failures.
        patterns: Identified failure patterns with suggested fixes.
        prompt_suggestions: Concrete prompt modification suggestions.
        generated_at: Timestamp when the report was generated.
    """

    analyzed_runs: int
    failure_count: int
    patterns: list[FailurePattern] = Field(default_factory=list)
    prompt_suggestions: list[str] = Field(default_factory=list)
    generated_at: datetime = Field(default_factory=lambda: datetime.now(timezone.utc))
