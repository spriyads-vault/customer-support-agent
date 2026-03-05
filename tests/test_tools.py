"""
Unit tests for agent tool implementations.

Tests each tool function (classify_intent, search_knowledge_base,
draft_response, escalate_ticket) with valid inputs, edge cases,
and invalid inputs. No mocks are needed since tools are pure functions.
"""

from __future__ import annotations

import pytest

from agent.tools import (
    KNOWLEDGE_BASE,
    TOOL_DEFINITIONS,
    classify_intent,
    draft_response,
    escalate_ticket,
    execute_tool,
    search_knowledge_base,
)


# ---------------------------------------------------------------------------
# classify_intent tests
# ---------------------------------------------------------------------------


class TestClassifyIntent:
    """Tests for the classify_intent tool."""

    def test_valid_billing_classification(self) -> None:
        """A valid billing intent classification returns success with correct data."""
        result = classify_intent({
            "ticket_text": "I need a refund for my subscription",
            "reasoning": "Customer is asking about money back, which is a billing issue",
            "intent": "billing",
            "confidence": 0.95,
        })

        assert result.success is True
        assert result.tool_name == "classify_intent"
        assert result.data["intent"] == "billing"
        assert result.data["confidence"] == 0.95
        assert result.latency_ms is not None
        assert result.latency_ms >= 0

    def test_valid_technical_classification(self) -> None:
        """A valid technical intent classification works correctly."""
        result = classify_intent({
            "ticket_text": "My API calls are returning 500 errors",
            "reasoning": "API errors are a technical issue",
            "intent": "technical",
            "confidence": 0.88,
        })

        assert result.success is True
        assert result.data["intent"] == "technical"
        assert result.data["confidence"] == 0.88

    def test_valid_escalation_classification(self) -> None:
        """An escalation intent classification returns the correct intent."""
        result = classify_intent({
            "ticket_text": "I am going to sue your company",
            "reasoning": "Legal threats require escalation",
            "intent": "escalation",
            "confidence": 0.99,
        })

        assert result.success is True
        assert result.data["intent"] == "escalation"

    def test_invalid_intent_returns_failure(self) -> None:
        """An unrecognised intent value causes a failure result."""
        result = classify_intent({
            "ticket_text": "test",
            "reasoning": "test",
            "intent": "unknown_category",
            "confidence": 0.5,
        })

        assert result.success is False
        assert result.error is not None
        assert "Invalid intent" in result.error

    def test_confidence_clamped_to_range(self) -> None:
        """Confidence values outside 0-1 are clamped to valid range."""
        result = classify_intent({
            "ticket_text": "test",
            "reasoning": "test",
            "intent": "general",
            "confidence": 1.5,
        })

        assert result.success is True
        assert result.data["confidence"] == 1.0

    def test_confidence_clamped_negative(self) -> None:
        """Negative confidence is clamped to 0.0."""
        result = classify_intent({
            "ticket_text": "test",
            "reasoning": "test",
            "intent": "general",
            "confidence": -0.5,
        })

        assert result.success is True
        assert result.data["confidence"] == 0.0

    def test_missing_fields_defaults(self) -> None:
        """Missing optional fields use defaults rather than crashing."""
        result = classify_intent({
            "intent": "general",
            "confidence": 0.5,
        })

        # Should still succeed since intent and confidence are present
        # and other fields default to empty strings
        assert result.success is True


# ---------------------------------------------------------------------------
# search_knowledge_base tests
# ---------------------------------------------------------------------------


class TestSearchKnowledgeBase:
    """Tests for the search_knowledge_base tool."""

    def test_billing_query_returns_billing_articles(self) -> None:
        """A billing-related query with billing intent returns billing articles."""
        result = search_knowledge_base({
            "query": "refund policy",
            "intent": "billing",
            "max_results": 3,
        })

        assert result.success is True
        articles = result.data["articles"]
        assert len(articles) > 0
        # The refund article should be among top results
        article_ids = [a["id"] for a in articles]
        assert "KB-001" in article_ids

    def test_technical_query_returns_technical_articles(self) -> None:
        """A technical query returns relevant technical articles."""
        result = search_knowledge_base({
            "query": "password reset login",
            "intent": "technical",
            "max_results": 3,
        })

        assert result.success is True
        articles = result.data["articles"]
        assert len(articles) > 0
        # Password reset article should be among results
        article_ids = [a["id"] for a in articles]
        assert "KB-006" in article_ids

    def test_max_results_limits_output(self) -> None:
        """The max_results parameter correctly limits the number of results."""
        result = search_knowledge_base({
            "query": "support help account billing",
            "intent": "general",
            "max_results": 2,
        })

        assert result.success is True
        assert len(result.data["articles"]) <= 2

    def test_empty_query_returns_failure(self) -> None:
        """An empty search query returns a failure result."""
        result = search_knowledge_base({
            "query": "",
            "intent": "general",
        })

        assert result.success is False
        assert "empty" in result.error.lower()

    def test_category_boost_for_intent(self) -> None:
        """Articles matching the intent category should rank higher."""
        # Search for "subscription" with billing intent
        billing_result = search_knowledge_base({
            "query": "subscription plans",
            "intent": "billing",
            "max_results": 5,
        })

        assert billing_result.success is True
        articles = billing_result.data["articles"]
        if len(articles) > 0:
            # Top result should be a billing article due to category boost
            assert articles[0]["category"] == "billing"

    def test_default_max_results(self) -> None:
        """When max_results is not specified, defaults to 3."""
        result = search_knowledge_base({
            "query": "account settings data privacy",
            "intent": "general",
        })

        assert result.success is True
        assert len(result.data["articles"]) <= 3

    def test_knowledge_base_has_20_articles(self) -> None:
        """The knowledge base contains exactly 20 articles."""
        assert len(KNOWLEDGE_BASE) == 20

    def test_knowledge_base_category_distribution(self) -> None:
        """Each category has exactly 5 articles."""
        from collections import Counter
        categories = Counter(a.category for a in KNOWLEDGE_BASE)
        assert categories["billing"] == 5
        assert categories["technical"] == 5
        assert categories["general"] == 5
        assert categories["policy"] == 5


# ---------------------------------------------------------------------------
# draft_response tests
# ---------------------------------------------------------------------------


class TestDraftResponse:
    """Tests for the draft_response tool."""

    def test_valid_draft_returns_success(self) -> None:
        """A valid draft with existing article references succeeds."""
        result = draft_response({
            "intent": "billing",
            "relevant_articles": ["KB-001", "KB-002"],
            "draft": "Thank you for contacting us about your refund request. "
                     "Our refund policy allows full refunds within 30 days.",
            "tone": "empathetic",
        })

        assert result.success is True
        assert result.data["word_count"] > 0
        assert "KB-001" in result.data["validated_articles"]
        assert "KB-002" in result.data["validated_articles"]

    def test_empty_draft_returns_failure(self) -> None:
        """An empty draft response causes a failure."""
        result = draft_response({
            "intent": "general",
            "relevant_articles": [],
            "draft": "",
            "tone": "professional",
        })

        assert result.success is False
        assert "empty" in result.error.lower()

    def test_unmatched_articles_tracked(self) -> None:
        """References to non-existent articles are tracked in unmatched_articles."""
        result = draft_response({
            "intent": "billing",
            "relevant_articles": ["KB-001", "NONEXISTENT"],
            "draft": "Here is your response about billing.",
            "tone": "professional",
        })

        assert result.success is True
        assert "NONEXISTENT" in result.data["unmatched_articles"]

    def test_article_title_matching(self) -> None:
        """Articles can be referenced by title (case-insensitive)."""
        result = draft_response({
            "intent": "billing",
            "relevant_articles": ["Refund Policy and Process"],
            "draft": "Based on our refund policy, you can request a refund.",
            "tone": "empathetic",
        })

        assert result.success is True
        assert "KB-001" in result.data["validated_articles"]


# ---------------------------------------------------------------------------
# escalate_ticket tests
# ---------------------------------------------------------------------------


class TestEscalateTicket:
    """Tests for the escalate_ticket tool."""

    def test_valid_escalation(self) -> None:
        """A valid escalation request returns success with correct metadata."""
        result = escalate_ticket({
            "ticket_id": "test-123",
            "reason": "Customer is threatening legal action",
            "severity": "critical",
            "suggested_team": "legal",
        })

        assert result.success is True
        assert result.data["escalated"] is True
        assert result.data["severity"] == "critical"
        assert result.data["suggested_team"] == "legal"
        assert result.data["status"] == "pending_human_review"

    def test_empty_reason_returns_failure(self) -> None:
        """An empty escalation reason causes a failure."""
        result = escalate_ticket({
            "ticket_id": "test-123",
            "reason": "",
            "severity": "medium",
        })

        assert result.success is False
        assert "empty" in result.error.lower()

    def test_invalid_severity_defaults_to_medium(self) -> None:
        """An invalid severity value defaults to medium."""
        result = escalate_ticket({
            "ticket_id": "test-123",
            "reason": "Needs review",
            "severity": "super_urgent",
        })

        assert result.success is True
        assert result.data["severity"] == "medium"

    def test_invalid_team_defaults_to_management(self) -> None:
        """An invalid suggested_team defaults to management."""
        result = escalate_ticket({
            "ticket_id": "test-123",
            "reason": "Needs review",
            "severity": "high",
            "suggested_team": "nonexistent_team",
        })

        assert result.success is True
        assert result.data["suggested_team"] == "management"


# ---------------------------------------------------------------------------
# execute_tool dispatcher tests
# ---------------------------------------------------------------------------


class TestExecuteTool:
    """Tests for the execute_tool dispatcher."""

    def test_dispatches_to_correct_tool(self) -> None:
        """execute_tool routes to the correct tool function."""
        result = execute_tool("classify_intent", {
            "ticket_text": "test",
            "reasoning": "test",
            "intent": "general",
            "confidence": 0.8,
        })

        assert result.tool_name == "classify_intent"
        assert result.success is True

    def test_unknown_tool_returns_error(self) -> None:
        """An unrecognised tool name returns a failure result."""
        result = execute_tool("nonexistent_tool", {})

        assert result.success is False
        assert "Unknown tool" in result.error


# ---------------------------------------------------------------------------
# Tool definitions schema tests
# ---------------------------------------------------------------------------


class TestToolDefinitions:
    """Tests for the TOOL_DEFINITIONS schema list."""

    def test_four_tools_defined(self) -> None:
        """Exactly four tools are defined."""
        assert len(TOOL_DEFINITIONS) == 4

    def test_all_tools_have_required_fields(self) -> None:
        """Every tool definition has name, description, and input_schema."""
        for tool_def in TOOL_DEFINITIONS:
            assert "name" in tool_def
            assert "description" in tool_def
            assert "input_schema" in tool_def
            assert tool_def["input_schema"]["type"] == "object"

    def test_tool_names_match_implementations(self) -> None:
        """Tool definition names match the execute_tool dispatch map."""
        expected_names = {
            "classify_intent",
            "search_knowledge_base",
            "draft_response",
            "escalate_ticket",
        }
        actual_names = {t["name"] for t in TOOL_DEFINITIONS}
        assert actual_names == expected_names
