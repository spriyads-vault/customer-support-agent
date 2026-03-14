"""
End-to-end integration tests for the CustomerSupportAgent.

Tests the full agent loop with a mocked Anthropic API client. Verifies
that the agent correctly processes tool_use responses, constructs
AgentResponse objects, and handles error cases.
"""

from __future__ import annotations

import asyncio
import json
from typing import Any
from unittest.mock import AsyncMock, MagicMock, patch

import pytest

from agent.config import AgentConfig
from agent.core import CustomerSupportAgent, _cache, _cache_key
from agent.models import AgentResponse, SupportTicket


def _make_text_block(text: str) -> MagicMock:
    """Create a mock Anthropic TextBlock.

    Args:
        text: The text content of the block.

    Returns:
        A MagicMock mimicking an Anthropic TextBlock.
    """
    block = MagicMock()
    block.type = "text"
    block.text = text
    return block


def _make_tool_use_block(
    tool_id: str, name: str, input_data: dict[str, Any]
) -> MagicMock:
    """Create a mock Anthropic ToolUseBlock.

    Args:
        tool_id: The tool use ID.
        name: The tool name.
        input_data: The tool input arguments.

    Returns:
        A MagicMock mimicking an Anthropic ToolUseBlock.
    """
    block = MagicMock()
    block.type = "tool_use"
    block.id = tool_id
    block.name = name
    block.input = input_data
    return block


def _make_response(
    content: list[Any], stop_reason: str = "end_turn"
) -> MagicMock:
    """Create a mock Anthropic API response.

    Args:
        content: List of content blocks (text or tool_use).
        stop_reason: The stop reason for the response.

    Returns:
        A MagicMock mimicking an Anthropic Messages response.
    """
    resp = MagicMock()
    resp.content = content
    resp.stop_reason = stop_reason
    resp.usage = MagicMock()
    resp.usage.input_tokens = 100
    resp.usage.output_tokens = 50
    return resp


@pytest.fixture
def agent_config() -> AgentConfig:
    """Create a test configuration with caching and online evals disabled."""
    return AgentConfig(
        environment="dev",
        cache_enabled=False,
        online_evals_enabled=False,
        tracing_enabled=False,
        rate_limit_rpm=100,
        log_level="WARNING",
    )


@pytest.fixture
def test_ticket() -> SupportTicket:
    """Create a standard test ticket."""
    return SupportTicket(
        text="I need a refund for my last subscription payment.",
        customer_id="test-cust-001",
        channel="api",
    )


class TestCustomerSupportAgent:
    """Integration tests for the CustomerSupportAgent class."""

    @pytest.mark.asyncio
    async def test_successful_ticket_processing(
        self, agent_config: AgentConfig, test_ticket: SupportTicket
    ) -> None:
        """The agent processes a ticket through classify, search, draft, and returns a response."""
        # Build mock responses for the agent loop:
        # Call 1: model requests classify_intent
        classify_response = _make_response(
            content=[_make_tool_use_block(
                "toolu_classify_1",
                "classify_intent",
                {
                    "ticket_text": test_ticket.text,
                    "reasoning": "Customer wants money back, this is billing",
                    "intent": "billing",
                    "confidence": 0.95,
                },
            )],
            stop_reason="tool_use",
        )

        # Call 2: model requests search_knowledge_base
        search_response = _make_response(
            content=[_make_tool_use_block(
                "toolu_search_1",
                "search_knowledge_base",
                {
                    "query": "refund policy subscription",
                    "intent": "billing",
                    "max_results": 3,
                },
            )],
            stop_reason="tool_use",
        )

        # Call 3: model requests draft_response
        draft_response = _make_response(
            content=[_make_tool_use_block(
                "toolu_draft_1",
                "draft_response",
                {
                    "intent": "billing",
                    "relevant_articles": ["KB-001"],
                    "draft": (
                        "Thank you for reaching out about your refund request. "
                        "Our refund policy allows full refunds within 30 days of purchase. "
                        "To request a refund, please navigate to Settings and then Billing "
                        "and then Request Refund. Refunds are processed within 5-7 business "
                        "days and credited back to your original payment method. If you need "
                        "any further assistance, please do not hesitate to ask."
                    ),
                    "tone": "empathetic",
                },
            )],
            stop_reason="tool_use",
        )

        # Call 4: model produces final text
        final_response = _make_response(
            content=[_make_text_block(
                "I have drafted a response for the customer regarding their refund request."
            )],
            stop_reason="end_turn",
        )

        with patch("agent.core.anthropic.AsyncAnthropic") as mock_anthropic:
            mock_client = AsyncMock()
            mock_client.messages.create = AsyncMock(
                side_effect=[classify_response, search_response, draft_response, final_response]
            )
            mock_anthropic.return_value = mock_client

            agent = CustomerSupportAgent(config=agent_config)
            agent.client = mock_client

            response = await agent.process_ticket(test_ticket)

        assert isinstance(response, AgentResponse)
        assert response.ticket_id == test_ticket.id
        assert response.intent == "billing"
        assert response.confidence == 0.95
        assert "classify_intent" in response.tools_used
        assert "search_knowledge_base" in response.tools_used
        assert "draft_response" in response.tools_used
        assert response.escalated is False
        assert response.latency_ms is not None
        assert response.latency_ms > 0

    @pytest.mark.asyncio
    async def test_escalation_flow(
        self, agent_config: AgentConfig
    ) -> None:
        """The agent correctly handles escalation when the model calls escalate_ticket."""
        ticket = SupportTicket(
            text="I am going to sue your company for data breach!",
            customer_id="angry-cust",
            channel="email",
        )

        # Model classifies as escalation and then escalates
        classify_response = _make_response(
            content=[_make_tool_use_block(
                "toolu_classify_2",
                "classify_intent",
                {
                    "ticket_text": ticket.text,
                    "reasoning": "Legal threat requires escalation",
                    "intent": "escalation",
                    "confidence": 0.99,
                },
            )],
            stop_reason="tool_use",
        )

        search_response = _make_response(
            content=[_make_tool_use_block(
                "toolu_search_2",
                "search_knowledge_base",
                {"query": "data breach legal", "intent": "escalation"},
            )],
            stop_reason="tool_use",
        )

        escalate_response = _make_response(
            content=[_make_tool_use_block(
                "toolu_escalate_1",
                "escalate_ticket",
                {
                    "ticket_id": ticket.id,
                    "reason": "Customer threatening legal action over data breach",
                    "severity": "critical",
                    "suggested_team": "legal",
                },
            )],
            stop_reason="tool_use",
        )

        draft_resp = _make_response(
            content=[_make_tool_use_block(
                "toolu_draft_2",
                "draft_response",
                {
                    "intent": "escalation",
                    "relevant_articles": ["KB-017"],
                    "draft": (
                        "I take this matter very seriously. Your concern has been "
                        "immediately escalated to our security and legal team. "
                        "Our Data Protection Officer can be reached at the appropriate "
                        "contact channels. We will provide a formal response within 24 hours."
                    ),
                    "tone": "urgent",
                },
            )],
            stop_reason="tool_use",
        )

        final_response = _make_response(
            content=[_make_text_block("Ticket has been escalated to the legal team.")],
            stop_reason="end_turn",
        )

        with patch("agent.core.anthropic.AsyncAnthropic") as mock_anthropic:
            mock_client = AsyncMock()
            mock_client.messages.create = AsyncMock(
                side_effect=[
                    classify_response, search_response, escalate_response,
                    draft_resp, final_response,
                ]
            )
            mock_anthropic.return_value = mock_client

            agent = CustomerSupportAgent(config=agent_config)
            agent.client = mock_client

            response = await agent.process_ticket(ticket)

        assert response.intent == "escalation"
        assert response.escalated is True
        assert response.escalation_reason is not None
        assert "escalate_ticket" in response.tools_used

    @pytest.mark.asyncio
    async def test_error_causes_auto_escalation(
        self, agent_config: AgentConfig, test_ticket: SupportTicket
    ) -> None:
        """When the agent loop fails completely, the ticket is auto-escalated."""
        with patch("agent.core.anthropic.AsyncAnthropic") as mock_anthropic:
            mock_client = AsyncMock()
            mock_client.messages.create = AsyncMock(
                side_effect=Exception("API connection failed")
            )
            mock_anthropic.return_value = mock_client

            agent = CustomerSupportAgent(config=agent_config)
            agent.client = mock_client

            response = await agent.process_ticket(test_ticket)

        assert response.escalated is True
        assert "system_error" in (response.escalation_reason or "")
        assert response.intent == "escalation"

    @pytest.mark.asyncio
    async def test_cache_returns_stored_response(
        self, test_ticket: SupportTicket
    ) -> None:
        """When caching is enabled and a hit exists, the cached response is returned."""
        config = AgentConfig(
            environment="dev",
            cache_enabled=True,
            online_evals_enabled=False,
            tracing_enabled=False,
            rate_limit_rpm=100,
        )

        # Pre-populate cache
        key = _cache_key(test_ticket.text, config.main_model)
        cached_response = AgentResponse(
            ticket_id=test_ticket.id,
            response_text="Cached response",
            intent="billing",
            confidence=0.9,
        )

        import time
        _cache[key] = (cached_response, time.monotonic() + 3600)

        try:
            with patch("agent.core.anthropic.AsyncAnthropic") as mock_anthropic:
                mock_client = AsyncMock()
                mock_anthropic.return_value = mock_client

                agent = CustomerSupportAgent(config=config)
                agent.client = mock_client

                response = await agent.process_ticket(test_ticket)

            assert response.response_text == "Cached response"
            # API should not have been called
            mock_client.messages.create.assert_not_called()
        finally:
            # Clean up cache
            _cache.pop(key, None)

    @pytest.mark.asyncio
    async def test_build_messages_includes_ticket_details(
        self, agent_config: AgentConfig, test_ticket: SupportTicket
    ) -> None:
        """The message builder includes all ticket fields in the user message."""
        agent = CustomerSupportAgent(config=agent_config)
        messages = agent._build_messages(test_ticket)

        assert len(messages) == 1
        assert messages[0]["role"] == "user"
        content = messages[0]["content"]
        assert test_ticket.text in content
        assert test_ticket.id in content

    @pytest.mark.asyncio
    async def test_batch_processing(
        self, agent_config: AgentConfig
    ) -> None:
        """Batch processing handles multiple tickets concurrently."""
        tickets = [
            SupportTicket(text="Ticket one about billing", customer_id="c1"),
            SupportTicket(text="Ticket two about tech support", customer_id="c2"),
        ]

        # Simple final response for each ticket
        final_resp = _make_response(
            content=[_make_text_block("Here is your response.")],
            stop_reason="end_turn",
        )

        with patch("agent.core.anthropic.AsyncAnthropic") as mock_anthropic:
            mock_client = AsyncMock()
            mock_client.messages.create = AsyncMock(return_value=final_resp)
            mock_anthropic.return_value = mock_client

            agent = CustomerSupportAgent(config=agent_config)
            agent.client = mock_client

            responses = await agent.process_batch(tickets, max_concurrency=2)

        assert len(responses) == 2
        assert all(isinstance(r, AgentResponse) for r in responses)
