"""
Async online evaluation pipeline for the Customer Support Intelligence Agent.

Runs lightweight, code-based evaluations on every production request without
blocking the response. Results are posted back to LangSmith as feedback on
the corresponding run. Only code-based evaluators are used online to keep
latency near zero.
"""

from __future__ import annotations

import logging
import re
from typing import Any

from agent.models import AgentResponse, EvaluationResult, SupportTicket
from agent.observability import get_langsmith_client

__all__ = [
    "evaluate_online",
    "check_response_length",
    "check_no_hallucinated_links",
    "check_intent_present",
    "check_escalation_consistency",
]

logger = logging.getLogger("customer-support-agent")

# Regex for detecting URLs (same as in evals/evaluators.py)
_URL_PATTERN = re.compile(
    r"https?://[^\s<>\"')\]]+|www\.[^\s<>\"')\]]+",
    re.IGNORECASE,
)

# Valid intent values
_VALID_INTENTS = {"billing", "technical", "general", "escalation"}


async def evaluate_online(
    ticket: SupportTicket,
    response: AgentResponse,
) -> None:
    """Run all online evaluators and post feedback to LangSmith.

    This function is designed to be called via ``asyncio.create_task()``
    so it runs in the background without blocking the main response flow.
    All evaluators are code-based (no LLM calls) for near-zero latency.

    If the response has a trace_id, evaluation results are posted as
    feedback to the corresponding LangSmith run.

    Args:
        ticket: The original support ticket.
        response: The agent's response to evaluate.
    """
    evaluators = [
        check_response_length,
        check_no_hallucinated_links,
        check_intent_present,
        check_escalation_consistency,
    ]

    results: list[EvaluationResult] = []

    for evaluator in evaluators:
        try:
            result = evaluator(response)
            results.append(result)
        except Exception as exc:
            logger.debug(
                "Online evaluator %s failed: %s",
                evaluator.__name__,
                exc,
            )

    # Post feedback to LangSmith if trace_id is available
    if response.trace_id:
        await _post_feedback(response.trace_id, results)

    # Log a summary
    scores = {r.key: r.score for r in results}
    logger.debug(
        "Online evaluation complete for ticket %s: %s",
        response.ticket_id,
        scores,
    )

    # Check for low scores and trigger alerts
    for result in results:
        if result.score < 0.5:
            logger.warning(
                "Low online eval score for %s on ticket %s: %.2f (%s)",
                result.key,
                response.ticket_id,
                result.score,
                result.reasoning,
            )


def check_response_length(response: AgentResponse) -> EvaluationResult:
    """Check if the response length falls within acceptable bounds.

    A well-formed customer support response should be between 50 and 500
    words. Responses outside this range are likely too terse or too verbose.

    Args:
        response: The agent response to evaluate.

    Returns:
        EvaluationResult with score 1.0 if 50 <= word_count <= 500, else 0.0.
    """
    word_count = len(response.response_text.split())
    in_range = 50 <= word_count <= 500

    return EvaluationResult(
        key="response_length",
        score=1.0 if in_range else 0.0,
        reasoning=f"Word count: {word_count} ({'within' if in_range else 'outside'} 50-500 range)",
        evaluator_type="code",
    )


def check_no_hallucinated_links(response: AgentResponse) -> EvaluationResult:
    """Check that the response contains no fabricated URLs.

    The knowledge base articles do not contain URLs, so any URL appearing
    in the agent response is considered a hallucination.

    Args:
        response: The agent response to evaluate.

    Returns:
        EvaluationResult with score 1.0 if no URLs found, else 0.0.
    """
    urls_found = _URL_PATTERN.findall(response.response_text)
    has_urls = len(urls_found) > 0

    return EvaluationResult(
        key="no_hallucinated_links",
        score=0.0 if has_urls else 1.0,
        reasoning=(
            f"Found {len(urls_found)} URL(s): {urls_found[:3]}"
            if has_urls
            else "No URLs found in response"
        ),
        evaluator_type="code",
    )


def check_intent_present(response: AgentResponse) -> EvaluationResult:
    """Check that the intent field is populated with a valid value.

    The agent should always classify the intent into one of the four
    valid categories.

    Args:
        response: The agent response to evaluate.

    Returns:
        EvaluationResult with score 1.0 if intent is valid, else 0.0.
    """
    intent = response.intent
    is_valid = intent in _VALID_INTENTS

    return EvaluationResult(
        key="intent_present",
        score=1.0 if is_valid else 0.0,
        reasoning=(
            f"Intent '{intent}' is valid"
            if is_valid
            else f"Intent '{intent}' is not in {_VALID_INTENTS}"
        ),
        evaluator_type="code",
    )


def check_escalation_consistency(response: AgentResponse) -> EvaluationResult:
    """Check that escalation decisions are consistent with intent and confidence.

    If the response is marked as escalated, either the intent should be
    "escalation" or the confidence should be below 0.7. This catches cases
    where escalation is triggered without justification, or where it should
    have been triggered but was not.

    Args:
        response: The agent response to evaluate.

    Returns:
        EvaluationResult with score 1.0 if escalation is consistent, else 0.0.
    """
    if response.escalated:
        # Escalation is justified if intent is "escalation" or confidence < 0.7
        justified = response.intent == "escalation" or response.confidence < 0.7
        return EvaluationResult(
            key="escalation_consistency",
            score=1.0 if justified else 0.0,
            reasoning=(
                "Escalation justified: "
                f"intent={response.intent}, confidence={response.confidence:.2f}"
                if justified
                else (
                    f"Escalation not justified: intent={response.intent} (not 'escalation'), "
                    f"confidence={response.confidence:.2f} (>= 0.7)"
                )
            ),
            evaluator_type="code",
        )
    else:
        # Not escalated -- check that it should not have been
        # If intent is "escalation" or confidence is very low, it probably should have been
        should_escalate = response.intent == "escalation" or response.confidence < 0.5
        return EvaluationResult(
            key="escalation_consistency",
            score=0.0 if should_escalate else 1.0,
            reasoning=(
                f"Should have been escalated: intent={response.intent}, "
                f"confidence={response.confidence:.2f}"
                if should_escalate
                else (
                    "Correctly not escalated: "
                    f"intent={response.intent}, confidence={response.confidence:.2f}"
                )
            ),
            evaluator_type="code",
        )


async def _post_feedback(
    run_id: str,
    results: list[EvaluationResult],
) -> None:
    """Post evaluation results as feedback to a LangSmith run.

    Each EvaluationResult is posted as a separate feedback entry on the
    specified run, using the evaluator key as the feedback key and the
    score as the feedback score.

    Args:
        run_id: The LangSmith run ID to attach feedback to.
        results: List of evaluation results to post.
    """
    import asyncio

    client = get_langsmith_client()
    if client is None:
        logger.debug("LangSmith client not available, skipping feedback posting")
        return

    for result in results:
        try:
            await asyncio.to_thread(
                client.create_feedback,
                run_id=run_id,
                key=result.key,
                score=result.score,
                comment=result.reasoning,
            )
        except Exception as exc:
            logger.debug(
                "Failed to post feedback for %s on run %s: %s",
                result.key,
                run_id,
                exc,
            )
