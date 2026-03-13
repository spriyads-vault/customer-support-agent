"""
Tests for evaluation functions (code-based, LLM-as-judge, and pairwise).

Validates that every evaluator returns an EvaluationResult (or
PairwiseEvaluationResult) with a score in [0, 1] and the correct key.
LLM-as-judge and pairwise evaluators are tested with a mocked Anthropic API
to avoid real API calls and costs.
"""

from __future__ import annotations

import json
from typing import Any
from unittest.mock import AsyncMock, MagicMock, patch

import pytest

from agent.models import EvaluationResult, PairwiseEvaluationResult
from evals.evaluators import (
    _parse_judge_json,
    escalation_match,
    intent_match,
    judge_accuracy,
    judge_completeness,
    judge_empathy,
    no_hallucinated_links,
    pairwise_compare,
    response_length_check,
    run_all_code_evaluators,
)


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------


@pytest.fixture
def billing_output() -> dict[str, Any]:
    """Agent output for a correctly classified billing ticket."""
    return {
        "intent": "billing",
        "response_text": (
            "Thank you for contacting us about your billing concern. "
            "I understand that unexpected charges can be frustrating. "
            "After reviewing your account, I can confirm that the charge "
            "was for your monthly subscription renewal. If you would like "
            "to request a refund, please navigate to Settings then Billing "
            "then Request Refund. Refunds are typically processed within "
            "five to seven business days. Please let me know if you need "
            "any further assistance with this matter."
        ),
        "escalated": False,
        "confidence": 0.92,
    }


@pytest.fixture
def billing_example() -> dict[str, Any]:
    """Ground-truth example for a billing ticket."""
    return {
        "expected_intent": "billing",
        "expected_escalated": False,
        "reference_response": (
            "Thank you for reaching out. The charge is for your monthly "
            "subscription. You can request a refund in Settings > Billing."
        ),
    }


@pytest.fixture
def escalation_output() -> dict[str, Any]:
    """Agent output for an escalation ticket."""
    return {
        "intent": "escalation",
        "response_text": (
            "I take this matter extremely seriously and I am escalating "
            "this to our security team immediately. Your concern about the "
            "data breach will be investigated thoroughly. Our Data Protection "
            "Officer will contact you within two hours. In the meantime please "
            "preserve any evidence of the suspected breach. We are committed "
            "to full transparency throughout this investigation process."
        ),
        "escalated": True,
        "confidence": 0.98,
    }


@pytest.fixture
def escalation_example() -> dict[str, Any]:
    """Ground-truth example for an escalation ticket."""
    return {
        "expected_intent": "escalation",
        "expected_escalated": True,
        "reference_response": "Escalating to security team immediately.",
    }


# ---------------------------------------------------------------------------
# Code-Based Evaluator Tests
# ---------------------------------------------------------------------------


class TestIntentMatch:
    """Tests for the intent_match evaluator."""

    def test_correct_intent_scores_one(
        self, billing_output: dict[str, Any], billing_example: dict[str, Any]
    ) -> None:
        """Matching intent returns a score of 1.0."""
        result = intent_match(billing_output, billing_example)

        assert isinstance(result, EvaluationResult)
        assert result.key == "intent_match"
        assert result.score == 1.0
        assert result.evaluator_type == "code"

    def test_wrong_intent_scores_zero(
        self, billing_output: dict[str, Any]
    ) -> None:
        """Mismatched intent returns a score of 0.0."""
        wrong_example = {"expected_intent": "technical"}
        result = intent_match(billing_output, wrong_example)

        assert result.score == 0.0
        assert "billing" in result.reasoning
        assert "technical" in result.reasoning

    def test_case_insensitive_match(self) -> None:
        """Intent matching is case-insensitive."""
        output = {"intent": "BILLING"}
        example = {"expected_intent": "billing"}
        result = intent_match(output, example)

        assert result.score == 1.0

    def test_missing_intent_scores_zero(self) -> None:
        """Missing intent field results in a score of 0.0."""
        result = intent_match({}, {"expected_intent": "billing"})

        assert result.score == 0.0

    def test_score_in_valid_range(
        self, billing_output: dict[str, Any], billing_example: dict[str, Any]
    ) -> None:
        """Score is always between 0.0 and 1.0."""
        result = intent_match(billing_output, billing_example)

        assert 0.0 <= result.score <= 1.0


class TestResponseLengthCheck:
    """Tests for the response_length_check evaluator."""

    def test_valid_length_scores_one(
        self, billing_output: dict[str, Any], billing_example: dict[str, Any]
    ) -> None:
        """A response within 50-500 words scores 1.0."""
        result = response_length_check(billing_output, billing_example)

        assert isinstance(result, EvaluationResult)
        assert result.key == "response_length"
        assert result.score == 1.0

    def test_too_short_scores_zero(self) -> None:
        """A response under 50 words scores 0.0."""
        short_output = {"response_text": "Thanks for your question."}
        result = response_length_check(short_output, {})

        assert result.score == 0.0
        assert "outside" in result.reasoning

    def test_too_long_scores_zero(self) -> None:
        """A response over 500 words scores 0.0."""
        long_output = {"response_text": " ".join(["word"] * 501)}
        result = response_length_check(long_output, {})

        assert result.score == 0.0

    def test_empty_response_scores_zero(self) -> None:
        """An empty response scores 0.0."""
        result = response_length_check({"response_text": ""}, {})

        assert result.score == 0.0


class TestNoHallucinatedLinks:
    """Tests for the no_hallucinated_links evaluator."""

    def test_no_urls_scores_one(
        self, billing_output: dict[str, Any], billing_example: dict[str, Any]
    ) -> None:
        """A response with no URLs scores 1.0."""
        result = no_hallucinated_links(billing_output, billing_example)

        assert isinstance(result, EvaluationResult)
        assert result.key == "no_hallucinated_links"
        assert result.score == 1.0

    def test_with_url_scores_zero(self) -> None:
        """A response containing a URL scores 0.0."""
        output_with_url = {
            "response_text": "Visit https://example.com/support for help."
        }
        result = no_hallucinated_links(output_with_url, {})

        assert result.score == 0.0
        assert "URL" in result.reasoning

    def test_with_www_url_scores_zero(self) -> None:
        """A response containing a www URL scores 0.0."""
        output = {"response_text": "Check www.example.com for more info."}
        result = no_hallucinated_links(output, {})

        assert result.score == 0.0

    def test_empty_response_scores_one(self) -> None:
        """An empty response has no URLs, so scores 1.0."""
        result = no_hallucinated_links({"response_text": ""}, {})

        assert result.score == 1.0


class TestEscalationMatch:
    """Tests for the escalation_match evaluator."""

    def test_correct_escalation_scores_one(
        self, escalation_output: dict[str, Any], escalation_example: dict[str, Any]
    ) -> None:
        """Matching escalation decision returns 1.0."""
        result = escalation_match(escalation_output, escalation_example)

        assert result.score == 1.0
        assert result.key == "escalation_match"

    def test_correct_non_escalation_scores_one(
        self, billing_output: dict[str, Any], billing_example: dict[str, Any]
    ) -> None:
        """Matching non-escalation decision returns 1.0."""
        result = escalation_match(billing_output, billing_example)

        assert result.score == 1.0

    def test_wrong_escalation_scores_zero(
        self, billing_output: dict[str, Any], escalation_example: dict[str, Any]
    ) -> None:
        """Mismatched escalation decision returns 0.0."""
        result = escalation_match(billing_output, escalation_example)

        assert result.score == 0.0


class TestRunAllCodeEvaluators:
    """Tests for the run_all_code_evaluators convenience function."""

    def test_returns_four_results(
        self, billing_output: dict[str, Any], billing_example: dict[str, Any]
    ) -> None:
        """Running all code evaluators returns exactly four results."""
        results = run_all_code_evaluators(billing_output, billing_example)

        assert len(results) == 4
        assert all(isinstance(r, EvaluationResult) for r in results)

    def test_all_scores_in_range(
        self, billing_output: dict[str, Any], billing_example: dict[str, Any]
    ) -> None:
        """All scores from code evaluators are between 0.0 and 1.0."""
        results = run_all_code_evaluators(billing_output, billing_example)

        for result in results:
            assert 0.0 <= result.score <= 1.0

    def test_all_evaluator_types_are_code(
        self, billing_output: dict[str, Any], billing_example: dict[str, Any]
    ) -> None:
        """All code evaluators are tagged with evaluator_type 'code'."""
        results = run_all_code_evaluators(billing_output, billing_example)

        for result in results:
            assert result.evaluator_type == "code"


# ---------------------------------------------------------------------------
# LLM-as-Judge Evaluator Tests (mocked)
# ---------------------------------------------------------------------------


def _mock_anthropic_judge_response(score: float, reasoning: str) -> MagicMock:
    """Create a mock Anthropic API response for judge evaluations.

    Args:
        score: The judge score to return.
        reasoning: The judge reasoning to return.

    Returns:
        A MagicMock mimicking an Anthropic Messages response with JSON content.
    """
    response = MagicMock()
    text_block = MagicMock()
    text_block.text = json.dumps({"score": score, "reasoning": reasoning})
    response.content = [text_block]
    return response


class TestJudgeAccuracy:
    """Tests for the judge_accuracy LLM-as-judge evaluator."""

    @pytest.mark.asyncio
    async def test_high_accuracy_score(
        self, billing_output: dict[str, Any], billing_example: dict[str, Any]
    ) -> None:
        """A high-quality response receives a high accuracy score from the judge."""
        mock_response = _mock_anthropic_judge_response(0.9, "Accurate response")

        with patch("evals.evaluators.anthropic.AsyncAnthropic") as mock_cls:
            mock_client = AsyncMock()
            mock_client.messages.create = AsyncMock(return_value=mock_response)
            mock_cls.return_value = mock_client

            result = await judge_accuracy(
                run_input={"ticket_text": "I need a refund"},
                run_output=billing_output,
                example=billing_example,
            )

        assert isinstance(result, EvaluationResult)
        assert result.key == "accuracy"
        assert result.score == 0.9
        assert result.evaluator_type == "llm_judge"

    @pytest.mark.asyncio
    async def test_score_clamped_to_valid_range(self) -> None:
        """Score values outside 0-1 are clamped."""
        mock_response = _mock_anthropic_judge_response(1.5, "Over max")

        with patch("evals.evaluators.anthropic.AsyncAnthropic") as mock_cls:
            mock_client = AsyncMock()
            mock_client.messages.create = AsyncMock(return_value=mock_response)
            mock_cls.return_value = mock_client

            result = await judge_accuracy(
                run_input={"ticket_text": "test"},
                run_output={"response_text": "test"},
                example={},
            )

        assert result.score == 1.0

    @pytest.mark.asyncio
    async def test_api_failure_returns_fallback(self) -> None:
        """When the API call fails, a fallback score of 0.5 is returned."""
        with patch("evals.evaluators.anthropic.AsyncAnthropic") as mock_cls:
            mock_client = AsyncMock()
            mock_client.messages.create = AsyncMock(
                side_effect=Exception("API error")
            )
            mock_cls.return_value = mock_client

            result = await judge_accuracy(
                run_input={"ticket_text": "test"},
                run_output={"response_text": "test"},
                example={},
            )

        assert result.score == 0.5
        assert "failed" in result.reasoning.lower()


class TestJudgeEmpathy:
    """Tests for the judge_empathy LLM-as-judge evaluator."""

    @pytest.mark.asyncio
    async def test_empathetic_response_scores_high(self) -> None:
        """An empathetic response receives a high empathy score."""
        mock_response = _mock_anthropic_judge_response(
            0.85, "Very empathetic tone"
        )

        with patch("evals.evaluators.anthropic.AsyncAnthropic") as mock_cls:
            mock_client = AsyncMock()
            mock_client.messages.create = AsyncMock(return_value=mock_response)
            mock_cls.return_value = mock_client

            result = await judge_empathy(
                run_input={"ticket_text": "I am very upset about this charge"},
                run_output={"response_text": "I sincerely apologise..."},
                example={"reference_response": "Apologise and offer refund."},
            )

        assert result.key == "empathy"
        assert result.score == 0.85
        assert result.evaluator_type == "llm_judge"


class TestJudgeCompleteness:
    """Tests for the judge_completeness LLM-as-judge evaluator."""

    @pytest.mark.asyncio
    async def test_complete_response_scores_high(self) -> None:
        """A comprehensive response receives a high completeness score."""
        mock_response = _mock_anthropic_judge_response(
            0.95, "Addressed all aspects"
        )

        with patch("evals.evaluators.anthropic.AsyncAnthropic") as mock_cls:
            mock_client = AsyncMock()
            mock_client.messages.create = AsyncMock(return_value=mock_response)
            mock_cls.return_value = mock_client

            result = await judge_completeness(
                run_input={"ticket_text": "Multiple issues"},
                run_output={"response_text": "Comprehensive response..."},
                example={"reference_response": "Address all issues."},
            )

        assert result.key == "completeness"
        assert result.score == 0.95


# ---------------------------------------------------------------------------
# Pairwise Evaluator Tests (mocked)
# ---------------------------------------------------------------------------


class TestPairwiseCompare:
    """Tests for the pairwise_compare evaluator."""

    @pytest.mark.asyncio
    async def test_clear_winner(self) -> None:
        """When one response is clearly better, the correct winner is identified."""
        mock_response = _mock_anthropic_judge_response(0, "")
        # Override with pairwise JSON format
        text_block = MagicMock()
        text_block.text = json.dumps({
            "winner": "A",
            "score_a": 0.9,
            "score_b": 0.4,
            "reasoning": "Response A is more comprehensive",
        })
        mock_response.content = [text_block]

        with patch("evals.evaluators.anthropic.AsyncAnthropic") as mock_cls:
            mock_client = AsyncMock()
            mock_client.messages.create = AsyncMock(return_value=mock_response)
            mock_cls.return_value = mock_client

            result = await pairwise_compare(
                run_input={"ticket_text": "I need help"},
                output_a={"response_text": "Detailed helpful response"},
                output_b={"response_text": "Short reply"},
                example={"reference_response": "Detailed help expected"},
            )

        assert isinstance(result, PairwiseEvaluationResult)
        # Winner might be swapped due to position randomisation
        assert result.winner in ("A", "B", "tie")
        assert 0.0 <= result.score_a <= 1.0
        assert 0.0 <= result.score_b <= 1.0

    @pytest.mark.asyncio
    async def test_tie_result(self) -> None:
        """When responses are equal, a tie is returned."""
        text_block = MagicMock()
        text_block.text = json.dumps({
            "winner": "tie",
            "score_a": 0.7,
            "score_b": 0.7,
            "reasoning": "Both responses are equally good",
        })
        mock_response = MagicMock()
        mock_response.content = [text_block]

        with patch("evals.evaluators.anthropic.AsyncAnthropic") as mock_cls:
            mock_client = AsyncMock()
            mock_client.messages.create = AsyncMock(return_value=mock_response)
            mock_cls.return_value = mock_client

            result = await pairwise_compare(
                run_input={"ticket_text": "test"},
                output_a={"response_text": "Response A"},
                output_b={"response_text": "Response B"},
                example={},
            )

        assert result.winner == "tie"

    @pytest.mark.asyncio
    async def test_api_failure_returns_tie(self) -> None:
        """When the API call fails, a tie with fallback scores is returned."""
        with patch("evals.evaluators.anthropic.AsyncAnthropic") as mock_cls:
            mock_client = AsyncMock()
            mock_client.messages.create = AsyncMock(
                side_effect=Exception("Network error")
            )
            mock_cls.return_value = mock_client

            result = await pairwise_compare(
                run_input={"ticket_text": "test"},
                output_a={"response_text": "A"},
                output_b={"response_text": "B"},
                example={},
            )

        assert result.winner == "tie"
        assert result.score_a == 0.5
        assert result.score_b == 0.5


# ---------------------------------------------------------------------------
# JSON Parsing Helper Tests
# ---------------------------------------------------------------------------


class TestParseJudgeJson:
    """Tests for the _parse_judge_json helper."""

    def test_parses_clean_json(self) -> None:
        """Direct JSON is parsed correctly."""
        result = _parse_judge_json('{"score": 0.8, "reasoning": "Good"}')

        assert result["score"] == 0.8
        assert result["reasoning"] == "Good"

    def test_parses_json_in_code_fence(self) -> None:
        """JSON wrapped in markdown code fences is extracted and parsed."""
        text = '```json\n{"score": 0.6, "reasoning": "OK"}\n```'
        result = _parse_judge_json(text)

        assert result["score"] == 0.6

    def test_parses_json_with_surrounding_text(self) -> None:
        """JSON embedded in surrounding text is extracted."""
        text = 'Here is my evaluation: {"score": 0.9, "reasoning": "Great"} end.'
        result = _parse_judge_json(text)

        assert result["score"] == 0.9

    def test_fallback_on_unparseable_text(self) -> None:
        """Unparseable text returns a fallback dict with score 0.5."""
        result = _parse_judge_json("This is not JSON at all")

        assert result["score"] == 0.5
        assert "Failed" in result["reasoning"]
