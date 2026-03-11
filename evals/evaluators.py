"""
Evaluator implementations for the Customer Support Intelligence Agent.

Provides three categories of evaluators:
1. Code-based (deterministic, fast, no LLM calls): intent_match,
   response_length_check, no_hallucinated_links, escalation_match.
2. LLM-as-Judge (uses claude-3-5-haiku for scoring): judge_accuracy,
   judge_empathy, judge_completeness.
3. Pairwise (A/B comparison with position randomisation): pairwise_compare.
"""

from __future__ import annotations

import json
import logging
import random
import re
from typing import Any

import anthropic

from agent.config import AgentConfig, load_config
from agent.models import EvaluationResult, PairwiseEvaluationResult
from agent.prompts import (
    JUDGE_ACCURACY_PROMPT,
    JUDGE_COMPLETENESS_PROMPT,
    JUDGE_EMPATHY_PROMPT,
    JUDGE_SYSTEM_PROMPT,
    PAIRWISE_JUDGE_PROMPT,
)

__all__ = [
    "intent_match",
    "response_length_check",
    "no_hallucinated_links",
    "escalation_match",
    "judge_accuracy",
    "judge_empathy",
    "judge_completeness",
    "pairwise_compare",
    "run_all_judges",
    "run_all_code_evaluators",
]

logger = logging.getLogger("customer-support-agent")

# Regex for detecting URLs in response text
_URL_PATTERN = re.compile(
    r"https?://[^\s<>\"')\]]+|www\.[^\s<>\"')\]]+",
    re.IGNORECASE,
)


# ---------------------------------------------------------------------------
# Code-Based Evaluators
# ---------------------------------------------------------------------------


def intent_match(run_output: dict[str, Any], example: dict[str, Any]) -> EvaluationResult:
    """Check if the predicted intent matches the expected intent.

    Performs an exact string match between the agent's classified intent
    and the ground-truth expected intent from the evaluation dataset.

    Args:
        run_output: Agent output dict containing an "intent" field.
        example: Ground-truth dict containing an "expected_intent" field.

    Returns:
        EvaluationResult with score 1.0 (match) or 0.0 (mismatch).
    """
    predicted = run_output.get("intent", "").lower().strip()
    expected = example.get("expected_intent", "").lower().strip()

    match = predicted == expected
    score = 1.0 if match else 0.0

    return EvaluationResult(
        key="intent_match",
        score=score,
        reasoning=f"Predicted '{predicted}' vs expected '{expected}'",
        evaluator_type="code",
    )


def response_length_check(
    run_output: dict[str, Any], example: dict[str, Any]
) -> EvaluationResult:
    """Check if the response length falls within acceptable bounds.

    A good customer support response should be between 50 and 500 words:
    long enough to be helpful, short enough to be digestible.

    Args:
        run_output: Agent output dict containing a "response_text" field.
        example: Ground-truth dict (unused, kept for interface consistency).

    Returns:
        EvaluationResult with score 1.0 if 50 <= word_count <= 500, else 0.0.
    """
    response_text = run_output.get("response_text", "")
    word_count = len(response_text.split())

    in_range = 50 <= word_count <= 500
    score = 1.0 if in_range else 0.0

    return EvaluationResult(
        key="response_length",
        score=score,
        reasoning=f"Word count: {word_count} ({'within' if in_range else 'outside'} 50-500 range)",
        evaluator_type="code",
    )


def no_hallucinated_links(
    run_output: dict[str, Any], example: dict[str, Any]
) -> EvaluationResult:
    """Check that the response contains no fabricated URLs.

    The knowledge base articles do not contain URLs, so any URL in the
    agent response is considered hallucinated.

    Args:
        run_output: Agent output dict containing a "response_text" field.
        example: Ground-truth dict (unused, kept for interface consistency).

    Returns:
        EvaluationResult with score 1.0 if no URLs found, else 0.0.
    """
    response_text = run_output.get("response_text", "")
    urls_found = _URL_PATTERN.findall(response_text)

    has_urls = len(urls_found) > 0
    score = 0.0 if has_urls else 1.0

    return EvaluationResult(
        key="no_hallucinated_links",
        score=score,
        reasoning=(
            f"Found {len(urls_found)} URL(s) in response: {urls_found[:3]}"
            if has_urls
            else "No URLs found in response"
        ),
        evaluator_type="code",
    )


def escalation_match(
    run_output: dict[str, Any], example: dict[str, Any]
) -> EvaluationResult:
    """Check if the escalation decision matches the expected value.

    Compares the agent's escalation flag against the ground-truth
    expected_escalated field.

    Args:
        run_output: Agent output dict containing an "escalated" field.
        example: Ground-truth dict containing an "expected_escalated" field.

    Returns:
        EvaluationResult with score 1.0 (match) or 0.0 (mismatch).
    """
    predicted = bool(run_output.get("escalated", False))
    expected = bool(example.get("expected_escalated", False))

    match = predicted == expected
    score = 1.0 if match else 0.0

    return EvaluationResult(
        key="escalation_match",
        score=score,
        reasoning=(
            f"Predicted escalated={predicted}, expected={expected}"
        ),
        evaluator_type="code",
    )


# ---------------------------------------------------------------------------
# LLM-as-Judge Evaluators
# ---------------------------------------------------------------------------


async def judge_accuracy(
    run_input: dict[str, Any],
    run_output: dict[str, Any],
    example: dict[str, Any],
    config: AgentConfig | None = None,
) -> EvaluationResult:
    """Use an LLM judge to score the accuracy of an agent response.

    Prompts claude-3-5-haiku to evaluate whether the response contains
    factually correct information, accurate policy details, and avoids
    fabrication. Returns a score between 0.0 and 1.0 with reasoning.

    Args:
        run_input: The original ticket input dict.
        run_output: The agent output dict with response_text.
        example: Ground-truth dict with reference_response.
        config: Optional AgentConfig for model selection.

    Returns:
        EvaluationResult with accuracy score and reasoning.
    """
    return await _run_judge(
        criterion="accuracy",
        prompt_template=JUDGE_ACCURACY_PROMPT,
        run_input=run_input,
        run_output=run_output,
        example=example,
        config=config,
    )


async def judge_empathy(
    run_input: dict[str, Any],
    run_output: dict[str, Any],
    example: dict[str, Any],
    config: AgentConfig | None = None,
) -> EvaluationResult:
    """Use an LLM judge to score the empathy of an agent response.

    Evaluates tone, acknowledgment of customer frustration, and supportive
    language using claude-3-5-haiku.

    Args:
        run_input: The original ticket input dict.
        run_output: The agent output dict with response_text.
        example: Ground-truth dict with reference_response.
        config: Optional AgentConfig for model selection.

    Returns:
        EvaluationResult with empathy score and reasoning.
    """
    return await _run_judge(
        criterion="empathy",
        prompt_template=JUDGE_EMPATHY_PROMPT,
        run_input=run_input,
        run_output=run_output,
        example=example,
        config=config,
    )


async def judge_completeness(
    run_input: dict[str, Any],
    run_output: dict[str, Any],
    example: dict[str, Any],
    config: AgentConfig | None = None,
) -> EvaluationResult:
    """Use an LLM judge to score the completeness of an agent response.

    Evaluates whether the response addresses all aspects of the customer's
    issue, provides actionable next steps, and includes relevant context.

    Args:
        run_input: The original ticket input dict.
        run_output: The agent output dict with response_text.
        example: Ground-truth dict with reference_response.
        config: Optional AgentConfig for model selection.

    Returns:
        EvaluationResult with completeness score and reasoning.
    """
    return await _run_judge(
        criterion="completeness",
        prompt_template=JUDGE_COMPLETENESS_PROMPT,
        run_input=run_input,
        run_output=run_output,
        example=example,
        config=config,
    )


async def _run_judge(
    criterion: str,
    prompt_template: str,
    run_input: dict[str, Any],
    run_output: dict[str, Any],
    example: dict[str, Any],
    config: AgentConfig | None = None,
) -> EvaluationResult:
    """Internal helper to run an LLM-as-judge evaluation.

    Formats the prompt with ticket text, agent response, and reference
    response, then calls the judge model to produce a score and reasoning.

    Args:
        criterion: The evaluation criterion name (accuracy, empathy, completeness).
        prompt_template: The prompt template string with format placeholders.
        run_input: The ticket input dict.
        run_output: The agent output dict.
        example: The ground-truth example dict.
        config: Optional AgentConfig.

    Returns:
        EvaluationResult with the judge's score and reasoning.
    """
    if config is None:
        config = load_config()

    ticket_text = run_input.get("ticket_text", "")
    response_text = run_output.get("response_text", "")
    reference_response = example.get("reference_response", "Not provided")

    prompt = prompt_template.format(
        ticket_text=ticket_text,
        response_text=response_text,
        reference_response=reference_response,
    )

    try:
        client = anthropic.AsyncAnthropic()
        response = await client.messages.create(
            model=config.judge_model,
            max_tokens=512,
            temperature=0.0,
            system=JUDGE_SYSTEM_PROMPT,
            messages=[{"role": "user", "content": prompt}],
        )

        # Parse JSON response from the judge
        response_text_raw = response.content[0].text  # type: ignore[union-attr]
        parsed = _parse_judge_json(response_text_raw)

        score = max(0.0, min(1.0, float(parsed.get("score", 0.5))))
        reasoning = parsed.get("reasoning", "No reasoning provided")

        return EvaluationResult(
            key=criterion,
            score=score,
            reasoning=reasoning,
            evaluator_type="llm_judge",
        )

    except Exception as exc:
        logger.error("Judge evaluation failed for %s: %s", criterion, exc)
        return EvaluationResult(
            key=criterion,
            score=0.5,
            reasoning=f"Judge evaluation failed: {str(exc)}",
            evaluator_type="llm_judge",
        )


# ---------------------------------------------------------------------------
# Pairwise Evaluator
# ---------------------------------------------------------------------------


async def pairwise_compare(
    run_input: dict[str, Any],
    output_a: dict[str, Any],
    output_b: dict[str, Any],
    example: dict[str, Any],
    config: AgentConfig | None = None,
) -> PairwiseEvaluationResult:
    """Compare two agent responses head-to-head with position randomisation.

    Randomly assigns responses to positions A and B to reduce positional
    bias, then prompts the judge to determine a winner. Maps the result
    back to the original identities.

    Args:
        run_input: The original ticket input dict.
        output_a: First agent response dict (the "original" A).
        output_b: Second agent response dict (the "original" B).
        example: Ground-truth dict for context.
        config: Optional AgentConfig for model selection.

    Returns:
        PairwiseEvaluationResult with winner, scores, and reasoning.
    """
    if config is None:
        config = load_config()

    ticket_text = run_input.get("ticket_text", "")
    response_a_text = output_a.get("response_text", "")
    response_b_text = output_b.get("response_text", "")

    # Randomise positions to reduce position bias
    randomized = random.random() > 0.5
    if randomized:
        presented_a, presented_b = response_b_text, response_a_text
    else:
        presented_a, presented_b = response_a_text, response_b_text

    prompt = PAIRWISE_JUDGE_PROMPT.format(
        ticket_text=ticket_text,
        response_a=presented_a,
        response_b=presented_b,
    )

    try:
        client = anthropic.AsyncAnthropic()
        response = await client.messages.create(
            model=config.judge_model,
            max_tokens=512,
            temperature=0.0,
            system=JUDGE_SYSTEM_PROMPT,
            messages=[{"role": "user", "content": prompt}],
        )

        response_text_raw = response.content[0].text  # type: ignore[union-attr]
        parsed = _parse_judge_json(response_text_raw)

        winner_raw = parsed.get("winner", "tie").upper().strip()
        score_a_raw = max(0.0, min(1.0, float(parsed.get("score_a", 0.5))))
        score_b_raw = max(0.0, min(1.0, float(parsed.get("score_b", 0.5))))
        reasoning = parsed.get("reasoning", "No reasoning provided")

        # Map back to original positions if randomised
        if randomized:
            # Swap winner and scores back
            if winner_raw == "A":
                winner = "B"
            elif winner_raw == "B":
                winner = "A"
            else:
                winner = "tie"
            score_a_final = score_b_raw
            score_b_final = score_a_raw
        else:
            winner = winner_raw if winner_raw in ("A", "B") else "tie"
            score_a_final = score_a_raw
            score_b_final = score_b_raw

        # Normalise winner to expected literals
        if winner not in ("A", "B", "tie"):
            winner = "tie"

        return PairwiseEvaluationResult(
            winner=winner,  # type: ignore[arg-type]
            score_a=score_a_final,
            score_b=score_b_final,
            reasoning=reasoning,
            position_randomized=randomized,
        )

    except Exception as exc:
        logger.error("Pairwise evaluation failed: %s", exc)
        return PairwiseEvaluationResult(
            winner="tie",
            score_a=0.5,
            score_b=0.5,
            reasoning=f"Pairwise evaluation failed: {str(exc)}",
            position_randomized=randomized,
        )


# ---------------------------------------------------------------------------
# Internal Helpers
# ---------------------------------------------------------------------------


def _parse_judge_json(text: str) -> dict[str, Any]:
    """Parse a JSON response from the LLM judge.

    Handles cases where the judge wraps JSON in markdown code fences
    or includes extra text around the JSON object.

    Args:
        text: Raw text output from the judge model.

    Returns:
        Parsed dict from the JSON response. Falls back to a default
        dict if parsing fails.
    """
    # Try direct JSON parse first
    try:
        return json.loads(text.strip())
    except json.JSONDecodeError:
        pass

    # Try extracting JSON from markdown code fences
    json_match = re.search(r"```(?:json)?\s*(\{.*?\})\s*```", text, re.DOTALL)
    if json_match:
        try:
            return json.loads(json_match.group(1))
        except json.JSONDecodeError:
            pass

    # Try extracting any JSON object from the text
    brace_match = re.search(r"\{[^{}]*\}", text, re.DOTALL)
    if brace_match:
        try:
            return json.loads(brace_match.group(0))
        except json.JSONDecodeError:
            pass

    logger.warning("Failed to parse judge response as JSON: %s", text[:200])
    return {"score": 0.5, "reasoning": f"Failed to parse judge response: {text[:100]}"}


async def run_all_judges(
    run_input: dict[str, Any],
    run_output: dict[str, Any],
    example: dict[str, Any],
    config: AgentConfig | None = None,
) -> list[EvaluationResult]:
    """Run all three LLM-as-judge evaluators and return combined results.

    Convenience function that runs accuracy, empathy, and completeness
    judges in sequence and returns a list of all results.

    Args:
        run_input: The original ticket input dict.
        run_output: The agent output dict.
        example: Ground-truth example dict.
        config: Optional AgentConfig.

    Returns:
        List of three EvaluationResult objects (accuracy, empathy, completeness).
    """
    results = []
    for judge_fn in [judge_accuracy, judge_empathy, judge_completeness]:
        result = await judge_fn(run_input, run_output, example, config)
        results.append(result)
    return results


def run_all_code_evaluators(
    run_output: dict[str, Any],
    example: dict[str, Any],
) -> list[EvaluationResult]:
    """Run all code-based evaluators and return combined results.

    Convenience function that runs all deterministic evaluators
    synchronously and returns a list of results.

    Args:
        run_output: The agent output dict.
        example: Ground-truth example dict.

    Returns:
        List of EvaluationResult objects from all code-based evaluators.
    """
    evaluators = [intent_match, response_length_check, no_hallucinated_links, escalation_match]
    return [evaluator(run_output, example) for evaluator in evaluators]
