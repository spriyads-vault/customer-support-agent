"""
Meta-agent for trace analysis and failure pattern identification.

The InsightsAgent queries LangSmith traces, identifies runs with errors
or low confidence, groups them by pattern, and uses a cost-effective model
(claude-3-5-haiku) to hypothesise root causes and suggest prompt improvements.
"""

from __future__ import annotations

import json
import logging
from collections import defaultdict
from datetime import datetime, timedelta, timezone
from typing import Any

import anthropic

from agent.analysis import fetch_runs
from agent.config import AgentConfig, load_config
from agent.models import FailurePattern, InsightsReport
from agent.observability import get_langsmith_client
from agent.prompts import INSIGHTS_SYSTEM_PROMPT, SYSTEM_PROMPT

__all__ = ["InsightsAgent"]

logger = logging.getLogger("customer-support-agent")


class InsightsAgent:
    """Meta-agent that analyses LangSmith traces to identify failure patterns.

    Queries completed runs, filters for failures and low-confidence results,
    groups them by category, and uses the judge model to generate root cause
    hypotheses and actionable suggestions.

    Attributes:
        config: Agent configuration (uses judge_model for cost efficiency).
        client: Async Anthropic client for the haiku model.
        langsmith_client: LangSmith client for trace queries.
    """

    def __init__(self, config: AgentConfig | None = None) -> None:
        """Initialise the insights agent.

        Args:
            config: Optional AgentConfig. If not provided, loads from
                environment variables.
        """
        self.config = config or load_config()
        self.client = anthropic.AsyncAnthropic()
        self.langsmith_client = get_langsmith_client()

    async def analyze_failures(
        self,
        project_name: str,
        time_range_hours: int = 24,
    ) -> InsightsReport:
        """Analyse recent traces for failure patterns and generate insights.

        Workflow:
        1. Fetch all runs from LangSmith for the given project and time range.
        2. Filter to runs with errors or low confidence (< 0.7).
        3. Group by error type and intent category.
        4. For each group, send representative examples to haiku for analysis.
        5. Compile findings into an InsightsReport.

        Args:
            project_name: The LangSmith project to query.
            time_range_hours: Number of hours to look back.

        Returns:
            InsightsReport with patterns, root causes, and suggestions.
        """
        start_time = datetime.now(timezone.utc) - timedelta(hours=time_range_hours)

        # Fetch runs
        all_runs = await fetch_runs(
            project_name=project_name,
            start_time=start_time,
            limit=200,
        )

        if not all_runs:
            logger.info("No runs found for analysis")
            return InsightsReport(
                analyzed_runs=0,
                failure_count=0,
                patterns=[],
                prompt_suggestions=[],
            )

        # Filter to problematic runs
        failed_runs = self._filter_problematic_runs(all_runs)

        if not failed_runs:
            logger.info("No failures found in %d runs", len(all_runs))
            return InsightsReport(
                analyzed_runs=len(all_runs),
                failure_count=0,
                patterns=[],
                prompt_suggestions=["No failures detected -- current prompts are performing well."],
            )

        # Group failures by category
        groups = self._group_failures(failed_runs)

        # Analyse each group with the LLM
        patterns: list[FailurePattern] = []
        all_suggestions: list[str] = []

        for category, runs_in_group in groups.items():
            representative = self._get_representative_example(runs_in_group)

            try:
                analysis = await self._analyze_group(category, representative, runs_in_group)
                patterns.append(FailurePattern(
                    category=category,
                    count=len(runs_in_group),
                    representative_example=representative,
                    root_cause=analysis.get("root_cause", "Unable to determine root cause"),
                    suggestion=analysis.get("suggestion", "No suggestion available"),
                ))
                if analysis.get("suggestion"):
                    all_suggestions.append(analysis["suggestion"])
            except Exception as exc:
                logger.error("Failed to analyse group '%s': %s", category, exc)
                patterns.append(FailurePattern(
                    category=category,
                    count=len(runs_in_group),
                    representative_example=representative,
                    root_cause=f"Analysis failed: {str(exc)}",
                    suggestion="Manual review required",
                ))

        # Generate prompt improvement suggestions
        prompt_suggestions = await self.suggest_prompt_improvements(
            current_prompt=SYSTEM_PROMPT,
            failure_examples=[p.representative_example for p in patterns],
        )
        all_suggestions.extend(prompt_suggestions)

        return InsightsReport(
            analyzed_runs=len(all_runs),
            failure_count=len(failed_runs),
            patterns=patterns,
            prompt_suggestions=list(set(all_suggestions)),  # Deduplicate
        )

    async def suggest_prompt_improvements(
        self,
        current_prompt: str,
        failure_examples: list[dict[str, Any]],
    ) -> list[str]:
        """Ask haiku to suggest specific prompt edits based on failure examples.

        Sends the current system prompt and a set of failure examples to the
        model, requesting concrete, actionable prompt modifications.

        Args:
            current_prompt: The current system prompt text.
            failure_examples: List of representative failure input/output pairs.

        Returns:
            List of specific prompt improvement suggestions.
        """
        if not failure_examples:
            return []

        # Format failure examples for the prompt
        examples_text = ""
        for i, example in enumerate(failure_examples[:5], 1):
            ticket = example.get("ticket_text", example.get("inputs", "N/A"))
            error = example.get("error", example.get("error_message", "N/A"))
            examples_text += f"\nExample {i}:\n  Input: {str(ticket)[:200]}\n  Error: {str(error)[:200]}\n"

        prompt = (
            f"Current system prompt:\n{current_prompt}\n\n"
            f"Failure examples:\n{examples_text}\n\n"
            "Based on these failures, suggest 2-3 specific, concrete modifications "
            "to the system prompt that would prevent these issues. Be precise about "
            "what text to add, remove, or change. Format each suggestion as a separate "
            "paragraph."
        )

        try:
            response = await self.client.messages.create(
                model=self.config.judge_model,
                max_tokens=1024,
                temperature=0.0,
                system=INSIGHTS_SYSTEM_PROMPT,
                messages=[{"role": "user", "content": prompt}],
            )

            response_text = response.content[0].text  # type: ignore[union-attr]
            # Split into individual suggestions (one per paragraph)
            suggestions = [
                s.strip() for s in response_text.split("\n\n")
                if s.strip() and len(s.strip()) > 20
            ]
            return suggestions[:5]  # Cap at 5 suggestions

        except Exception as exc:
            logger.error("Prompt suggestion generation failed: %s", exc)
            return [f"Automated suggestion failed: {str(exc)}. Manual review recommended."]

    def _filter_problematic_runs(self, runs: list[Any]) -> list[Any]:
        """Filter runs to those with errors or low confidence.

        A run is considered problematic if it has an error, or if its
        metadata indicates a confidence score below 0.7.

        Args:
            runs: List of LangSmith Run objects.

        Returns:
            Filtered list of problematic runs.
        """
        problematic = []
        for run in runs:
            has_error = bool(getattr(run, "error", None))

            # Check metadata for low confidence
            extra = getattr(run, "extra", {}) or {}
            metadata = extra.get("metadata", {}) if isinstance(extra, dict) else {}
            confidence = metadata.get("confidence") if isinstance(metadata, dict) else None
            low_confidence = confidence is not None and float(confidence) < 0.7

            if has_error or low_confidence:
                problematic.append(run)

        return problematic

    def _group_failures(self, runs: list[Any]) -> dict[str, list[Any]]:
        """Group failed runs by category for pattern analysis.

        Groups by: error type (first 50 chars) or by intent (for low-confidence).

        Args:
            runs: List of problematic LangSmith Run objects.

        Returns:
            Dict mapping category strings to lists of runs.
        """
        groups: dict[str, list[Any]] = defaultdict(list)

        for run in runs:
            error = getattr(run, "error", None)
            if error:
                # Group by error type (truncated)
                error_key = f"error:{str(error)[:50]}"
                groups[error_key].append(run)
            else:
                # Group by intent for low-confidence runs
                extra = getattr(run, "extra", {}) or {}
                metadata = extra.get("metadata", {}) if isinstance(extra, dict) else {}
                intent = metadata.get("intent", "unknown") if isinstance(metadata, dict) else "unknown"
                groups[f"low_confidence:{intent}"].append(run)

        return dict(groups)

    def _get_representative_example(self, runs: list[Any]) -> dict[str, Any]:
        """Extract a representative example from a group of runs.

        Returns the inputs and outputs from the first run in the group,
        plus the error message if present.

        Args:
            runs: List of LangSmith Run objects in the same group.

        Returns:
            Dict with inputs, outputs, and error from a representative run.
        """
        if not runs:
            return {}

        run = runs[0]
        return {
            "run_id": str(getattr(run, "id", "unknown")),
            "inputs": getattr(run, "inputs", {}) or {},
            "outputs": getattr(run, "outputs", {}) or {},
            "error": str(getattr(run, "error", "")) or None,
            "error_message": str(getattr(run, "error", ""))[:200] if getattr(run, "error", None) else None,
        }

    async def _analyze_group(
        self,
        category: str,
        representative: dict[str, Any],
        runs: list[Any],
    ) -> dict[str, Any]:
        """Analyse a failure group using the insights model.

        Sends the representative example and group metadata to haiku,
        requesting a root cause hypothesis and remediation suggestion.

        Args:
            category: The failure category label.
            representative: A representative example from the group.
            runs: All runs in the group (for count and context).

        Returns:
            Dict with 'root_cause' and 'suggestion' keys.
        """
        prompt = (
            f"Failure category: {category}\n"
            f"Number of occurrences: {len(runs)}\n\n"
            f"Representative example:\n"
            f"  Input: {json.dumps(representative.get('inputs', {}), default=str)[:500]}\n"
            f"  Output: {json.dumps(representative.get('outputs', {}), default=str)[:500]}\n"
            f"  Error: {representative.get('error_message', 'No error -- low confidence')}\n\n"
            f"Analyse this failure pattern and provide a root cause hypothesis and "
            f"a specific suggestion for fixing it."
        )

        response = await self.client.messages.create(
            model=self.config.judge_model,
            max_tokens=512,
            temperature=0.0,
            system=INSIGHTS_SYSTEM_PROMPT,
            messages=[{"role": "user", "content": prompt}],
        )

        response_text = response.content[0].text  # type: ignore[union-attr]

        # Try to parse as JSON
        try:
            parsed = json.loads(response_text.strip())
            return parsed
        except json.JSONDecodeError:
            pass

        # Try to extract JSON from the response
        import re
        json_match = re.search(r"\{[^{}]*\}", response_text, re.DOTALL)
        if json_match:
            try:
                return json.loads(json_match.group(0))
            except json.JSONDecodeError:
                pass

        # Fall back to using the raw text
        return {
            "root_cause": response_text[:300],
            "suggestion": "See root cause analysis above for details.",
        }
