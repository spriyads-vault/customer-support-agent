"""
Event-driven automations for the Customer Support Intelligence Agent.

Implements webhook handlers and scheduled actions that respond to LangSmith
data events: low-quality score alerts, auto-annotation, dataset expansion
from production traffic, and weekly performance digest generation.
"""

from __future__ import annotations

import json
import logging
from datetime import datetime, timedelta, timezone
from typing import Any

from agent.analysis import compute_stats, fetch_runs
from agent.config import AgentConfig, load_config
from agent.models import AgentResponse, RunStats, SupportTicket
from agent.observability import get_langsmith_client

__all__ = ["AutomationManager"]

logger = logging.getLogger("customer-support-agent")


class AutomationManager:
    """Manages event-driven automations for production monitoring.

    Provides handlers for quality alerts, auto-annotation, dataset growth,
    and periodic digest reports. In a full production setup, these would
    be triggered by LangSmith webhooks or a scheduler; in v1, they are
    invoked programmatically.

    Attributes:
        config: Agent configuration.
        langsmith_client: LangSmith client for trace and dataset operations.
    """

    def __init__(
        self,
        config: AgentConfig | None = None,
        langsmith_client: Any | None = None,
    ) -> None:
        """Initialise the automation manager.

        Args:
            config: Optional AgentConfig. Loads from environment if not provided.
            langsmith_client: Optional LangSmith client. Creates one if not provided.
        """
        self.config = config or load_config()
        self.langsmith_client = langsmith_client or get_langsmith_client()

    async def handle_low_score_alert(
        self,
        run_id: str,
        score: float,
        threshold: float = 0.5,
    ) -> None:
        """Handle a low evaluation score by alerting and auto-adding to review dataset.

        When an online evaluation score drops below the configured threshold,
        this handler:
        1. Logs a structured warning with the run details.
        2. Prints an alert to the console (webhook/Slack in future).
        3. Auto-adds the (input, output) pair to a 'needs-review' dataset.

        Args:
            run_id: The LangSmith run ID with the low score.
            score: The evaluation score that triggered the alert.
            threshold: The score threshold below which alerts fire.
        """
        if score >= threshold:
            logger.debug("Score %.2f is above threshold %.2f, no alert needed", score, threshold)
            return

        logger.warning(
            "Low score alert: run %s scored %.2f (threshold: %.2f)",
            run_id,
            score,
            threshold,
            extra={"run_id": run_id, "score": score, "threshold": threshold},
        )

        # Print alert to console (in production, this would be a webhook)
        print(
            f"\n[ALERT] Low quality score detected!\n"
            f"  Run ID: {run_id}\n"
            f"  Score: {score:.2f}\n"
            f"  Threshold: {threshold:.2f}\n"
            f"  Action: Auto-adding to 'needs-review' dataset\n"
        )

        # Auto-add to review dataset
        if self.langsmith_client is not None:
            try:
                import asyncio

                # Fetch the run details
                run = await asyncio.to_thread(self.langsmith_client.read_run, run_id)

                # Create or get the review dataset
                dataset = await self._get_or_create_dataset("needs-review")
                if dataset is not None:
                    await asyncio.to_thread(
                        self.langsmith_client.create_example,
                        inputs=getattr(run, "inputs", {}) or {},
                        outputs=getattr(run, "outputs", {}) or {},
                        dataset_id=dataset.id,
                        metadata={"alert_score": score, "source_run_id": run_id},
                    )
                    logger.info("Added run %s to 'needs-review' dataset", run_id)
            except Exception as exc:
                logger.error("Failed to auto-add run to review dataset: %s", exc)

    async def auto_annotate_run(
        self,
        run_id: str,
        annotations: dict[str, Any],
    ) -> None:
        """Attach structured annotations to a LangSmith run.

        Used for tagging runs with review status, corrected labels,
        quality categories, or any other structured metadata.

        Args:
            run_id: The LangSmith run ID to annotate.
            annotations: Dict of annotation key-value pairs to attach.
        """
        if self.langsmith_client is None:
            logger.warning("LangSmith client not available for annotation")
            return

        try:
            import asyncio

            for key, value in annotations.items():
                # Post each annotation as a feedback entry
                score = float(value) if isinstance(value, (int, float)) else None
                comment = str(value) if not isinstance(value, (int, float)) else None

                await asyncio.to_thread(
                    self.langsmith_client.create_feedback,
                    run_id=run_id,
                    key=f"annotation:{key}",
                    score=score,
                    comment=comment,
                )

            logger.info(
                "Annotated run %s with %d annotations",
                run_id,
                len(annotations),
            )
        except Exception as exc:
            logger.error("Failed to annotate run %s: %s", run_id, exc)

    async def expand_dataset(
        self,
        dataset_name: str,
        ticket: SupportTicket,
        response: AgentResponse,
        ground_truth: dict[str, Any] | None = None,
    ) -> None:
        """Add a (ticket, response) pair to a LangSmith dataset.

        Used to grow the evaluation dataset from production traffic. When
        ground_truth is provided (e.g., from human review), it is included
        as the expected output. Otherwise, the agent's output is used.

        Args:
            dataset_name: Name of the target LangSmith dataset.
            ticket: The support ticket (becomes the input).
            response: The agent's response (becomes the output or baseline).
            ground_truth: Optional human-reviewed ground-truth labels.
        """
        if self.langsmith_client is None:
            logger.warning("LangSmith client not available for dataset expansion")
            return

        try:
            import asyncio

            dataset = await self._get_or_create_dataset(dataset_name)
            if dataset is None:
                return

            inputs = {
                "ticket_text": ticket.text,
                "customer_id": ticket.customer_id,
                "channel": ticket.channel,
            }

            outputs = ground_truth or {
                "expected_intent": response.intent,
                "expected_escalated": response.escalated,
                "reference_response": response.response_text,
            }

            await asyncio.to_thread(
                self.langsmith_client.create_example,
                inputs=inputs,
                outputs=outputs,
                dataset_id=dataset.id,
                metadata={
                    "source": "production",
                    "model": response.model,
                    "confidence": response.confidence,
                    "has_ground_truth": ground_truth is not None,
                },
            )

            logger.info(
                "Added example to dataset '%s' (ticket: %s)",
                dataset_name,
                ticket.id,
            )
        except Exception as exc:
            logger.error(
                "Failed to expand dataset '%s': %s",
                dataset_name,
                exc,
            )

    async def generate_weekly_digest(
        self,
        project_name: str,
    ) -> str:
        """Compute weekly stats and format a digest report.

        Fetches runs from the past 7 days, computes aggregate statistics,
        and formats a human-readable digest. In production, this would be
        sent via email, Slack, or another notification channel.

        Args:
            project_name: The LangSmith project to analyse.

        Returns:
            A formatted digest string suitable for display or sending.
        """
        start_time = datetime.now(timezone.utc) - timedelta(days=7)

        runs = await fetch_runs(
            project_name=project_name,
            start_time=start_time,
            limit=500,
        )

        stats = compute_stats(runs)

        digest = _format_digest(project_name, stats)

        logger.info(
            "Generated weekly digest for '%s': %d runs analysed",
            project_name,
            stats.total_runs,
        )

        return digest

    async def _get_or_create_dataset(self, dataset_name: str) -> Any:
        """Get an existing dataset or create a new one.

        Args:
            dataset_name: Name of the dataset to find or create.

        Returns:
            The LangSmith Dataset object, or None if creation fails.
        """
        import asyncio

        if self.langsmith_client is None:
            return None

        try:
            # Check if dataset exists
            datasets = await asyncio.to_thread(
                lambda: list(self.langsmith_client.list_datasets(dataset_name=dataset_name))
            )
            if datasets:
                return datasets[0]

            # Create new dataset
            dataset = await asyncio.to_thread(
                self.langsmith_client.create_dataset,
                dataset_name=dataset_name,
                description=f"Auto-created dataset: {dataset_name}",
            )
            return dataset

        except Exception as exc:
            logger.error("Failed to get or create dataset '%s': %s", dataset_name, exc)
            return None


def _format_digest(project_name: str, stats: RunStats) -> str:
    """Format a weekly digest report as a human-readable string.

    Generates a structured text report with key metrics, trends,
    and action items.

    Args:
        project_name: The project name for the header.
        stats: Computed statistics for the reporting period.

    Returns:
        A multi-line formatted digest string.
    """
    lines = [
        "=" * 60,
        f"  Weekly Digest: {project_name}",
        f"  Period: {stats.time_range_start or 'N/A'} to {stats.time_range_end or 'N/A'}",
        "=" * 60,
        "",
        "  SUMMARY",
        f"    Total Runs:     {stats.total_runs}",
        f"    Success Rate:   {stats.success_rate:.1%}",
        f"    Avg Tools/Run:  {stats.avg_tools_per_run:.1f}",
        "",
        "  LATENCY",
        f"    p50:  {stats.latency_p50_ms:.0f}ms",
        f"    p95:  {stats.latency_p95_ms:.0f}ms",
        f"    p99:  {stats.latency_p99_ms:.0f}ms",
        "",
    ]

    if stats.tool_breakdown:
        lines.append("  TOOL USAGE")
        for tool_name, count in sorted(
            stats.tool_breakdown.items(), key=lambda x: x[1], reverse=True
        ):
            lines.append(f"    {tool_name}: {count}")
        lines.append("")

    if stats.error_patterns:
        lines.append("  ERRORS")
        for pattern in stats.error_patterns[:3]:
            lines.append(f"    [{pattern.get('count', 0)}x] {str(pattern.get('error', ''))[:50]}")
        lines.append("")

    # Action items
    lines.append("  ACTION ITEMS")
    if stats.success_rate < 0.95:
        lines.append(f"    [!] Success rate ({stats.success_rate:.1%}) below 95% target")
    if stats.latency_p95_ms > 8000:
        lines.append(f"    [!] p95 latency ({stats.latency_p95_ms:.0f}ms) exceeds 8s target")
    if stats.error_patterns:
        lines.append(f"    [!] {len(stats.error_patterns)} error pattern(s) detected -- review needed")
    if not any([
        stats.success_rate < 0.95,
        stats.latency_p95_ms > 8000,
        stats.error_patterns,
    ]):
        lines.append("    All metrics within target range.")

    lines.extend(["", "=" * 60])

    return "\n".join(lines)
