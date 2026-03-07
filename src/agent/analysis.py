"""
Performance analysis utilities for the Customer Support Intelligence Agent.

Queries LangSmith traces, computes aggregate statistics (latency percentiles,
success rates, tool breakdowns), and renders Rich-formatted CLI reports.
"""

from __future__ import annotations

import logging
from datetime import datetime, timedelta, timezone
from typing import Any

from rich.console import Console
from rich.panel import Panel
from rich.table import Table

from agent.models import RunStats
from agent.observability import get_langsmith_client

__all__ = [
    "fetch_runs",
    "compute_stats",
    "find_failed_runs",
    "render_report",
    "print_analysis_report",
]

logger = logging.getLogger("customer-support-agent")
console = Console()


async def fetch_runs(
    project_name: str,
    run_type: str | None = None,
    start_time: datetime | None = None,
    end_time: datetime | None = None,
    limit: int = 100,
    error_only: bool = False,
) -> list[Any]:
    """Fetch runs from LangSmith with optional filters.

    Retrieves completed runs from the specified LangSmith project within
    the given time range. Runs are returned as LangSmith Run objects.

    Args:
        project_name: The LangSmith project to query.
        run_type: Optional filter for run type (chain, tool, llm).
        start_time: Start of the time window. Defaults to 24 hours ago.
        end_time: End of the time window. Defaults to now.
        limit: Maximum number of runs to return.
        error_only: If True, only return runs with errors.

    Returns:
        A list of LangSmith Run objects.

    Raises:
        RuntimeError: If the LangSmith client is not available.
    """
    import asyncio

    client = get_langsmith_client()
    if client is None:
        logger.warning("LangSmith client not available, returning empty run list")
        return []

    if start_time is None:
        start_time = datetime.now(timezone.utc) - timedelta(hours=24)
    if end_time is None:
        end_time = datetime.now(timezone.utc)

    try:
        # langsmith.Client.list_runs is synchronous; run in thread
        def _fetch() -> list[Any]:
            kwargs: dict[str, Any] = {
                "project_name": project_name,
                "start_time": start_time,
                "end_time": end_time,
                "limit": limit,
            }
            if run_type:
                kwargs["run_type"] = run_type
            if error_only:
                kwargs["error"] = True

            return list(client.list_runs(**kwargs))

        runs = await asyncio.to_thread(_fetch)
        logger.info("Fetched %d runs from LangSmith", len(runs))
        return runs

    except Exception as exc:
        logger.error("Failed to fetch runs from LangSmith: %s", exc)
        return []


def compute_stats(runs: list[Any]) -> RunStats:
    """Compute aggregate statistics from a list of LangSmith Run objects.

    Calculates latency percentiles (p50, p95, p99), success rate, average
    tools per run, tool usage breakdown, and error pattern summaries.
    Uses a sorted-list approach for percentiles (no numpy dependency).

    Args:
        runs: List of LangSmith Run objects to analyse.

    Returns:
        A RunStats instance with computed statistics.
    """
    if not runs:
        return RunStats(
            total_runs=0,
            success_rate=1.0,
            latency_p50_ms=0.0,
            latency_p95_ms=0.0,
            latency_p99_ms=0.0,
            avg_tools_per_run=0.0,
            tool_breakdown={},
        )

    total = len(runs)
    errors = 0
    latencies: list[float] = []
    tool_counts: dict[str, int] = {}
    total_tools = 0
    error_patterns: list[dict[str, Any]] = []

    for run in runs:
        # Check for errors
        if getattr(run, "error", None):
            errors += 1
            error_msg = str(run.error)
            # Group errors by first 100 chars
            error_key = error_msg[:100]
            _add_or_increment_error(error_patterns, error_key, run)

        # Compute latency from start_time and end_time
        start = getattr(run, "start_time", None)
        end = getattr(run, "end_time", None)
        if start and end:
            latency_ms = (end - start).total_seconds() * 1000
            latencies.append(latency_ms)

        # Count tool usage from child runs or metadata
        extra = getattr(run, "extra", {}) or {}
        metadata = extra.get("metadata", {}) if isinstance(extra, dict) else {}
        tools_used = metadata.get("tools_used", []) if isinstance(metadata, dict) else []
        if isinstance(tools_used, list):
            total_tools += len(tools_used)
            for tool_name in tools_used:
                tool_counts[tool_name] = tool_counts.get(tool_name, 0) + 1

    # Compute latency percentiles using sorted list
    p50, p95, p99 = _percentiles(latencies, [50, 95, 99])

    success_rate = (total - errors) / total if total > 0 else 1.0
    avg_tools = total_tools / total if total > 0 else 0.0

    # Determine time range from runs
    time_starts = [getattr(r, "start_time", None) for r in runs]
    time_ends = [getattr(r, "end_time", None) for r in runs]
    valid_starts = [t for t in time_starts if t is not None]
    valid_ends = [t for t in time_ends if t is not None]

    return RunStats(
        total_runs=total,
        success_rate=round(success_rate, 4),
        latency_p50_ms=round(p50, 2),
        latency_p95_ms=round(p95, 2),
        latency_p99_ms=round(p99, 2),
        avg_tools_per_run=round(avg_tools, 2),
        tool_breakdown=tool_counts,
        error_patterns=error_patterns[:10],  # Top 10 error patterns
        time_range_start=min(valid_starts) if valid_starts else None,
        time_range_end=max(valid_ends) if valid_ends else None,
    )


def find_failed_runs(runs: list[Any]) -> list[dict[str, Any]]:
    """Extract failed runs with error details.

    Filters the run list to only those with errors and returns a summary
    for each failed run.

    Args:
        runs: List of LangSmith Run objects.

    Returns:
        A list of dicts, each containing run_id, error, start_time,
        and metadata for a failed run.
    """
    failed = []
    for run in runs:
        error = getattr(run, "error", None)
        if error:
            extra = getattr(run, "extra", {}) or {}
            metadata = extra.get("metadata", {}) if isinstance(extra, dict) else {}
            failed.append({
                "run_id": str(getattr(run, "id", "unknown")),
                "error": str(error),
                "start_time": str(getattr(run, "start_time", "")),
                "metadata": metadata,
            })
    return failed


def render_report(stats: RunStats) -> None:
    """Render a Rich-formatted analysis report to the terminal.

    Displays a panel with summary statistics, a latency table, a tool
    usage breakdown, and top error patterns.

    Args:
        stats: The computed RunStats to render.
    """
    # Summary panel
    console.print()
    console.print(Panel.fit(
        f"[bold]Total Runs:[/bold] {stats.total_runs}\n"
        f"[bold]Success Rate:[/bold] {stats.success_rate:.1%}\n"
        f"[bold]Avg Tools/Run:[/bold] {stats.avg_tools_per_run:.1f}\n"
        f"[bold]Time Range:[/bold] {stats.time_range_start or 'N/A'} to "
        f"{stats.time_range_end or 'N/A'}",
        title="Agent Performance Summary",
        border_style="blue",
    ))

    # Latency table
    latency_table = Table(title="Latency Distribution", show_header=True)
    latency_table.add_column("Percentile", style="cyan")
    latency_table.add_column("Latency (ms)", style="green", justify="right")
    latency_table.add_row("p50", f"{stats.latency_p50_ms:.1f}")
    latency_table.add_row("p95", f"{stats.latency_p95_ms:.1f}")
    latency_table.add_row("p99", f"{stats.latency_p99_ms:.1f}")
    console.print(latency_table)

    # Tool breakdown
    if stats.tool_breakdown:
        tool_table = Table(title="Tool Usage Breakdown", show_header=True)
        tool_table.add_column("Tool", style="cyan")
        tool_table.add_column("Invocations", style="green", justify="right")
        tool_table.add_column("Distribution", style="yellow")

        total_invocations = sum(stats.tool_breakdown.values())
        for tool_name, count in sorted(
            stats.tool_breakdown.items(), key=lambda x: x[1], reverse=True
        ):
            pct = count / total_invocations * 100 if total_invocations > 0 else 0
            bar = "=" * int(pct / 5)  # Simple text bar chart
            tool_table.add_row(tool_name, str(count), f"{bar} {pct:.0f}%")

        console.print(tool_table)

    # Error patterns
    if stats.error_patterns:
        error_table = Table(title="Top Error Patterns", show_header=True)
        error_table.add_column("Error", style="red", max_width=60)
        error_table.add_column("Count", style="yellow", justify="right")

        for pattern in stats.error_patterns[:5]:
            error_table.add_row(
                str(pattern.get("error", ""))[:60],
                str(pattern.get("count", 0)),
            )

        console.print(error_table)

    console.print()


def print_analysis_report(
    project_name: str,
    stats: RunStats,
    failed_runs: list[dict[str, Any]] | None = None,
) -> None:
    """Print a comprehensive analysis report including failed run details.

    Combines the standard render_report with additional details about
    failed runs.

    Args:
        project_name: The LangSmith project name.
        stats: Computed run statistics.
        failed_runs: Optional list of failed run summaries.
    """
    console.print(f"\n[bold blue]Analysis Report for: {project_name}[/bold blue]")
    render_report(stats)

    if failed_runs:
        console.print(Panel.fit(
            f"[bold red]{len(failed_runs)} failed run(s) detected[/bold red]",
            title="Failed Runs",
            border_style="red",
        ))

        for i, run_info in enumerate(failed_runs[:5], 1):
            console.print(
                f"  {i}. [dim]Run {run_info['run_id'][:8]}...[/dim] "
                f"[red]{run_info['error'][:80]}[/red]"
            )

        if len(failed_runs) > 5:
            console.print(f"  ... and {len(failed_runs) - 5} more")


# ---------------------------------------------------------------------------
# Internal helpers
# ---------------------------------------------------------------------------


def _percentiles(values: list[float], percentiles: list[int]) -> tuple[float, ...]:
    """Compute percentiles from a sorted list without numpy.

    Uses the nearest-rank method for percentile calculation.

    Args:
        values: List of numeric values.
        percentiles: List of percentile values (0-100).

    Returns:
        Tuple of computed percentile values.
    """
    if not values:
        return tuple(0.0 for _ in percentiles)

    sorted_values = sorted(values)
    n = len(sorted_values)
    results = []

    for p in percentiles:
        # Nearest-rank method
        rank = max(0, min(n - 1, int((p / 100.0) * n)))
        results.append(sorted_values[rank])

    return tuple(results)


def _add_or_increment_error(
    patterns: list[dict[str, Any]], error_key: str, run: Any
) -> None:
    """Add a new error pattern or increment the count of an existing one.

    Groups errors by a truncated error message key to identify patterns.

    Args:
        patterns: The list of error pattern dicts to update in place.
        error_key: The truncated error message used as a grouping key.
        run: The LangSmith Run object for context.
    """
    for pattern in patterns:
        if pattern.get("error") == error_key:
            pattern["count"] = pattern.get("count", 0) + 1
            return

    patterns.append({
        "error": error_key,
        "count": 1,
        "run_id": str(getattr(run, "id", "unknown")),
    })
