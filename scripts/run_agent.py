"""
Main CLI entry point for the Customer Support Intelligence Agent.

Provides commands for processing tickets, batch processing, performance
analysis, and insights generation using Typer with Rich output formatting.

Usage:
    python scripts/run_agent.py run --ticket "I need a refund"
    python scripts/run_agent.py batch --input tickets.json
    python scripts/run_agent.py analyze --project "customer-support-agent"
    python scripts/run_agent.py insights --project "customer-support-agent"
"""

from __future__ import annotations

import asyncio
import json
import sys
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Optional

import typer
from rich.console import Console
from rich.panel import Panel
from rich.table import Table

# Ensure the src directory is on the path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

from agent.analysis import (
    compute_stats,
    fetch_runs,
    find_failed_runs,
    print_analysis_report,
)
from agent.config import AgentConfig, configure_logging, load_config
from agent.core import CustomerSupportAgent
from agent.models import SupportTicket

app = typer.Typer(
    name="support-agent",
    help="Customer Support Intelligence Agent CLI",
    add_completion=False,
)
console = Console()


@app.command()
def run(
    ticket: str = typer.Option(..., "--ticket", "-t", help="Ticket text to process"),
    customer_id: Optional[str] = typer.Option(None, "--customer-id", "-c", help="Customer ID"),
    channel: str = typer.Option("api", "--channel", help="Channel: email|chat|api"),
    env: str = typer.Option("dev", "--env", "-e", help="Environment: dev|staging|prod"),
    no_cache: bool = typer.Option(False, "--no-cache", help="Disable response caching"),
    verbose: bool = typer.Option(False, "--verbose", "-v", help="Enable debug logging"),
) -> None:
    """Process a single support ticket through the agent pipeline.

    Runs the full agent loop: classify intent, search knowledge base,
    draft response, and optionally escalate. Outputs the agent response
    and metadata in a Rich-formatted panel.
    """
    config = load_config(
        env_override=env,
        cache_enabled=not no_cache,
        log_level="DEBUG" if verbose else "INFO",
    )
    configure_logging(config)

    support_ticket = SupportTicket(
        text=ticket,
        customer_id=customer_id,
        channel=channel,  # type: ignore[arg-type]
    )

    agent = CustomerSupportAgent(config=config)

    console.print(Panel.fit(
        f"[bold]Ticket:[/bold] {ticket[:80]}{'...' if len(ticket) > 80 else ''}\n"
        f"[bold]Customer:[/bold] {customer_id or 'Anonymous'}\n"
        f"[bold]Channel:[/bold] {channel}\n"
        f"[bold]Environment:[/bold] {env}",
        title="Processing Ticket",
        border_style="blue",
    ))

    with console.status("[bold green]Processing ticket..."):
        response = asyncio.run(agent.process_ticket(support_ticket))

    # Display results
    console.print()

    # Intent classification panel
    intent_color = {
        "billing": "yellow",
        "technical": "cyan",
        "general": "green",
        "escalation": "red",
    }.get(response.intent, "white")

    console.print(Panel.fit(
        f"[bold]Intent:[/bold] [{intent_color}]{response.intent}[/{intent_color}]\n"
        f"[bold]Confidence:[/bold] {response.confidence:.0%}\n"
        f"[bold]Escalated:[/bold] {'Yes' if response.escalated else 'No'}\n"
        f"[bold]Tools Used:[/bold] {', '.join(response.tools_used) or 'None'}\n"
        f"[bold]KB Articles:[/bold] {', '.join(response.knowledge_articles) or 'None'}\n"
        f"[bold]Latency:[/bold] {response.latency_ms:.0f}ms\n"
        f"[bold]Model:[/bold] {response.model}",
        title="Classification & Metadata",
        border_style=intent_color,
    ))

    console.print(Panel(
        response.response_text,
        title="Agent Response",
        border_style="green",
        padding=(1, 2),
    ))

    if response.escalated:
        console.print(Panel.fit(
            f"[bold red]Escalation Reason:[/bold red] {response.escalation_reason}",
            title="Escalation Alert",
            border_style="red",
        ))

    if response.trace_id:
        console.print(
            f"\n[dim]Trace ID: {response.trace_id}[/dim]"
        )


@app.command()
def batch(
    input_file: str = typer.Option(..., "--input", "-i", help="JSON file with tickets"),
    output_file: Optional[str] = typer.Option(None, "--output", "-o", help="Output JSON file"),
    env: str = typer.Option("dev", "--env", "-e", help="Environment"),
    max_concurrency: int = typer.Option(5, "--concurrency", help="Max concurrent requests"),
) -> None:
    """Process multiple tickets from a JSON file concurrently.

    Reads tickets from the input JSON file (list of objects with a "text"
    field), processes them concurrently with the specified concurrency limit,
    and optionally writes results to an output file.
    """
    config = load_config(env_override=env)
    configure_logging(config)

    # Read input tickets
    input_path = Path(input_file)
    if not input_path.exists():
        console.print(f"[red]Error: Input file not found: {input_file}[/red]")
        raise typer.Exit(code=1)

    with open(input_path) as f:
        ticket_data = json.load(f)

    if not isinstance(ticket_data, list):
        console.print("[red]Error: Input file must contain a JSON array[/red]")
        raise typer.Exit(code=1)

    tickets = [
        SupportTicket(
            text=t.get("text", t.get("ticket_text", "")),
            customer_id=t.get("customer_id"),
            channel=t.get("channel", "api"),
        )
        for t in ticket_data
    ]

    console.print(f"\n[bold]Processing {len(tickets)} tickets with concurrency={max_concurrency}[/bold]\n")

    agent = CustomerSupportAgent(config=config)

    with console.status("[bold green]Processing batch..."):
        responses = asyncio.run(agent.process_batch(tickets, max_concurrency=max_concurrency))

    # Display summary
    results_table = Table(title=f"Batch Results ({len(responses)} tickets)")
    results_table.add_column("Ticket ID", style="dim", max_width=12)
    results_table.add_column("Intent", style="cyan")
    results_table.add_column("Confidence", justify="right")
    results_table.add_column("Escalated", justify="center")
    results_table.add_column("Latency", justify="right")

    for resp in responses:
        results_table.add_row(
            resp.ticket_id[:12],
            resp.intent,
            f"{resp.confidence:.0%}",
            "Yes" if resp.escalated else "No",
            f"{resp.latency_ms:.0f}ms" if resp.latency_ms else "N/A",
        )

    console.print(results_table)

    # Write output if requested
    if output_file:
        output_path = Path(output_file)
        output_data = [r.model_dump(mode="json") for r in responses]
        with open(output_path, "w") as f:
            json.dump(output_data, f, indent=2, default=str)
        console.print(f"\n[green]Results written to {output_file}[/green]")


@app.command()
def analyze(
    project: str = typer.Option(
        "customer-support-agent", "--project", "-p", help="LangSmith project name"
    ),
    last: str = typer.Option("24h", "--last", "-l", help="Time range: 1h, 24h, 7d"),
    format_output: str = typer.Option("table", "--format", "-f", help="Output format: table|json"),
) -> None:
    """Generate a performance analysis report from LangSmith traces.

    Fetches recent runs from the specified LangSmith project, computes
    latency percentiles, success rates, and tool breakdowns, and renders
    a Rich-formatted report.
    """
    # Parse time range
    time_delta = _parse_time_range(last)
    start_time = datetime.now(timezone.utc) - time_delta

    console.print(f"\n[bold]Analysing runs for project: {project}[/bold]")
    console.print(f"[dim]Time range: last {last}[/dim]\n")

    with console.status("[bold green]Fetching runs from LangSmith..."):
        runs = asyncio.run(fetch_runs(project_name=project, start_time=start_time))

    if not runs:
        console.print("[yellow]No runs found in the specified time range.[/yellow]")
        return

    stats = compute_stats(runs)
    failed = find_failed_runs(runs)

    if format_output == "json":
        console.print_json(stats.model_dump_json())
    else:
        print_analysis_report(project, stats, failed)


@app.command()
def insights(
    project: str = typer.Option(
        "customer-support-agent", "--project", "-p", help="LangSmith project name"
    ),
    last: str = typer.Option("24h", "--last", "-l", help="Time range to analyse"),
) -> None:
    """Run the insights meta-agent to analyse failure patterns.

    Queries LangSmith for failed or low-confidence runs, groups them by
    pattern, and uses a cost-effective model to suggest improvements.
    """
    from agent.config import load_config
    from agent.insights import InsightsAgent

    config = load_config()
    time_hours = _parse_time_range_hours(last)

    console.print(f"\n[bold]Running insights analysis for: {project}[/bold]")
    console.print(f"[dim]Analysing last {last}[/dim]\n")

    insights_agent = InsightsAgent(config=config)

    with console.status("[bold green]Analysing traces..."):
        report = asyncio.run(
            insights_agent.analyze_failures(project, time_range_hours=time_hours)
        )

    # Display report
    console.print(Panel.fit(
        f"[bold]Runs Analysed:[/bold] {report.analyzed_runs}\n"
        f"[bold]Failures Found:[/bold] {report.failure_count}\n"
        f"[bold]Patterns Identified:[/bold] {len(report.patterns)}",
        title="Insights Report",
        border_style="blue",
    ))

    if report.patterns:
        for i, pattern in enumerate(report.patterns, 1):
            console.print(Panel(
                f"[bold]Category:[/bold] {pattern.category}\n"
                f"[bold]Occurrences:[/bold] {pattern.count}\n"
                f"[bold]Root Cause:[/bold] {pattern.root_cause}\n"
                f"[bold]Suggestion:[/bold] {pattern.suggestion}",
                title=f"Pattern {i}",
                border_style="yellow",
            ))

    if report.prompt_suggestions:
        console.print("\n[bold blue]Prompt Improvement Suggestions:[/bold blue]")
        for i, suggestion in enumerate(report.prompt_suggestions, 1):
            console.print(f"  {i}. {suggestion}")

    console.print()


def _parse_time_range(time_str: str) -> timedelta:
    """Parse a human-friendly time range string into a timedelta.

    Supports formats like "1h", "24h", "7d", "30d".

    Args:
        time_str: Time range string (e.g., "24h", "7d").

    Returns:
        A timedelta representing the time range.

    Raises:
        typer.BadParameter: If the format is not recognised.
    """
    time_str = time_str.strip().lower()
    if time_str.endswith("h"):
        return timedelta(hours=int(time_str[:-1]))
    elif time_str.endswith("d"):
        return timedelta(days=int(time_str[:-1]))
    else:
        raise typer.BadParameter(f"Invalid time range format: {time_str}. Use e.g. '24h' or '7d'.")


def _parse_time_range_hours(time_str: str) -> int:
    """Parse a time range string into total hours.

    Args:
        time_str: Time range string (e.g., "24h", "7d").

    Returns:
        Total hours as an integer.
    """
    delta = _parse_time_range(time_str)
    return int(delta.total_seconds() / 3600)


if __name__ == "__main__":
    app()
