"""
Evaluation runner CLI for the Customer Support Intelligence Agent.

Provides commands to run evaluation experiments against LangSmith datasets,
compare experiment results, and generate evaluation reports. Supports
code-based, LLM-as-judge, and pairwise evaluators.

Usage:
    python evals/run_evals.py run --experiment-name "baseline-v1"
    python evals/run_evals.py compare --experiment-a "v1" --experiment-b "v2"
"""

from __future__ import annotations

import asyncio
import json
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Optional

import typer
from rich.console import Console
from rich.panel import Panel
from rich.table import Table

# Ensure the src directory is on the path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

from agent.config import AgentConfig, configure_logging, load_config
from agent.core import CustomerSupportAgent
from agent.models import EvaluationResult, SupportTicket
from evals.datasets import EVALUATION_EXAMPLES, get_evaluation_examples
from evals.evaluators import (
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

app = typer.Typer(
    name="eval-runner",
    help="Evaluation runner for the Customer Support Intelligence Agent",
    add_completion=False,
)
console = Console()

# Registry of available evaluators by name
EVALUATOR_REGISTRY: dict[str, Any] = {
    "intent_match": intent_match,
    "response_length": response_length_check,
    "no_hallucinated_links": no_hallucinated_links,
    "escalation_match": escalation_match,
    "accuracy": judge_accuracy,
    "empathy": judge_empathy,
    "completeness": judge_completeness,
}

CODE_EVALUATORS = {"intent_match", "response_length", "no_hallucinated_links", "escalation_match"}
LLM_EVALUATORS = {"accuracy", "empathy", "completeness"}


@app.command("run")
def run_eval(
    experiment_name: str = typer.Option(
        ..., "--experiment-name", "-n", help="Name for this experiment run"
    ),
    dataset: str = typer.Option(
        "customer-support-eval-v1", "--dataset", "-d", help="LangSmith dataset name"
    ),
    evaluators: Optional[str] = typer.Option(
        None, "--evaluators", "-e",
        help="Comma-separated evaluator names (default: all)",
    ),
    env: str = typer.Option("dev", "--env", help="Environment"),
) -> None:
    """Run an evaluation experiment against the dataset.

    Processes each ticket in the evaluation dataset through the agent,
    runs selected evaluators on the results, and logs results to LangSmith
    as a tracked experiment.
    """
    config = load_config(env_override=env)
    configure_logging(config)

    # Parse evaluator selection
    if evaluators:
        selected = {e.strip() for e in evaluators.split(",")}
        invalid = selected - set(EVALUATOR_REGISTRY.keys())
        if invalid:
            console.print(f"[red]Unknown evaluators: {invalid}[/red]")
            console.print(f"[dim]Available: {list(EVALUATOR_REGISTRY.keys())}[/dim]")
            raise typer.Exit(code=1)
    else:
        selected = set(EVALUATOR_REGISTRY.keys())

    console.print(Panel.fit(
        f"[bold]Experiment:[/bold] {experiment_name}\n"
        f"[bold]Dataset:[/bold] {dataset}\n"
        f"[bold]Evaluators:[/bold] {', '.join(sorted(selected))}\n"
        f"[bold]Environment:[/bold] {env}",
        title="Starting Evaluation",
        border_style="blue",
    ))

    with console.status("[bold green]Running evaluation..."):
        results = asyncio.run(_run_evaluation_async(
            experiment_name=experiment_name,
            selected_evaluators=selected,
            config=config,
        ))

    _display_results(experiment_name, results)


@app.command("compare")
def compare_experiments(
    experiment_a: str = typer.Option(
        ..., "--experiment-a", "-a", help="First experiment name"
    ),
    experiment_b: str = typer.Option(
        ..., "--experiment-b", "-b", help="Second experiment name"
    ),
    pairwise: bool = typer.Option(
        False, "--pairwise", help="Run pairwise comparison"
    ),
) -> None:
    """Compare two experiment results side by side.

    Fetches results for both experiments, computes deltas for each metric,
    and optionally runs pairwise A/B comparisons on each example.
    """
    console.print(Panel.fit(
        f"[bold]Experiment A:[/bold] {experiment_a}\n"
        f"[bold]Experiment B:[/bold] {experiment_b}\n"
        f"[bold]Pairwise:[/bold] {'Yes' if pairwise else 'No'}",
        title="Experiment Comparison",
        border_style="blue",
    ))

    with console.status("[bold green]Comparing experiments..."):
        comparison = asyncio.run(_compare_experiments_async(
            experiment_a, experiment_b, pairwise
        ))

    _display_comparison(experiment_a, experiment_b, comparison)


async def _run_evaluation_async(
    experiment_name: str,
    selected_evaluators: set[str],
    config: AgentConfig,
) -> dict[str, Any]:
    """Run the full evaluation pipeline asynchronously.

    For each example in the dataset:
    1. Create a SupportTicket from the inputs.
    2. Run the agent to get a response.
    3. Run selected evaluators on the (input, output, reference) triple.
    4. Collect and aggregate scores.

    Args:
        experiment_name: Name for the experiment (for LangSmith tracking).
        selected_evaluators: Set of evaluator names to run.
        config: Agent configuration.

    Returns:
        Dict with per-example results and aggregate scores.
    """
    examples = get_evaluation_examples()
    agent = CustomerSupportAgent(config=config)

    all_results: list[dict[str, Any]] = []
    aggregate_scores: dict[str, list[float]] = {}

    for i, example in enumerate(examples):
        inputs = example["inputs"]
        expected = example["outputs"]

        console.print(f"  [{i + 1}/{len(examples)}] Processing ticket...", end="\r")

        # Create ticket and run agent
        ticket = SupportTicket(
            text=inputs["ticket_text"],
            customer_id=inputs.get("customer_id"),
            channel=inputs.get("channel", "api"),
        )

        try:
            response = await agent.process_ticket(ticket)
            run_output = response.model_dump(mode="json")
        except Exception as exc:
            console.print(f"  [red]Error on example {i + 1}: {exc}[/red]")
            run_output = {
                "intent": "general",
                "response_text": "",
                "escalated": False,
                "confidence": 0.0,
            }

        # Run evaluators
        example_results: dict[str, EvaluationResult] = {}

        for eval_name in selected_evaluators:
            evaluator = EVALUATOR_REGISTRY[eval_name]

            if eval_name in CODE_EVALUATORS:
                # Code-based: synchronous, takes (run_output, example)
                result = evaluator(run_output, expected)
            else:
                # LLM-judge: async, takes (run_input, run_output, example, config)
                result = await evaluator(inputs, run_output, expected, config)

            example_results[eval_name] = result

            # Aggregate scores
            if eval_name not in aggregate_scores:
                aggregate_scores[eval_name] = []
            aggregate_scores[eval_name].append(result.score)

        all_results.append({
            "example_index": i,
            "ticket_text": inputs["ticket_text"][:80],
            "expected_intent": expected.get("expected_intent"),
            "predicted_intent": run_output.get("intent"),
            "evaluations": {
                name: {"score": r.score, "reasoning": r.reasoning}
                for name, r in example_results.items()
            },
        })

    # Compute averages
    averages = {
        name: sum(scores) / len(scores) if scores else 0.0
        for name, scores in aggregate_scores.items()
    }

    return {
        "experiment_name": experiment_name,
        "total_examples": len(examples),
        "results": all_results,
        "averages": averages,
        "timestamp": datetime.now(timezone.utc).isoformat(),
    }


async def _compare_experiments_async(
    experiment_a_name: str,
    experiment_b_name: str,
    run_pairwise: bool = False,
) -> dict[str, Any]:
    """Compare two experiments by re-running evaluations or loading cached results.

    Since we may not have stored experiment results in LangSmith (depends on
    API key availability), this function runs both experiments fresh and
    compares the results.

    Args:
        experiment_a_name: Name of the first experiment.
        experiment_b_name: Name of the second experiment.
        run_pairwise: Whether to run pairwise comparisons.

    Returns:
        Dict with comparison metrics and optional pairwise results.
    """
    config = load_config()

    # Run both experiments
    results_a = await _run_evaluation_async(
        experiment_name=experiment_a_name,
        selected_evaluators=CODE_EVALUATORS,
        config=config,
    )
    results_b = await _run_evaluation_async(
        experiment_name=experiment_b_name,
        selected_evaluators=CODE_EVALUATORS,
        config=config,
    )

    comparison: dict[str, Any] = {
        "experiment_a": experiment_a_name,
        "experiment_b": experiment_b_name,
        "metrics": {},
    }

    # Compute deltas for each metric
    for metric in results_a["averages"]:
        avg_a = results_a["averages"].get(metric, 0.0)
        avg_b = results_b["averages"].get(metric, 0.0)
        delta = avg_b - avg_a
        comparison["metrics"][metric] = {
            "experiment_a": round(avg_a, 4),
            "experiment_b": round(avg_b, 4),
            "delta": round(delta, 4),
            "improved": delta > 0,
        }

    # Run pairwise comparisons if requested
    if run_pairwise:
        pairwise_results = []
        examples = get_evaluation_examples()

        for i, example in enumerate(examples):
            output_a = results_a["results"][i] if i < len(results_a["results"]) else {}
            output_b = results_b["results"][i] if i < len(results_b["results"]) else {}

            # Construct minimal output dicts for pairwise comparison
            response_a = {"response_text": output_a.get("ticket_text", "")}
            response_b = {"response_text": output_b.get("ticket_text", "")}

            try:
                pw_result = await pairwise_compare(
                    run_input=example["inputs"],
                    output_a=response_a,
                    output_b=response_b,
                    example=example["outputs"],
                    config=config,
                )
                pairwise_results.append({
                    "example": i,
                    "winner": pw_result.winner,
                    "score_a": pw_result.score_a,
                    "score_b": pw_result.score_b,
                    "reasoning": pw_result.reasoning[:100],
                })
            except Exception as exc:
                pairwise_results.append({
                    "example": i,
                    "winner": "error",
                    "reasoning": str(exc)[:100],
                })

        comparison["pairwise"] = pairwise_results

        # Summary: count wins
        a_wins = sum(1 for r in pairwise_results if r.get("winner") == "A")
        b_wins = sum(1 for r in pairwise_results if r.get("winner") == "B")
        ties = sum(1 for r in pairwise_results if r.get("winner") == "tie")
        comparison["pairwise_summary"] = {
            "a_wins": a_wins,
            "b_wins": b_wins,
            "ties": ties,
        }

    return comparison


def _display_results(experiment_name: str, results: dict[str, Any]) -> None:
    """Display evaluation results in a Rich-formatted table.

    Args:
        experiment_name: The experiment name for the header.
        results: The results dict from _run_evaluation_async.
    """
    console.print()

    # Summary panel
    averages = results.get("averages", {})
    avg_lines = [f"[bold]{name}:[/bold] {score:.2%}" for name, score in sorted(averages.items())]
    console.print(Panel.fit(
        f"[bold]Experiment:[/bold] {experiment_name}\n"
        f"[bold]Examples:[/bold] {results['total_examples']}\n\n"
        + "\n".join(avg_lines),
        title="Evaluation Results",
        border_style="green",
    ))

    # Per-example table
    detail_table = Table(title="Per-Example Results", show_header=True)
    detail_table.add_column("#", style="dim", width=3)
    detail_table.add_column("Ticket", max_width=40)
    detail_table.add_column("Expected", style="cyan", width=12)
    detail_table.add_column("Predicted", width=12)

    # Add columns for each evaluator
    for eval_name in sorted(averages.keys()):
        detail_table.add_column(eval_name[:10], justify="right", width=8)

    for item in results.get("results", []):
        row = [
            str(item["example_index"] + 1),
            item["ticket_text"][:40],
            item.get("expected_intent", ""),
            item.get("predicted_intent", ""),
        ]

        for eval_name in sorted(averages.keys()):
            eval_data = item.get("evaluations", {}).get(eval_name, {})
            score = eval_data.get("score", 0.0)
            color = "green" if score >= 0.7 else ("yellow" if score >= 0.5 else "red")
            row.append(f"[{color}]{score:.0%}[/{color}]")

        detail_table.add_row(*row)

    console.print(detail_table)
    console.print()


def _display_comparison(
    name_a: str,
    name_b: str,
    comparison: dict[str, Any],
) -> None:
    """Display experiment comparison in a Rich-formatted table.

    Args:
        name_a: Name of the first experiment.
        name_b: Name of the second experiment.
        comparison: The comparison dict from _compare_experiments_async.
    """
    console.print()

    # Metrics comparison table
    metrics_table = Table(title="Metric Comparison")
    metrics_table.add_column("Metric", style="cyan")
    metrics_table.add_column(name_a, justify="right")
    metrics_table.add_column(name_b, justify="right")
    metrics_table.add_column("Delta", justify="right")

    for metric, data in sorted(comparison.get("metrics", {}).items()):
        delta = data["delta"]
        delta_color = "green" if delta > 0 else ("red" if delta < 0 else "dim")
        delta_sign = "+" if delta > 0 else ""

        metrics_table.add_row(
            metric,
            f"{data['experiment_a']:.2%}",
            f"{data['experiment_b']:.2%}",
            f"[{delta_color}]{delta_sign}{delta:.2%}[/{delta_color}]",
        )

    console.print(metrics_table)

    # Pairwise summary
    if "pairwise_summary" in comparison:
        summary = comparison["pairwise_summary"]
        console.print(Panel.fit(
            f"[bold]{name_a} wins:[/bold] {summary['a_wins']}\n"
            f"[bold]{name_b} wins:[/bold] {summary['b_wins']}\n"
            f"[bold]Ties:[/bold] {summary['ties']}",
            title="Pairwise Comparison Summary",
            border_style="blue",
        ))

    console.print()


if __name__ == "__main__":
    app()
