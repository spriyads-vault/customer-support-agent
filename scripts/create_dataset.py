"""
Seed script to create the evaluation dataset in LangSmith.

Creates a 'customer-support-eval-v1' dataset containing 20 realistic
customer support tickets with ground-truth labels. This dataset is used
by the evaluation runner (evals/run_evals.py) for offline experiments.

Usage:
    python scripts/create_dataset.py
"""

from __future__ import annotations

import sys
from pathlib import Path

from rich.console import Console

# Ensure src directory is on the path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

from agent.config import configure_logging, load_config
from evals.datasets import DATASET_NAME, EVALUATION_EXAMPLES, create_evaluation_dataset

console = Console()


def main() -> None:
    """Create the evaluation dataset in LangSmith.

    Loads the agent configuration, initialises the LangSmith client,
    and creates (or verifies) the evaluation dataset with all 20 examples.

    Raises:
        SystemExit: If the LangSmith client cannot be initialised.
    """
    config = load_config()
    configure_logging(config)

    console.print(f"[bold]Creating dataset:[/bold] {DATASET_NAME}")
    console.print(f"[bold]Examples:[/bold] {len(EVALUATION_EXAMPLES)}")

    try:
        dataset = create_evaluation_dataset()
        console.print(
            f"[green]Dataset '{DATASET_NAME}' is ready with "
            f"{len(EVALUATION_EXAMPLES)} examples.[/green]"
        )
    except RuntimeError as exc:
        console.print(f"[red]Error: {exc}[/red]")
        console.print(
            "[dim]Ensure LANGSMITH_API_KEY is set in your .env file.[/dim]"
        )
        sys.exit(1)


if __name__ == "__main__":
    main()
