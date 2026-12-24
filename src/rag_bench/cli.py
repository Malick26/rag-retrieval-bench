"""Command line entry point: `uv run rag-bench <command>`."""

import platform

import typer
from rich.console import Console

from rag_bench import __version__

app = typer.Typer(help="Benchmark retrieval methods for RAG.", no_args_is_help=True)
console = Console()


@app.callback()
def main() -> None:
    """Benchmark retrieval methods for RAG on BEIR SciFact."""


@app.command()
def info() -> None:
    """Show the package version and Python version."""
    console.print(f"rag-bench {__version__} (Python {platform.python_version()})")
