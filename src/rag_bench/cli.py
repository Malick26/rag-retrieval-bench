"""Command line entry point: `uv run rag-bench <command>`."""

import platform
from pathlib import Path
from typing import Annotated

import typer
from rich.console import Console
from rich.table import Table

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


@app.command("prepare-data")
def prepare_data(
    data_dir: Annotated[Path, typer.Option(help="Where to write the files.")] = Path("data"),
) -> None:
    """Download BEIR SciFact, save corpus / queries / qrels and print dataset stats."""
    from rag_bench.data import prepare

    stats = prepare(data_dir)
    console.print(
        f"Corpus: {stats['documents']:,} documents, {stats['doc_words_mean']} words on average "
        f"(median {stats['doc_words_median']}, max {stats['doc_words_max']})"
    )
    table = Table("Split", "Queries", "Relevance pairs", "Relevant docs / query", "Query words")
    for split in ("train", "test"):
        s = stats[split]
        table.add_row(
            split,
            str(s["queries"]),
            str(s["relevance_pairs"]),
            str(s["relevant_docs_per_query_mean"]),
            str(s["query_words_mean"]),
        )
    console.print(table)
    console.print(f"Files written to {data_dir}/ (stats in {data_dir}/stats.json)")
