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


RETRIEVERS = ["bm25"]


@app.command()
def run(
    retriever: Annotated[str, typer.Option(help=f"One of: {', '.join(RETRIEVERS)}")] = "bm25",
    split: Annotated[str, typer.Option(help="Query split: test or train.")] = "test",
    k: Annotated[int, typer.Option(help="Documents kept per query.")] = 100,
    data_dir: Annotated[Path, typer.Option()] = Path("data"),
) -> None:
    """Retrieve the top-k documents for every query and save the run in runs/."""
    from rag_bench.data import load_corpus, load_queries
    from rag_bench.runs import save_run

    if retriever not in RETRIEVERS:
        raise typer.BadParameter(f"unknown retriever {retriever!r}, choose from {RETRIEVERS}")
    corpus, queries = load_corpus(data_dir), load_queries(split, data_dir)

    from rag_bench.retrievers import bm25

    result = bm25.retrieve(corpus, queries, k=k)
    if split != "test":
        result.name = f"{result.name}_{split}"
    path = save_run(result)
    console.print(
        f"{result.name}: {len(result.run)} queries, index built in {result.index_seconds:.1f} s, "
        f"latency {result.latency_summary()} -> {path}"
    )


@app.command("eval")
def eval_runs(
    runs: Annotated[list[str], typer.Option(help="Run names in runs/ (repeat the option).")],
    split: Annotated[str, typer.Option()] = "test",
    data_dir: Annotated[Path, typer.Option()] = Path("data"),
) -> None:
    """Score runs with nDCG@10, MRR@10 and Recall@k; save them in results/metrics.json."""
    from rag_bench.data import load_qrels
    from rag_bench.evaluate import METRICS, save_results, score
    from rag_bench.runs import load_run

    qrels = load_qrels(split, data_dir)
    table = Table("Run", *METRICS, "p50 ms", "p95 ms")
    for name in runs:
        retrieval = load_run(name)
        metrics = score(retrieval, qrels)
        latency = retrieval.latency_summary()
        save_results(name, {**metrics, **latency, "params": retrieval.params, "split": split})
        table.add_row(
            name,
            *(f"{metrics[m]:.3f}" for m in METRICS),
            str(latency.get("p50_ms", "")),
            str(latency.get("p95_ms", "")),
        )
    console.print(table)
