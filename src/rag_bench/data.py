"""Download BEIR SciFact with ir_datasets and save it as simple local files.

Files written to `data/`:
- corpus.jsonl          one line per document: {"doc_id", "title", "text"}
- queries_{split}.jsonl one line per query:    {"query_id", "text"}
- qrels_{split}.tsv     query_id <tab> doc_id <tab> relevance
- stats.json            dataset statistics (also shown in the README)
"""

import csv
import json
import statistics
from collections.abc import Callable, Iterable
from pathlib import Path

import ir_datasets

DATA_DIR = Path("data")
DATASET = "beir/scifact"
SPLITS = ("train", "test")


def _write_jsonl(path: Path, rows: Iterable[dict]) -> int:
    count = 0
    with path.open("w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
            count += 1
    return count


def read_jsonl(path: Path) -> list[dict]:
    with path.open(encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def load_corpus(data_dir: Path = DATA_DIR) -> list[dict]:
    return read_jsonl(data_dir / "corpus.jsonl")


def load_queries(split: str, data_dir: Path = DATA_DIR) -> list[dict]:
    return read_jsonl(data_dir / f"queries_{split}.jsonl")


def load_qrels(split: str, data_dir: Path = DATA_DIR) -> dict[str, dict[str, int]]:
    """Relevance labels as {query_id: {doc_id: relevance}} (the format ranx expects)."""
    qrels: dict[str, dict[str, int]] = {}
    with (data_dir / f"qrels_{split}.tsv").open(encoding="utf-8") as f:
        for query_id, doc_id, relevance in csv.reader(f, delimiter="\t"):
            qrels.setdefault(query_id, {})[doc_id] = int(relevance)
    return qrels


def _words(text: str) -> int:
    return len(text.split())


def compute_stats(corpus: list[dict], queries: dict, qrels: dict) -> dict:
    """Numbers that describe the dataset (lengths in words, split on spaces)."""
    doc_lengths = [_words(f"{d['title']} {d['text']}") for d in corpus]
    stats: dict = {
        "documents": len(corpus),
        "doc_words_mean": round(statistics.mean(doc_lengths), 1),
        "doc_words_median": statistics.median(doc_lengths),
        "doc_words_max": max(doc_lengths),
    }
    for split in queries:
        labelled = [q for q in queries[split] if q["query_id"] in qrels[split]]
        relevant_per_query = [len(qrels[split][q["query_id"]]) for q in labelled]
        stats[split] = {
            "queries": len(queries[split]),
            "queries_with_labels": len(labelled),
            "relevance_pairs": sum(relevant_per_query),
            "relevant_docs_per_query_mean": round(statistics.mean(relevant_per_query), 2),
            "query_words_mean": round(statistics.mean(_words(q["text"]) for q in labelled), 1),
        }
    return stats


def prepare(
    data_dir: Path = DATA_DIR,
    load: Callable | None = None,
    dataset: str = DATASET,
) -> dict:
    """Download SciFact (cached by ir_datasets), write the local files, return stats."""
    load = load or ir_datasets.load
    data_dir.mkdir(parents=True, exist_ok=True)

    test = load(f"{dataset}/test")  # train and test share the same corpus
    corpus = [{"doc_id": d.doc_id, "title": d.title, "text": d.text} for d in test.docs_iter()]
    _write_jsonl(data_dir / "corpus.jsonl", corpus)

    queries: dict[str, list[dict]] = {}
    qrels: dict[str, dict[str, dict[str, int]]] = {}
    for split in SPLITS:
        ds = load(f"{dataset}/{split}")
        qrels[split] = {}
        with (data_dir / f"qrels_{split}.tsv").open("w", encoding="utf-8", newline="") as f:
            writer = csv.writer(f, delimiter="\t", lineterminator="\n")
            for qrel in ds.qrels_iter():
                if qrel.relevance > 0:
                    writer.writerow([qrel.query_id, qrel.doc_id, qrel.relevance])
                    qrels[split].setdefault(qrel.query_id, {})[qrel.doc_id] = qrel.relevance
        # BEIR lists all SciFact claims in each split: keep only the ones with labels
        queries[split] = [
            {"query_id": q.query_id, "text": q.text}
            for q in ds.queries_iter()
            if q.query_id in qrels[split]
        ]
        _write_jsonl(data_dir / f"queries_{split}.jsonl", queries[split])

    stats = compute_stats(corpus, queries, qrels)
    (data_dir / "stats.json").write_text(json.dumps(stats, indent=2), encoding="utf-8")
    return stats
