"""Tests for the SciFact loader, with a tiny fake dataset (no download)."""

import json
from collections import namedtuple

from typer.testing import CliRunner

from rag_bench.cli import app
from rag_bench.data import load_corpus, load_qrels, load_queries, prepare

Doc = namedtuple("Doc", "doc_id title text")
Query = namedtuple("Query", "query_id text")
Qrel = namedtuple("Qrel", "query_id doc_id relevance iteration")

DOCS = [
    Doc("d1", "Aspirin", "Aspirin lowers the risk of heart attack."),
    Doc("d2", "Vitamin D", "Vitamin D has no effect on colds."),
    Doc("d3", "Coffee", "Coffee drinkers live longer in this cohort study."),
]
SPLITS = {
    "train": (
        [Query("1", "Aspirin prevents heart attacks"), Query("2", "Coffee is bad")],
        [Qrel("1", "d1", 1, "0"), Qrel("2", "d3", 1, "0")],
    ),
    "test": (
        # query 4 has no label: BEIR lists such claims, the loader must drop them
        [Query("3", "Vitamin D cures colds"), Query("4", "Unlabelled claim")],
        [Qrel("3", "d2", 1, "0"), Qrel("3", "d1", 1, "0"), Qrel("3", "d3", 0, "0")],
    ),
}


class FakeDataset:
    def __init__(self, split):
        self.queries, self.qrels = SPLITS[split]

    def docs_iter(self):
        return iter(DOCS)

    def queries_iter(self):
        return iter(self.queries)

    def qrels_iter(self):
        return iter(self.qrels)


def fake_load(name):
    return FakeDataset(name.rsplit("/", 1)[1])


def test_prepare_writes_files_that_load_back(tmp_path):
    prepare(tmp_path, load=fake_load)

    assert [d["doc_id"] for d in load_corpus(tmp_path)] == ["d1", "d2", "d3"]
    assert [q["query_id"] for q in load_queries("test", tmp_path)] == ["3"]
    assert load_qrels("test", tmp_path) == {"3": {"d2": 1, "d1": 1}}
    assert load_qrels("train", tmp_path) == {"1": {"d1": 1}, "2": {"d3": 1}}


def test_stats_are_computed_and_saved(tmp_path):
    stats = prepare(tmp_path, load=fake_load)

    assert stats["documents"] == 3
    assert stats["test"]["queries"] == 1  # unlabelled query dropped
    assert stats["test"]["relevance_pairs"] == 2  # relevance 0 is not a label
    assert stats["train"]["relevant_docs_per_query_mean"] == 1.0
    assert json.loads((tmp_path / "stats.json").read_text()) == stats


def test_text_with_accents_and_quotes_round_trips(tmp_path, monkeypatch):
    doc = Doc("d1", 'Café "study"', "Effet de la caféine\tsur le sommeil")
    monkeypatch.setitem(globals(), "DOCS", [doc])

    prepare(tmp_path, load=fake_load)

    assert load_corpus(tmp_path)[0] == {"doc_id": "d1", "title": doc.title, "text": doc.text}


def test_prepare_data_command_prints_stats(tmp_path, monkeypatch):
    monkeypatch.setattr("rag_bench.data.ir_datasets.load", fake_load)

    result = CliRunner().invoke(app, ["prepare-data", "--data-dir", str(tmp_path)])

    assert result.exit_code == 0, result.output
    assert "3 documents" in result.output
    assert (tmp_path / "corpus.jsonl").exists()
