"""BM25 + metrics on a tiny corpus where the right answer is obvious."""

import pytest

from rag_bench.evaluate import save_results, score
from rag_bench.retrievers import bm25
from rag_bench.runs import Retrieval, load_run, save_run

CORPUS = [
    {"doc_id": "d1", "title": "Aspirin", "text": "Aspirin lowers the risk of heart attacks."},
    {"doc_id": "d2", "title": "Vitamin D", "text": "Vitamin D supplements do not prevent colds."},
    {"doc_id": "d3", "title": "Coffee", "text": "Drinking coffee is linked to a longer life."},
]
QUERIES = [
    {"query_id": "q1", "text": "Does aspirin reduce heart attack risk?"},
    {"query_id": "q2", "text": "vitamin d and the common cold"},
    {"query_id": "q3", "text": "zebra"},  # no word in common with any document
]
QRELS = {"q1": {"d1": 1}, "q2": {"d2": 1}, "q3": {"d3": 1}}


def test_bm25_ranks_the_matching_document_first():
    result = bm25.retrieve(CORPUS, QUERIES, k=10)

    assert next(iter(result.run["q1"])) == "d1"
    assert next(iter(result.run["q2"])) == "d2"
    assert result.run["q3"] == {}  # zero-score documents are not returned
    assert len(result.latencies_ms) == 3


def test_stemming_matches_word_forms():
    # "attacks" in the document, "attack" in the query: same stem
    result = bm25.retrieve(CORPUS, [{"query_id": "q", "text": "attack"}], k=10)
    assert list(result.run["q"]) == ["d1"]


def test_perfect_run_scores_one_and_empty_query_scores_zero():
    perfect = Retrieval("p", {}, {"q1": {"d1": 1.0}, "q2": {"d2": 1.0}})
    assert score(perfect, {"q1": {"d1": 1}, "q2": {"d2": 1}})["ndcg@10"] == 1.0

    half = Retrieval("h", {}, {"q1": {"d1": 1.0}})  # q2 missing from the run
    metrics = score(half, {"q1": {"d1": 1}, "q2": {"d2": 1}})
    assert metrics["ndcg@10"] == pytest.approx(0.5)
    assert metrics["recall@100"] == pytest.approx(0.5)


def test_mrr_rewards_rank_position():
    second = Retrieval("s", {}, {"q1": {"d9": 2.0, "d1": 1.0}})  # right doc at rank 2
    assert score(second, {"q1": {"d1": 1}})["mrr@10"] == pytest.approx(0.5)


def test_runs_and_results_round_trip(tmp_path):
    result = bm25.retrieve(CORPUS, QUERIES, k=10)
    save_run(result, tmp_path)
    loaded = load_run("bm25", tmp_path)
    assert loaded.run == result.run
    assert set(loaded.latency_summary()) == {"p50_ms", "p95_ms"}

    path = tmp_path / "metrics.json"
    save_results("bm25", {"ndcg@10": 0.5}, path)
    assert save_results("dense", {"ndcg@10": 0.7}, path) == {
        "bm25": {"ndcg@10": 0.5},
        "dense": {"ndcg@10": 0.7},
    }
