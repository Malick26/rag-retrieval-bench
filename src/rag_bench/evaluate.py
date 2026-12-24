"""IR metrics with ranx: how well does each run rank the labelled documents?"""

import json
from pathlib import Path

from ranx import Qrels, Run, evaluate

from rag_bench.runs import Retrieval

METRICS = ["ndcg@10", "mrr@10", "recall@5", "recall@10", "recall@100"]
RESULTS_FILE = Path("results/metrics.json")


def score(retrieval: Retrieval, qrels: dict[str, dict[str, int]]) -> dict[str, float]:
    """Mean of each metric over the labelled queries. A query with no result scores 0."""
    run = {qid: retrieval.run.get(qid, {}) for qid in qrels}
    run = {qid: docs if docs else {"__none__": 0.0} for qid, docs in run.items()}
    values = evaluate(Qrels(qrels), Run(run, name=retrieval.name), METRICS, make_comparable=True)
    return {metric: round(float(values[metric]), 4) for metric in METRICS}


def save_results(name: str, row: dict, path: Path = RESULTS_FILE) -> dict:
    """Add or replace one retriever's row in results/metrics.json (committed to git)."""
    path.parent.mkdir(parents=True, exist_ok=True)
    results = json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}
    results[name] = row
    path.write_text(json.dumps(results, indent=2), encoding="utf-8")
    return results
