"""BM25 lexical retriever with bm25s (English stop words + Snowball stemmer)."""

import time

import bm25s
import Stemmer

from rag_bench.runs import Retrieval

_stemmer = Stemmer.Stemmer("english")


def _tokenize(texts: list[str]):
    return bm25s.tokenize(texts, stopwords="en", stemmer=_stemmer, show_progress=False)


def doc_text(doc: dict) -> str:
    """BEIR convention: title and abstract are searched together."""
    return f"{doc['title']} {doc['text']}".strip()


def retrieve(
    corpus: list[dict],
    queries: list[dict],
    k: int = 100,
    k1: float = 1.5,
    b: float = 0.75,
) -> Retrieval:
    """Index the corpus, then search each query one by one (to time each query)."""
    doc_ids = [d["doc_id"] for d in corpus]

    start = time.perf_counter()
    model = bm25s.BM25(k1=k1, b=b)
    model.index(_tokenize([doc_text(d) for d in corpus]), show_progress=False)
    index_seconds = time.perf_counter() - start

    k = min(k, len(corpus))
    run: dict[str, dict[str, float]] = {}
    latencies_ms: list[float] = []
    for query in queries:
        start = time.perf_counter()
        tokens = _tokenize([query["text"]])
        indices, scores = model.retrieve(tokens, k=k, show_progress=False)
        latencies_ms.append((time.perf_counter() - start) * 1000)
        run[query["query_id"]] = {
            doc_ids[i]: float(s) for i, s in zip(indices[0], scores[0], strict=True) if s > 0
        }

    return Retrieval(
        name="bm25",
        params={"k1": k1, "b": b, "k": k, "stemmer": "english", "stopwords": "en"},
        run=run,
        latencies_ms=latencies_ms,
        index_seconds=index_seconds,
    )
