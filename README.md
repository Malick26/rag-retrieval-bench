# rag-retrieval-bench

> Which retrieval method should a RAG system use? A reproducible benchmark of **BM25 vs dense vs hybrid vs reranking (vs late interaction)** on a public corpus — plus a check of how much an **LLM judge agrees with a human**.

**Status:** Step 4 / 15 — BM25 baseline and evaluation (ranx). Dense retriever comes at step 5.

**Cost:** €0. Every model runs locally (open embedding models, rerankers, and a local LLM through Ollama for answers and the judge).

---

Background: [State of the art](STATE_OF_THE_ART.md) — what recent research says about BM25, dense, hybrid, reranking, ColBERT and LLM judges.

## The idea in 5 bullets

- Public corpus with **official relevance labels**: BEIR **SciFact** (5,183 scientific abstracts, 300 test questions).
- Compare 5 retrievers: **BM25**, **dense embeddings**, **hybrid (RRF + weighted)**, **cross-encoder reranking**, **ColBERT late interaction**.
- Metrics: **Recall@k, MRR@10, nDCG@10**, plus latency and index size — with **significance tests**, not just averages.
- Generate answers with an LLM, **grade 30 answers by hand**, and measure the **LLM judge's agreement** with me (Cohen's κ).
- Bonus: a French legal corpus (BSARD) to test if conclusions hold in French.

## Why this project

- Most RAG demos pick "vector search" without measuring. This repo **measures, then decides**.
- It answers the real question behind any LLM-judge eval: *can we trust the judge?*

## Dataset: BEIR SciFact

Scientific claims (the queries) and paper abstracts (the documents). Experts labelled which abstracts support or refute each claim.

| | Documents / queries | Relevance pairs | Relevant docs per query | Words (mean) |
|---|---|---|---|---|
| Corpus | 5,183 abstracts | | | 214.6 (median 204, max 1,541) |
| Train queries | 809 | 919 | 1.14 | 12.3 |
| Test queries | 300 | 339 | 1.13 | 12.5 |

- Counts match the BEIR paper (5,183 docs, 300 test queries), so the download is complete.
- **About 1 relevant document per query**: a retriever that ranks it first wins; that is why MRR and nDCG@10 matter more than Recall@100 here.
- Abstracts are short (about 200 words): **no chunking needed**, one document = one passage.
- Train queries are used only to tune settings (hybrid weight); every reported score is on the 300 test queries.

## Stack (planned)

| Part | Choice |
|---|---|
| Data | `ir_datasets` (BEIR SciFact) |
| BM25 | `bm25s` |
| Dense | `sentence-transformers` (small open embedding model) |
| Reranker | open cross-encoder (`sentence-transformers` CrossEncoder) |
| Late interaction | `pylate` (ColBERT) |
| Metrics + stats | `ranx` |
| Answers + LLM judge | local LLM via Ollama (no paid API) |
| Agreement | `scikit-learn` (Cohen's κ) |
| Env | `uv` |

## Results

Test split, 300 queries. Latency = one query on a laptop CPU (i7-8850H), index already built.

| Retriever | nDCG@10 | MRR@10 | Recall@10 | Recall@100 | Latency p50 / p95 | Significant vs BM25? |
|---|---|---|---|---|---|---|
| BM25 (bm25s, stemming) | **0.686** | 0.649 | 0.819 | 0.913 | 0.25 / 0.41 ms | baseline |

- **BEIR baseline reproduced:** the BEIR paper reports 0.665 with Elasticsearch; 0.686 here is within normal variation for BM25 (tokenizer, stemmer, k1/b settings differ between libraries).
- BM25 is already strong: 91% of relevant abstracts are in its top 100, so a reranker has material to work with.
- Index built in 1 s, queries under 1 ms: this is the speed bar the neural methods must justify.

LLM judge vs human (step 12):

| Judge | Cohen's κ vs human | % agreement |
|---|---|---|
| — | — | — |

## Quick start

Needs [uv](https://docs.astral.sh/uv/).

```bash
uv sync
uv run rag-bench info
uv run rag-bench prepare-data   # downloads SciFact (~3 MB) into data/
uv run rag-bench run --retriever bm25
uv run rag-bench eval --runs bm25
uv run pytest -q
```

## Repo map

- `src/rag_bench/` — the package (`cli.py` = the `rag-bench` command, `data.py` = SciFact loader, `retrievers/` = one file per method, `evaluate.py` = metrics)
- `results/metrics.json` — scores of every retriever (runs themselves are rebuilt, not committed)
- `tests/` — pytest tests
- [STATE_OF_THE_ART.md](STATE_OF_THE_ART.md) — what research says today on retrieval for RAG and LLM judges (read first)

## Progress

- [x] 1. Repo, README, state of the art
- [x] 2. Project skeleton
- [x] 3. Load SciFact + dataset stats
- [x] 4. BM25 baseline (reproduce BEIR)
- [ ] 5. Dense retriever
- [ ] 6. Hybrid (RRF + weighted)
- [ ] 7. Cross-encoder reranking
- [ ] 8. ColBERT late interaction
- [ ] 9. Significance tests + results table
- [ ] 10. Answer generation (30 queries)
- [ ] 11. Blind human grading
- [ ] 12. LLM judge vs human agreement
- [ ] 13. Charts + interpretation
- [ ] 14. CI + one-command reproduction
- [ ] 15. Bonus: French legal corpus (BSARD)
