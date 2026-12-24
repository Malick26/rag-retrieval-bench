# rag-retrieval-bench

> Which retrieval method should a RAG system use? A reproducible benchmark of **BM25 vs dense vs hybrid vs reranking (vs late interaction)** on a public corpus — plus a check of how much an **LLM judge agrees with a human**.

**Status:** Step 3 / 15 — SciFact downloaded and described. First retriever (BM25) comes at step 4.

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

_Coming at step 9._

| Retriever | nDCG@10 | Recall@100 | MRR@10 | Latency / query | Significant vs BM25? |
|---|---|---|---|---|---|
| — | — | — | — | — | — |

| Judge | Cohen's κ vs human | % agreement |
|---|---|---|
| — | — | — |

## Quick start

Needs [uv](https://docs.astral.sh/uv/).

```bash
uv sync
uv run rag-bench info
uv run rag-bench prepare-data   # downloads SciFact (~3 MB) into data/
uv run pytest -q
```

## Repo map

- `src/rag_bench/` — the package (`cli.py` = the `rag-bench` command, `data.py` = SciFact loader)
- `tests/` — pytest tests
- [STATE_OF_THE_ART.md](STATE_OF_THE_ART.md) — what research says today on retrieval for RAG and LLM judges (read first)

## Progress

- [x] 1. Repo, README, state of the art
- [x] 2. Project skeleton
- [x] 3. Load SciFact + dataset stats
- [ ] 4. BM25 baseline (reproduce BEIR)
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
