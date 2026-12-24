# State of the art — Retrieval for RAG, and trusting LLM judges

*Last updated: December 2026. Sources at the end.*

---

## 1. Why retrieval is the part that matters

A RAG system = **retriever** (find passages) + **generator** (LLM writes the answer from them). A recent controlled study on ~464k arXiv papers (2026) found that **most of the quality difference between RAG strategies came from whether the right document was retrieved**, not from how the LLM used it. In other words: if retrieval misses, no prompt will save you. That is why this project benchmarks retrieval first, with proper IR metrics, and only then looks at generated answers.

## 2. The four (five) families of retrievers

**Lexical — BM25.** Scores documents by exact word overlap, weighted by rarity (IDF) and length. 30 years old, still a hard baseline. The **BEIR** benchmark (2021) showed that many early neural retrievers *lost* to BM25 when used outside the domain they were trained on ("zero-shot"). Modern libraries like **bm25s** make BM25 very fast in pure Python. Strengths: exact terms, rare names, codes, numbers. Weakness: synonyms and paraphrases.

**Dense — bi-encoder embeddings.** Query and documents are turned into vectors; similarity = cosine. Strong at meaning and paraphrase. Model choice is guided by the **MTEB** leaderboard (Massive Text Embedding Benchmark), but MTEB scores are averages over many tasks and some models are trained on data close to the test sets — always re-measure on *your* corpus. Small models (≈30–130M parameters, e.g. BGE-small/E5-small family) are often "good enough" and run on a laptop CPU.

**Hybrid — combine both.** Two common ways:
- **Reciprocal Rank Fusion (RRF)**: score = Σ 1/(k + rank). Uses ranks only, no tuning except k (usually 60). Simple and robust.
- **Weighted score interpolation**: α·dense + (1−α)·BM25 after normalising scores. Needs α tuned on a **dev set**, never on the test set.

The common claim "hybrid is always better" is **too simple**. A 2026 diagnostic study ("The Fusion Tax") on seven BEIR datasets found that hybrid **improves the average** nDCG@10 on all of them, **but hurts 8–21% of individual queries**, and losses are as large as gains. RRF shines when BM25 and dense are roughly equally good (e.g. TREC-COVID, NFCorpus) and can hurt when one retriever clearly dominates. **Per-query win/loss analysis** is therefore part of state-of-the-art reporting, and this project includes it.

**Reranking — cross-encoders (and LLM rerankers).** A second stage: take the top 50–100 candidates and re-score each (query, passage) pair jointly with a cross-encoder. Much more accurate, much slower (cost grows with the number of candidates). LLMs can also rerank lists ("listwise" reranking), and a 2025 study showed **small embeddings + LLM reranking** can beat bigger embedding models. In the 2026 arXiv RAG study, among single-vector pipelines, **reranking was the change that actually helped**, while query rewriting alone and multi-query fusion often hurt.

**Late interaction — ColBERT.** Keeps one vector **per token** and matches query tokens to document tokens (MaxSim). Quality close to cross-encoders at near-retrieval speed, at the cost of a larger index. In the same 2026 arXiv study, ColBERT roughly **doubled gold-paper retrieval** (Hit@3 ~93% vs ~47%) over the single-vector pipeline. Libraries like **PyLate** make it easy to try. Including it is a clear "state-of-the-art" signal.

Other recent ideas worth knowing (mention, don't necessarily build): **contextual retrieval** (prepending an LLM-written context sentence to each chunk before indexing), **learned sparse retrieval** (SPLADE), **agentic retrieval** (the LLM decides when and how to search — but the 2026 study found a single-tool-call agent was *not* better than classic RAG).

## 3. How retrieval is measured

You need **qrels**: for each query, which documents are relevant. That's why we use a corpus that already has them (BEIR SciFact). Building qrels yourself is the most expensive part of any retrieval benchmark.

- **Recall@k** — share of relevant documents found in the top k. For RAG, Recall@k with k = number of passages you give the LLM is the most "business" metric: if it's not in the context, the LLM can't use it.
- **MRR@k** — 1 / rank of the first relevant document. Good when one good passage is enough.
- **nDCG@10** — rewards putting relevant documents high, supports graded relevance. Standard headline metric of BEIR/MTEB.
- **Significance.** Differences of 1–2 points on 300 queries can be noise. Use **paired tests** (paired t-test or randomisation/bootstrap) with correction for multiple comparisons; `ranx` does this in one call.
- **Sanity check.** Reproduce a published number first (BEIR reports BM25 nDCG@10 ≈ 0.665 on SciFact). If you can't reproduce the baseline, your pipeline has a bug.
- **Efficiency.** Latency per query (p50/p95), index build time, index size in MB. A retriever that is 2 points better and 20× slower may be the wrong choice.

## 4. Evaluating generated answers — and the LLM-judge problem

End-to-end RAG answers are often scored by an **LLM-as-a-judge** (frameworks: **RAGAS** – faithfulness, answer relevance, context precision/recall; **ARES**; **DeepEval**). Cheap and scalable, but:

- **Known biases** (Zheng et al., 2023 and many follow-ups): position bias, verbosity bias (longer = better), self-preference (a model favours its own outputs), sensitivity to the rubric wording.
- **Correlation is not agreement.** The "Judge's Verdict" study (2025) tested 54 LLM judges against humans and argues that **correlation alone is insufficient**: a judge can correlate well but be systematically harsher. They use **Cohen's κ** and compare it to the **human–human κ** (≈0.80 in their data). Judges with κ < 0.61 were considered poorly aligned. Model size did not predict judge quality.
- **Criterion drift.** A NeurIPS 2026 paper audits whether RAG judges actually measure the criterion they are asked about (e.g. "faithfulness") or get swayed by metadata and surface cues.

**What "settling the judge question" looks like in practice:**
1. Write a short, explicit **rubric** (e.g. correctness 0/1/2, faithfulness to sources 0/1).
2. Grade ~30 answers **yourself, blind** (without seeing the judge's grades or which retriever produced them).
3. Optionally re-grade 10 of them a week later → your **intra-rater agreement** (how consistent you are). That is your ceiling.
4. Run the LLM judge with the same rubric; compute **Cohen's κ** (weighted κ for ordinal 0/1/2), % agreement, a **confusion matrix**, and a **bootstrap confidence interval** for κ (30 items gives a wide interval — say so).
5. Test **biases**: swap order of sources, pad an answer with fluff, see if scores move.
6. Conclude: "the judge agrees with me at κ = X (CI …), comparable/not comparable to my self-agreement of Y → usable for Z, not for W."

## 5. Corpus choice

- **BEIR SciFact** (main): small (5,183 abstracts), official qrels, train/test split (use *train* queries as dev to tune hybrid α), fast on a laptop, published baselines to compare with. No chunking problem: each document is an abstract.
- **BSARD** (bonus): Belgian Statutory Article Retrieval Dataset — **French** legal questions, ~22.6k law articles, expert relevance labels. Matches the "lois" idea and the French job market. Licence is non-commercial (fine for a portfolio).
- Wikipedia / raw arXiv: good corpora, but **no ready-made relevance labels** → you would have to create them (or generate synthetic queries, which inflates scores because the question is written from the document).

## 6. What would make this project "state of the art" (beyond the brief)

- Reproduce the BEIR BM25 baseline before anything else.
- Add **ColBERT** (late interaction) as a 5th system.
- **Per-query win/loss** analysis of hybrid vs dense (the "fusion tax").
- **Significance tests** + effect sizes, not just averages.
- **Cost/latency/index-size** table next to quality.
- Tune hybrid α on train queries only; report it.
- Judge study with κ + bootstrap CI + bias probes + your own intra-rater agreement.
- Bonus French corpus to test whether conclusions transfer.

## 7. Honest limits

- SciFact is scientific English; conclusions may not transfer to enterprise documents.
- 30 human grades → wide κ confidence interval. Say it.
- One annotator (you) → the "human" reference is itself noisy.

---

## Sources

- BEIR benchmark (Thakur et al., 2021) — https://arxiv.org/abs/2104.08663
- MTEB leaderboard — https://huggingface.co/spaces/mteb/leaderboard
- "The Fusion Tax: A Diagnostic Analysis of When Hybrid Retrieval Hurts" (2026) — https://arxiv.org/pdf/2610.30612
- "Re-ranking and Late Interaction Drive Retrieval Quality: A Controlled Comparison of RAG Strategies for Scientific QA" (2026) — https://arxiv.org/pdf/2609.38473
- "Rethinking Hybrid Retrieval: When Small Embeddings and LLM Re-ranking Beat Bigger Models" (2025) — https://arxiv.org/abs/2506.00049
- Reciprocal Rank Fusion (Cormack et al., SIGIR 2009) — https://plg.uwaterloo.ca/~gvcormac/cormacksigir09-rrf.pdf
- ColBERTv2 — https://arxiv.org/abs/2112.01488 · PyLate — https://github.com/lightonai/pylate
- bm25s — https://github.com/xhluca/bm25s
- ranx (metrics + statistical tests) — https://github.com/AmenRa/ranx
- "Judge's Verdict: LLM judge capability through human agreement" (2025) — https://arxiv.org/abs/2510.09738
- "Do LLM Judges Measure What We Mean? Auditing Criterion Alignment … in RAG Evaluation" (NeurIPS 2026) — https://neurips.cc/virtual/2026/178300
- Judging LLM-as-a-Judge (MT-Bench, biases) — https://arxiv.org/abs/2306.05685
- RAGAS — https://arxiv.org/abs/2309.15217 · ARES — https://arxiv.org/abs/2311.09476
- BSARD (French statutory article retrieval) — https://arxiv.org/abs/2108.11792
- ir_datasets (BEIR loaders) — https://ir-datasets.com/beir.html
