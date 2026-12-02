# Retrieval results (20-law corpus)

> **First benchmark (252 cases, 126 dev + 126 test).** The numbers below come from the first, small benchmark. It was too small to tell
> keyword search from dense search (95% margin of about ±7 points per rate), so retrieval is now evaluated on a larger benchmark of
> about 1,800 cases built from the same pool (`retrieval_benchmark_v1`, see the last section). The end-to-end benchmark was
> enlarged to 630 cases at the same time. The first-benchmark results are kept because they show why.

Query = the case facts (up to 3,000 characters). The index holds 19,500 article vectors (bge-m3, flat inner product). A case is a
**hit@k** if at least one article the court cited is among the first k results. MRR is the mean of 1/(position of the first cited article).
Only cited articles of the 20 indexed laws are scored. The benchmark has 126 dev and 126 test cases (18 per law family in each).

## Protocol

Choices were made on **dev**; **test** was scored once, at the end (`scripts/retrieval_experiments.py --split test --final`).
13 runs were tried on dev (`artifacts/runs/retrieval/dev_log.csv`): dense search with shorter queries, BM25 with and without a crude
stemmer (first 6 letters of each word), and dense + BM25 merged with reciprocal rank fusion. The configuration chosen on dev was
`hybridp6` (dense + BM25 on 6-letter stems).

## Results

| | split | hit@1 | hit@5 | hit@10 | MRR |
|---|---|---|---|---|---|
| Dense (baseline) | dev | 8.7% | 19.8% | 22.2% | 0.137 |
| Hybrid (`hybridp6`) | dev | 11.9% | 22.2% | 26.2% | 0.176 |
| Dense (baseline) | **test** | 7.1% | 17.5% | 23.8% | 0.122 |
| Hybrid (`hybridp6`) | **test** | 7.1% | 18.3% | 23.8% | 0.119 |

* On dev the hybrid ranked better (MRR +0.039, 95% interval [+0.010, +0.072]). **On test the difference vanished**
  (MRR -0.003 [-0.046, +0.039]; hit@5 +0.8 points [-4.8, +7.1]; hit@10 0.0). The dev gain was largely selection luck: the best of 13
  runs on 126 cases looks better than it is.
* **Reported retrieval quality: about 18% hit@5 and 24% hit@10** from the raw case facts, with or without keyword search.
* Shorter queries did not help (600 characters: hit@5 -5.6 points on dev).
* Giving the model 10 instead of 5 articles would add little: on dev the top 5 contains 30 of the 383 cited articles and the top 10 contains
  36; 5 of 126 cases get their first cited article between rank 6 and 10.

## Why retrieval is hard here

The gold is the set of articles the court **cited**, not the set of relevant articles. About a quarter of the benchmark (the `cross_cutting`
stratum: LTF and the Constitution only) cites procedure and constitutional guarantees that the facts do not mention; retrieval finds
a cited article for 1 of those 36 dev cases and 0 of 18 on test. Relevant-but-uncited articles count as misses, so these numbers understate
how useful the retrieved articles are; the end-to-end evaluation (notebook 04) is what measures that.

## Larger retrieval benchmark (replaces the first one for retrieval claims)

* **Why:** retrieval needs no language model (about 0.3 s per case), so the benchmark can be 7 times larger at no GPU cost. With about 900
  dev cases the 95% margin on a rate of 20% is about ±2.6 points.
* **What:** `retrieval_benchmark_v1`, up to 95 cases per (language, law family) cell, 1,827 cases (922 dev, 905 test); the 630-case
  end-to-end benchmark is nested inside it with the same dev/test assignment. Smaller cells are kept whole (Italian: criminal 31,
  administrative 37, criminal procedure 53, private 91). All training decisions are excluded.
* **Protocol:** only three configurations are compared (`dense`, `bm25p6`, `hybridp6`), fixed before looking at this benchmark; the
  test half is scored once with `--final`:

```bash
python scripts/retrieval_experiments.py --benchmark retrieval_benchmark_v1 --split dev  --configs dense,bm25p6,hybridp6 --depths
python scripts/retrieval_experiments.py --benchmark retrieval_benchmark_v1 --split test --final --configs dense,hybridp6
```

* **Caveat:** the dev/test assignment of the new benchmark is drawn again, so some of its test cases can coincide with cases of the first
  benchmark's dev half, which was used to choose `hybridp6`. The overlap is largest in the small Italian cells; the effect on a choice
  that was already within the noise is small.

### Results on the large dev set (922 cases)

| | hit@1 | hit@5 | hit@10 | MRR |
|---|---|---|---|---|
| **Dense** (vectors only) | 7.6% | **16.1%** [13.6, 18.4] | 20.5% | **0.119** |
| BM25 on 6-letter stems | 5.2% | 13.1% [11.1, 15.3] | 18.7% | 0.095 |
| Hybrid (`hybridp6`) | 6.7% | 15.7% [13.3, 18.1] | 20.2% | 0.115 |

Paired differences with dense (same cases, 95% interval): BM25 hit@5 -2.9 points [-5.5, -0.3] and MRR -0.024 [-0.042, -0.006], i.e. **worse**;
hybrid hit@5 -0.3 points [-2.5, +1.8], MRR -0.004 [-0.017, +0.009], i.e. **no difference**. Hybrid is better than BM25 alone
(hit@5 +2.6 points, MRR +0.020).

* **The advantage of keyword search seen on the first 126 dev cases was noise.** The large set, which is 7 times bigger, shows none.
* **Decision (dev, three pre-declared configurations): plain dense retrieval is used for RAG** (`RETRIEVAL = 'dense'`): it is at least as good as
  the others and the simplest. The retrieval level is about **16% hit@5 and 20% hit@10**, lower than the 20% and 22% of the small set.
* The methods are complementary by family (BM25 and hybrid are better on civil and criminal procedure, dense on criminal and social
  insurance), but each family has about 130 cases (margin about ±6 points) and the net effect is zero.
* Hybrid has a higher ceiling deep in the list (a cited article within the top 100: 51.4% against 43.7% for dense), which only a later stage
  that reorders candidates could use; at the top 5 the model sees, it adds nothing.

### Results on the test half (905 cases, scored once with `--final`, 2026-11-30)

| | hit@1 | hit@5 | hit@10 | MRR | nDCG@10 |
|---|---|---|---|---|---|
| **Dense** (the retriever used for RAG) | 7.0% | **15.7%** [13.5, 18.2] | 20.0% [17.5, 22.7] | **0.110** | 0.086 |
| Hybrid (`hybridp6`) | 6.4% | 14.5% [12.3, 16.9] | 19.2% [16.8, 21.9] | 0.099 | 0.080 |

Paired difference hybrid minus dense (same 905 cases, 95% interval): hit@5 -1.2 points [-3.3, +0.9], hit@10 -0.8 points [-3.1, +1.6],
MRR -0.010 [-0.024, +0.003]. All intervals contain zero, so the test half confirms the dev result: **the hybrid does not beat dense
retrieval**, and dense stays the retriever of the RAG pipelines.

* **Dev and test agree** (dense hit@5 16.1% on dev, 15.7% on test; hit@10 20.5% and 20.0%). The retrieval level to quote is
  **about 16% hit@5 and 20% hit@10**, for the exact-citation metric on this benchmark.
* **By language (hit@5, dense / hybrid), descriptive only:** German 17.0 / 14.0, French 19.8 / 17.3, Italian 8.5 / 11.3. The Italian
  advantage of the hybrid points the same way on dev (15.2 / 18.4), but each language has 250 to 340 cases (margin about ±4 to ±5 points),
  it was not a pre-declared test, and switching retriever per language now would be a choice made after looking at test. Not used.
* The test half has been used for this one comparison. No retrieval configuration is changed after it.
