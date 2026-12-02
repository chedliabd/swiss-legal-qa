# Data and metrics audit (November 2026)

> **Scope.** This audit describes the **first build, with four laws** (CO, LTF, CP, CPP). The corpus has since
> been changed to 20 laws chosen from the data ([`law_selection.md`](law_selection.md)); the benchmark is now
> stratified by 7 law families and the fine-tuning set uses equal language caps. The findings about the data and
> the parsing bugs still hold, the counts and the retrieval baseline (section 6) are those of the four-law build.
> The `v1` / `v2` names below are that build's; the artifacts of the 20-law build are called `v1`.

Findings from rebuilding everything on a laptop from the public sources. Every number below was
produced by the code in this repo (`scripts/build_datasets.py`, `swiss_legal_qa.corpus.indexing`)
or by a query over the same datasets.

## 1. The saved notebook numbers were stale

The outputs stored in the original fine-tuning notebook came from an **SR 220-only** filter. The
code was later widened to four laws (SR 220, 173.110, 311.0, 312.0) but never re-run.

| | Saved notebook outputs (SR 220 only) | Current code, v1 settings |
|---|---|---|
| Balanced train pool | 3,542 (DE 1,500 / FR 1,500 / IT 542) | 6,459 (DE 1,500 / FR 1,500 / IT 3,459) |
| FT examples after unmasking | 3,334 | **5,997** (IT 3,369 / DE 1,426 / FR 1,202) |
| Targets with >= 1 citation | 58.5% | **73.1%** |

* Train decisions citing an indexed law: 60,918 of 95,356. Italian is now 56% of the v1 set because
  the "keep all Italian" rule was designed when Italian was scarce.
* `checkpoint-443` (443 steps = 3,542 examples at batch 8) was trained on the **older** build, with
  placeholders rehydrated, not on unmasked targets. It must be retrained on the current data.

## 2. The benchmark contains almost no Code of Obligations

Candidate pool: 39,723 decisions (citation_extraction test + validation).

| Law (canonical) | Decisions citing it |
|---|---|
| LTF / BGG (Federal Supreme Court Act) | 29,708 (74.8%) |
| CPP / StPO | 2,039 |
| BV (Constitution) | 1,773 |
| CP / StGB | 1,022 |
| ZGB (Civil Code; the French "CC" is counted separately) | 403 |
| **CO / OR** | **179 (0.45%)** |

* `benchmark_v1` (random 60 per language): 503 of 562 gold citations (89.5%) are LTF/BGG; no CO/OR.
* `benchmark_v2` (`--stratified 20 --bench-pool all`): 20 cases per (language, primary law family),
  family priority CO > CP > CPP > LTF, drawn from all splits minus fine-tuning decision ids, with a
  stratified dev/test split. Candidate buckets are large enough everywhere (smallest: IT/CP = 23).
* On v1 a model is never tested on the Code of Obligations at all. Use v2 and report per law family.

## 3. Corpus parsing bugs (fixed, with regression tests)

Checked on the French SR 220 file:

* **Lettered articles** were stored under their base number: 605 of 2,697 main-body entries (22%),
  e.g. 40a ... 40g all became "40". Correct citations to them would have counted as hallucinations.
  The visible `<num>` renders "Art. 40" + "g" as separate elements.
* **Footnotes** (`<authorialNote>`, amendment history) were embedded as if they were law: ~12% of
  article text in the first 600 CO articles.
* **Repealed articles** (empty body, "Abrogé par ...") and **transitional stubs** (`disp_u2/art_1`, 83
  entries with no text) were indexed. They are now excluded from the index; repealed articles still
  count as *existing* for hallucination checks, transitional stubs do not.
* **Range articles** such as "Art. 627 et 628" must not become `627et` (whitespace handling).
* The French XML reuses the eId `art_221` for what is really Art. 220, so the visible number is
  authoritative and the eId is only a fallback.

Result: 2,780 parsed -> **2,584 searchable** per language, **7,752 vectors** in total
(the original cluster index had 8,340, built from the uncleaned parse). A regression test checks that
each law has the identical set of article numbers in the French, German and Italian editions.

## 4. Metric fixes (`evaluation/`)

* `citation_metrics`: a correct citation to a law outside the index (e.g. ZGB) used to count as a
  **hallucination**. Hallucination is now computed over *verifiable* citations only; the rest is
  reported as `n_unverifiable`. The rate is NaN if an answer has no verifiable citation.
* Aliases: only OR=CO existed. Now OR=CO, BGG=LTF, StGB=CP, StPO=CPP.
* Retrieval evaluation matched on article **number only**, so `StGB Art. 41` hit a gold `OR Art. 41`,
  and "recall@k" was really a hit rate. `evaluation/retrieval.py` is law-aware and reports hit@k,
  recall@k, precision@k, MRR and nDCG@10.

## 5. Still open

* The NLI "faithfulness" check in notebook 04 scores the answer against a fixed hypothesis
  ("cites only articles that exist"), not against the retrieved context as its description says.
  It should be redone with the retrieved articles as premise.
* The fine-tuning target is the court's reasoning, not an answer with cited articles.
* Language balance: equal caps per language (v2 uses 2,000 each) before any retraining.
* No end-to-end result (generated answers) exists yet; that needs a GPU. Retrieval baselines are in section 6.

## 6. First measured result: dense retrieval from case facts

Query = the full case facts (truncated to 3,000 characters), bge-m3, FAISS top-k, law-aware matching,
only gold citations to indexed laws are scored. 95% bootstrap CIs. Per-case results:
`artifacts/runs/retrieval/dense_bge_m3_v1.csv` and `dense_bge_m3_v2.csv`.

| Benchmark | Cases | hit@3 | hit@10 | recall@10 | MRR |
|---|---|---|---|---|---|
| `benchmark_corpus_v1` (random, LTF/BGG-dominated) | 173 | 0.081 | 0.127 [0.081, 0.179] | 0.062 | 0.062 |
| `benchmark_v2` (law-stratified) | 240 | 0.158 | 0.263 [0.212, 0.317] | 0.145 | 0.131 |

`benchmark_v2` by primary law family, hit@10: CP 0.450 [0.317, 0.567], CO 0.333 [0.217, 0.450],
CPP 0.217 [0.117, 0.333], **LTF 0.050 [0.000, 0.117]**. By split: dev 0.217, test 0.308 (intervals overlap).

Reading: retrieving from raw case facts is a real bottleneck, worst for procedural LTF/BGG where the
facts say little about which article the court will cite. Gold is the set of articles the court cited,
so relevant-but-uncited articles count as misses and these numbers understate usefulness. Next:
query condensation, BM25 / hybrid search, a retriever tuned on
(facts -> cited article) pairs. Each is measured on `dev` and reported once on `test`.

## 7. Sequence lengths of the fine-tuning set (v2)

Measured with the Apertus tokenizer on the chat-templated examples of `domain_ft_train_v2` (5,471 examples):

| | tokens |
|---|---|
| mean / median | 877 / 947 |
| 90th / 99th percentile / max | 1,261 / 1,392 / 1,736 |
| total per epoch | 4.8 M |

42.6% of the examples are longer than 1,024 tokens. `notebooks/03_domain_lora_training.ipynb` does not set a
maximum length, and TRL's `SFTConfig` truncates at 1,024 tokens by default (check the installed version), which
would cut the end of the court reasoning, where the citations are. Training must set `max_length` to at least 2,048
explicitly. The benchmark queries (raw case facts) average 645 tokens (maximum 976).

## Reproduce

```bash
python -m swiss_legal_qa.corpus.indexing --force
python scripts/build_datasets.py                                              # v1 settings
python scripts/build_datasets.py --suffix v2 --de-cap 2000 --fr-cap 2000 --it-cap 2000 \
    --stratified 20 --bench-pool all
python scripts/eval_retrieval.py --benchmark benchmark_v2 --name dense_bge_m3_v2
```
