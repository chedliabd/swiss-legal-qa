# Where do legal answers invent their citations?

**Five ways of answering Swiss federal-law questions with one 8-billion-parameter model, compared on citation accuracy (French, German, Italian).**

*Project report. Status: complete. The test half of the benchmark was generated and scored once (2026-12-02), after the choices below were fixed on the development half.*

---

## 1. Summary

Language models that answer legal questions cite articles that do not exist. This project measures how much that happens for Swiss federal law and which standard remedy reduces it, using one open model (Apertus-8B-Instruct) for every setup, so that only the method changes:

1. **Zero-shot**: the model answers from the case facts alone.
2. **RAG**: the five most similar articles of a 20-law corpus are added to the prompt.
3. **Fine-tuned**: a LoRA adapter trained on 5,502 real court decisions (facts → the court's considerations).
4. **Fine-tuned + RAG**: the adapter, with retrieved articles.
5. **Fine-tuned with articles (RAFT-style)**: a second adapter trained with five articles in every training prompt, so that it learns to work with context.

Results on the **test half** (315 cases, three languages, generated once):

* **Fine-tuning removes most invented citations.** Answers with at least one invented citation: 10.8% zero-shot → 1.3% fine-tuned, 0.6% fine-tuned + RAG, 0.3% RAFT-style (about -10 points against zero-shot, intervals exclude 0). Citation F1 goes from 0.044 to 0.166-0.169.
* **But most of the F1 gain is one generic paragraph.** 86-90% of the fine-tuned setups' correct citations are articles of the Federal Supreme Court Act (LTF) that open almost every judgment. On the 19 other laws, **no setup is distinguishable from zero-shot** (F1 0.053-0.069 against 0.054; every interval contains 0).
* **RAG alone did not help.** F1 +0.009 against zero-shot [-0.013, +0.031]. 81% of what it cites comes from the provided articles, but the retriever finds an article the court cited for only about 16% of the cases.
* **Training with articles in the prompt did not make the model use them.** The RAFT-style adapter takes 11% of its citations from the context (the first adapter: 8%) and its F1 is not better than the first adapter's (-0.018 [-0.045, +0.010]).
* **The development half told the same story** (F1 0.038 → 0.169; invented 6.7% → 1.0%), with one exception that did not hold up: on dev, RAG looked like a small gain on the 19 other laws (+0.028 [+0.005, +0.054]); on test it is +0.016 [-0.011, +0.043].

![Citation F1 of the five setups on the test half](img/results_test.png)

## 2. Data

| | what | size |
|---|---|---|
| Legal corpus | official Fedlex statutes (XML), 20 federal laws in French, German and Italian, chosen by how many court decisions cite them | 6,500 articles per language, 19,500 vectors |
| Fine-tuning set | case facts → the court's own considerations (public `rcds` datasets), decisions that cite an indexed law, equal caps per language | 5,502 decisions (5,282 train, 220 validation) |
| Benchmark | facts of Federal Supreme Court decisions; the gold answer is the set of articles the court cited; 3 languages × 7 law families × 30 cases; fine-tuning decisions excluded | 630 cases: 315 dev, 315 test |

The 20 laws cover every cited law for 82-87% of the decisions (the first four-law version: 33-45%; `docs/law_selection.md`). All data is real: statutes and court text, nothing synthetic.

## 3. Methods

**Model.** Apertus-8B-Instruct-2509 in bf16 for every setup, greedy decoding; only the prompt (facts, or facts plus articles) and the adapter change. Answers are capped at 1,024 new tokens on the test half (512 on dev, see section 7).

**Retrieval.** Case facts → bge-m3 embeddings → FAISS → top 5 articles, each cut at 1,500 characters in the prompt. Retrieval was evaluated separately on 1,827 cases (905 test, scored once): the dense retriever finds a court-cited article in the top 5 for **15.7%** of cases (top 10: 20.0%). Keyword search and a dense+keyword hybrid did not beat it; a cross-encoder reranker made the ranking worse on dev and was removed (`docs/retrieval_results.md`).

**Fine-tuning.** LoRA (rank 16, alpha 32, on the four attention matrices; 13.6 million trainable parameters out of 8.07 billion), loss only on the answer tokens, two epochs, learning rate 2e-4 with cosine decay, effective batch 8, one rented A100 80GB (79 minutes).

**Second adapter (RAFT-style, Zhang et al. 2024).** Same decisions, same targets; the prompt now contains five articles: what the dense retriever really returns for those facts, plus, for 80% of the decisions that cite a corpus article, up to two articles the court cited (substantive law preferred over LTF) at random positions. The choices (probability 0.8, at most 2, five articles) were fixed before training and not tuned. Training took 199 minutes (prompts are 2.4 times longer). Validation loss: 0.802, 0.779 (first adapter: 0.819, 0.794). Details: `docs/second_adapter.md`.

**Metrics.** From each answer, `(law, article)` pairs are extracted by a rule-based extractor (the three language forms of a law are aliased). *Citation precision / recall / F1* compare them with the court's citations, restricted to the 20 indexed laws. An answer *invents a citation* when it cites an article number that does not exist in an indexed law; the headline number is the **share of answers with at least one invented citation**. Laws outside the corpus are counted as unverifiable, never as hallucinated. For the retrieval setups, the *context share* is the part of the real cited articles that were in the prompt. Intervals are 95% bootstrap intervals over cases; comparisons are paired on the same cases.

**Protocol.** Everything was developed and chosen on the dev half. The test half was generated once for all five setups and scored once; no number of the test half was used to change anything.

## 4. Results on the test half (315 cases)

| setup | citation F1 [95% interval] | precision | recall | answers with an invented citation | answers citing any article | share of cited articles from the context | answers cut at the token cap |
|---|---|---|---|---|---|---|---|
| Zero-shot | 0.044 [0.029, 0.062] | 0.041 | 0.084 | 10.8% | 64% | n/a | 45.7% |
| RAG | 0.053 [0.034, 0.074] | 0.063 | 0.057 | 8.6% | 92% | 81% | 20.6% |
| Fine-tuned | 0.166 [0.139, 0.197] | 0.187 | 0.174 | 1.3% | 79% | n/a | 2.2% |
| Fine-tuned + RAG | 0.169 [0.140, 0.200] | 0.187 | 0.181 | 0.6% | 86% | 8% | 1.0% |
| Fine-tuned with articles | 0.147 [0.119, 0.177] | 0.179 | 0.144 | **0.3%** | 82% | 11% | 3.2% |

Paired with zero-shot (same 315 cases, 95% interval):

| setup | F1 difference | difference in answers with an invented citation |
|---|---|---|
| RAG | +0.009 [-0.013, +0.031] | -2.2 points [-7.0, +2.2] |
| Fine-tuned | +0.122 [+0.090, +0.154] | -9.5 points [-13.3, -6.0] |
| Fine-tuned + RAG | +0.125 [+0.093, +0.157] | -10.2 points [-14.0, -6.7] |
| Fine-tuned with articles | +0.103 [+0.074, +0.134] | -10.5 points [-14.3, -7.0] |

Against the fine-tuned setup: fine-tuned + RAG +0.004 [-0.021, +0.028], fine-tuned with articles -0.018 [-0.045, +0.010]: neither differs from the first adapter.

### 4.1 What is behind the fine-tuned gain

The Federal Supreme Court Act (LTF) opens most judgments with the same articles (82, 95, 96, 105, 106), so a model that writes that paragraph earns F1 without knowing the other laws.

| setup | correct citations | of which LTF | F1 on the 19 other laws [95% interval] | other-law citations per answer |
|---|---|---|---|---|
| Zero-shot | 59 | 25% | 0.054 [0.033, 0.076] | 8.23 |
| RAG | 32 | 3% | 0.069 [0.044, 0.096] | 2.30 |
| Fine-tuned | 209 | **90%** | 0.053 [0.032, 0.078] | 0.68 |
| Fine-tuned + RAG | 214 | 87% | 0.065 [0.041, 0.092] | 0.83 |
| Fine-tuned with articles | 170 | 86% | 0.060 [0.037, 0.085] | 0.43 |

(273 cases whose gold list contains at least one article outside LTF.) Paired with zero-shot on the 19 other laws: fine-tuned -0.000 [-0.026, +0.028], fine-tuned + RAG +0.012 [-0.014, +0.040], fine-tuned with articles +0.006 [-0.021, +0.034], RAG +0.016 [-0.011, +0.043]: none is distinguishable from zero-shot. The adapters learn the style and boilerplate of Swiss court reasoning and learn to cite far fewer risky articles (0.4-0.8 other-law citations per answer instead of 8.2), which explains most of the drop in invented citations. That is useful, but it is not the same as knowing more law.

### 4.2 Other observations

* **By language** (F1, fine-tuned + RAG / fine-tuned with articles): French 0.178 / 0.196, German 0.143 / 0.128, Italian 0.186 / 0.119. The second adapter is above the first in French and below it in German and Italian on both halves; with 105 cases per language, the intervals overlap.
* **Zero-shot answers are long and often degenerate.** 45.7% hit the 1,024-token cap (they enumerate articles, e.g. a run of 108 invented numbers in one answer). This is why the **pooled** invented-citation rate (invented / verifiable citations) is misleading: it is dominated by a few such answers (zero-shot 16%; one fine-tuned answer lists 116 invented article numbers in a row and alone gives that setup a pooled rate of 14%). The share of answers with an invented citation (1.3%: 4 answers) is the robust measure.
* **Retrieval is the bottleneck of RAG.** The retriever finds a cited article for about 16% of cases, so RAG cites real, provided articles that are usually the wrong ones.

## 5. Development half (315 cases), for comparison

| setup | citation F1 | answers with an invented citation | F1 on the 19 other laws (275 cases) | cited articles of which LTF | answers cut at 512 tokens |
|---|---|---|---|---|---|
| Zero-shot | 0.038 [0.026, 0.052] | 6.7% | 0.045 | 16% | 51% |
| RAG | 0.053 [0.036, 0.071] | 8.6% | 0.074 | 12% | 31% |
| Fine-tuned | 0.169 [0.141, 0.200] | 1.0% | 0.058 | 87% | 2.5% |
| Fine-tuned + RAG | 0.163 [0.133, 0.192] | 1.3% | 0.049 | 88% | 3.8% |
| Fine-tuned with articles | 0.157 [0.127, 0.189] | 0.6% | 0.070 | 83% | 4.1% |

(The LTF column is the share of the *correct* citations.) The ranking of the five setups is the same on both halves: fine-tuned setups far above zero-shot and RAG in F1, far fewer invented citations, the second adapter not better than the first. Details: `docs/dev_results.md`.

## 6. Limits that matter

* **"Invented" only checks that the article exists.** A real article cited for the wrong point is not detected; precision against the court's citations is the only signal for that. Citation F1 also understates quality: the gold is what the court *cited*, and articles that are relevant but not cited count as misses.
* **One run, one model, no seeds.** Greedy decoding and a single training run per adapter: no variance across runs is available. Intervals reflect the sampling of cases only.
* **Small samples per cell.** 315 dev and 315 test cases (105 per language, 45 per law family); small differences, such as those between the three fine-tuned setups, are not resolvable.
* **The token cap affects the weakest setups.** With 1,024 tokens 46% of zero-shot and 21% of RAG answers are still cut (long enumerations); a different cap would change their numbers somewhat. The fine-tuned setups are almost never cut.
* **Italian and some law families are thin** in the source data (criminal law: 31 Italian candidates), which is why the benchmark is capped at 30 cases per cell.
* **The corpus is current law, the decisions are older.** The statutes are the consolidated versions on Fedlex (dates in `data/raw/fedlex/MANIFEST.json`), while the decisions span many years: an article may have been renumbered since a decision was written, and that counts against the model.
* **The fine-tuned gain depends on the metric.** LTF dominates the gold lists of many cases (one law family in seven, 14% of the benchmark, cites only LTF and the Constitution), so a model can score well with boilerplate.

## 7. What was fixed before the single test run, and what happened in it

*Fixed on dev before the test:* dense retrieval with five articles; both adapters as trained; greedy decoding; the metrics and scoring code as in this report; **a cap of 1,024 new tokens for every setup** (the dev answers had 512 and half of the zero-shot answers were cut; the same cap applies to all five setups).

*In the run:* the five setups were generated in one session on one A100. Two jobs shared the GPU; the first ran out of GPU memory after the zero-shot setup was finished and saved. It was restarted by the same command (finished cases are skipped; greedy decoding makes the answers independent of when they are produced) and the three remaining setups were generated in a second pass. All five files have 315 answers for 315 distinct cases and were checked against checksums computed on the machine. An optional dev rerun of zero-shot and RAG with the 1,024-token cap was cancelled to save time, so the effect of the cap change on dev was not measured. The test numbers were not used to change anything afterwards.

## 8. What I would do next

1. **Better retrieval from raw facts**: a first pass that turns the facts into a legal question (the facts mention almost none of the cited articles), or retrieval over court-cited neighbours. With 16% hit@5, no generator can use the context well.
2. **Train on the non-boilerplate part**: weight or sample training decisions so that LTF articles do not dominate the target, and measure F1 on the other 19 laws as the main number.
3. **Check correctness, not only existence**: sample 100 cited articles and have them judged against the question (by a lawyer, or by a stronger model with a rubric), to estimate how many real citations are misapplied.
4. **Measure variance**: several fine-tuning seeds and sampled decoding, instead of one greedy run.

## 9. Reproducibility

Code, notebooks, tests (117 pass), and the GPU runbook are in the repository: `src/swiss_legal_qa/`, `scripts/`, `notebooks/00`-`05`, `docs/`. The data builders are seeded; the raw statute files and their checksums are committed; the adapters are 55 MB each (not stored in the repository). Rented compute: roughly 21 USD of A100 time for both adapters, the dev answers and the test run. Notebooks 03 (training, curves, examples) and 04 (evaluation, all tables above, executed for dev and test) run on a laptop from the saved outputs; `bash scripts/final_scoring.sh test` regenerates the test tables and figure.
