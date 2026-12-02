# Swiss Legal QA: mitigating hallucinations in multilingual legal question answering

Legal QA systems invent citations. This project measures where that comes from for
**Swiss federal law in French, German and Italian**, by comparing five setups built on
the same model (Apertus-8B-Instruct):

| # | Pipeline | Isolates |
|---|---|---|
| 1 | Zero-shot baseline | reference point |
| 2 | RAG (bge-m3 + FAISS, top-5 articles in the prompt) | effect of retrieval |
| 3 | Domain fine-tuning (LoRA on Swiss court reasoning), no retrieval | effect of domain knowledge |
| 4 | Fine-tuning + RAG | do the gains add up? |
| 5 | Fine-tuning with articles in the training prompts (second adapter, RAFT-style) | can the model be taught to use retrieved articles? |

The main metric is **citation-level**: extract `(law, article)` pairs from each answer, score
them against the court's own gold citations (precision / recall / F1), and count a citation as a
*hallucination* when the article does not exist in that law's indexed text.

> **Status (2026-12-02).** The corpus is **20 Swiss federal laws** (FR/DE/IT, 19,500 article vectors), chosen by
> how many court decisions cite them ([`docs/law_selection.md`](docs/law_selection.md)). Retrieval (905 test cases, scored once): the
> dense retriever finds a court-cited article in the top 5 for 15.7% of cases ([`docs/retrieval_results.md`](docs/retrieval_results.md)).
> End-to-end, on the **test half** (315 cases, generated and scored once): fine-tuning raises citation F1 from 0.044 to 0.166 and cuts answers
> with an invented citation from 10.8% to 1.3% (0.3-0.6% with the other fine-tuned setups), but 86-90% of the correct citations of the fine-tuned
> setups are the Federal Supreme Court Act boilerplate; on the 19 other laws no setup is distinguishable from zero-shot. RAG alone did not help
> (retrieval is the bottleneck), and training with articles in the prompt did not make the model use them. The dev half agrees except for one small
> RAG gain that did not replicate. Full write-up: [`docs/report.pdf`](docs/report.pdf) ([LaTeX source](docs/report.tex), [plain-text copy](docs/report.md)); development details:
> [`docs/dev_results.md`](docs/dev_results.md), [`docs/second_adapter.md`](docs/second_adapter.md).
> [`docs/data_audit.md`](docs/data_audit.md) describes the first, four-law build; [`presentation/`](presentation) is the deck of that first
> build and is out of date.

## Repository layout

```
src/swiss_legal_qa/        the Python package
  config.py                  paths and model names
  corpus/                    laws.py (the 20 laws: single source of truth), Fedlex download (fedlex.py),
                             XML parsing + FAISS index (indexing.py)
  data/                      citation extraction, fine-tuning set, benchmark construction,
                             law_selection.py (which laws go into the corpus), dataset_card.py
  rag/                       retrievers (dense, BM25, hybrid), prompts, generator, RAG pipeline
  training/                  LoRA fine-tuning (answer-only loss)
  evaluation/                citation metrics, retrieval metrics, batched generation, scoring, bootstrap CIs
  agent/                     tool-calling wrapper around the RAG pipeline (prototype)
scripts/                   command-line entry points: select_laws, build_datasets, eval_retrieval,
                           retrieval_experiments, train_lora, run_pipelines, score_runs
notebooks/                 00 law selection (data analysis), 01 corpus + index, 02 fine-tuning data + benchmark,
                           03 domain LoRA training (two adapters), 04 five-setup evaluation, 05 retrieval improvements
tests/                     pytest suite (law registry, parsing of every law, citations, metrics, benchmark)
data/raw/fedlex/           raw Fedlex XML of the 20 laws, each in FR/DE/IT, plus MANIFEST.json (committed)
artifacts/                 generated outputs (indexes, datasets); rebuilt by the scripts, git-ignored
docs/                      law_selection.md (why these 20 laws), data_audit.md (first, four-law build)
presentation/              overview slide deck (.pptx and .pdf)
docker/                    Dockerfile: GPU environment reference for a rented machine
```

## Setup

```bash
python3 -m venv ~/.venvs/swiss-legal-qa && source ~/.venvs/swiss-legal-qa/bin/activate
pip install -e ".[dev]"            # add ".[train]" for LoRA training, ".[eval]" for RAGAS
pytest                             # 117 tests, about 25 seconds
```

## Reproduce the data (no GPU needed)

Each step is also a notebook (`notebooks/00` to `02`), to be run cell by cell.

```bash
python scripts/select_laws.py                # which laws: ranking, coverage curve, stability (notebook 00)
python -m swiss_legal_qa.corpus.indexing     # parse the Fedlex XML, embed with bge-m3, build FAISS indexes (about 40 min on a laptop)
python scripts/build_datasets.py             # fine-tuning set + benchmarks from the public rcds datasets (notebook 02)
python scripts/eval_retrieval.py --benchmark benchmark_v1 --name dense_bge_m3   # retrieval baseline (notebook 01, section 5)
```

`build_datasets.py` writes `artifacts/domain_ft_train_v1`, `retrieval_benchmark_v1`, `benchmark_v1`,
a readable `benchmark_v1.jsonl`, `dataset_stats_v1.json` and a regenerated
[`artifacts/DATASET_CARD.md`](artifacts/DATASET_CARD.md). Everything is seeded. Defaults: equal language
caps (2,000 each) for the fine-tuning set; two benchmarks stratified by language and law family with a dev/test split: a
retrieval benchmark of about 1,800 cases (up to 95 per cell; retrieval needs no language model) and, nested in it, the
end-to-end benchmark of 630 cases (30 per cell).

## Data

All data is **real**; nothing is synthetic in the current version.

* **Retrieval corpus:** official Fedlex statutes (Akoma Ntoso XML), 20 federal laws × FR/DE/IT, chosen by
  how many decisions cite them ([`docs/law_selection.md`](docs/law_selection.md)). The list is
  [`corpus/laws.py`](src/swiss_legal_qa/corpus/laws.py); the consolidation date of every file is in
  `data/raw/fedlex/MANIFEST.json`.
* **Fine-tuning set:** `rcds/swiss_doc2doc_ir` case facts → unmasked court considerations from
  `rcds/swiss_citation_extraction`, restricted to decisions citing an indexed law, equal caps per language.
* **Benchmark:** facts of Federal Supreme Court decisions; gold = article citations extracted from
  NER-labelled considerations, stratified by language and law family (7 families) with a dev/test split: about 1,800 cases for
  retrieval experiments and 630 for the end-to-end evaluation.
  Fine-tuning decisions are excluded (no leakage).

## Metrics

* `evaluation.metrics.citation_metrics`: citation precision/recall/F1; hallucination rate over
  *verifiable* citations only (laws outside the index such as KVG/IPRG are reported as
  `n_unverifiable`, never as hallucinations); the three language forms of a law are aliased
  (OR=CO, BGG=LTF, StGB=CP, BV=Cst, ATSG=LPGA, ...).
* `evaluation.retrieval`: law-aware hit@k / recall@k / precision@k / MRR / nDCG@10.
* `evaluation.stats`: bootstrap 95% confidence intervals.

## GPU work

Training and full-model inference need a CUDA GPU (an A100 80 GB class card is comfortable for Apertus-8B in bf16).
[`docs/gpu_plan.md`](docs/gpu_plan.md) lists what needs a GPU, the time and cost estimate (about 6 to 8.5 GPU hours, roughly
$7 to $18 on a rented A100, against a $120 cap) and the rules for spending it. [`docker/Dockerfile`](docker/Dockerfile) lists
the environment. Both GPU steps are scripts that were smoke-tested on a laptop with a 0.5B stand-in model:

```bash
python scripts/train_lora.py                                   # LoRA adapter -> artifacts/domain_adapter_v1/final
python scripts/run_pipelines.py --split dev --adapter artifacts/domain_adapter_v1/final
python scripts/score_runs.py --split dev                       # tables with confidence intervals
```

The datasets and the adapters are rebuilt from the scripts and notebooks; no trained weights are stored in the repository. The second adapter
(`scripts/build_raft_data.py`, then `train_lora.py --data artifacts/domain_raft_train_v1 ...`) and the single test run (`scripts/run_final_on_pod.sh`)
are described in [`docs/gpu_runbook.md`](docs/gpu_runbook.md).
Choices are made on the **dev** half of the benchmark. The **test** half is generated and scored once, with `--final`.
