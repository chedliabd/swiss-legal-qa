# Dataset Card - Domain FT v1

## Source
- FT-train: `rcds/swiss_doc2doc_ir` facts filtered to cases citing indexed
  corpus laws (SR 220, 173.110, 311.0, 312.0), joined with unmasked
  considerations from `rcds/swiss_citation_extraction`
- Law metadata: `rcds/swiss_legislation`
- RAG corpus: `data/raw/articles/RS-{220,173.110,311.0,312.0}-*-{FR,DE,IT}.xml`

## Filter Counts
- Regenerate by running `notebooks/chedly_abdennebi_329514.ipynb` after the
  indexed-corpus-law filter change.

## Language Balance
- Regenerate by running `notebooks/chedly_abdennebi_329514.ipynb`.
- Balancing strategy: capped proportional sampling (DE/FR capped at 1500,
  all IT retained).

## Training Split (`domain_ft_train_v1`)
- Regenerate by running `notebooks/chedly_abdennebi_329514.ipynb`.

## Benchmark (`benchmark_v1`)
- Total target: 180 cases (60/lang target).
- Exact counts regenerate in `notebooks/chedly_abdennebi_329514.ipynb`.
- We report 95% bootstrap CIs on per-language metrics downstream.

## Corpus Benchmark (`benchmark_corpus_v1`)
- Derived from `benchmark_v1`.
- Keeps only examples with at least one gold citation in the indexed corpus:
  CO/OR, LTF/BGG, CP/StGB, or CPP/StPO.
- In this artifact, `gold_citations` is restricted to indexed-corpus citations,
  while `gold_citations_all` preserves the original broad gold citations.
- Exact counts regenerate in `notebooks/chedly_abdennebi_329514.ipynb`.

## Citation Coverage
- The current FT target path uses unmasked considerations from
  `rcds/swiss_citation_extraction`; rerun the notebook for current citation
  coverage statistics.

## Format
Each training example has a `messages` field (system / user / assistant).
Pass directly to `SFTTrainer` with the Apertus chat template.

## Limitations
- RAG corpus includes SR 220, SR 173.110, SR 311.0, and SR 312.0; gold
  citations may still include laws beyond the indexed corpus.
- Use `benchmark_corpus_v1` for the fairest RAG citation evaluation.
- Temporal mismatch: rulings 2018-2022, law snapshots 2025-2026.
- FT-train / benchmark coverage depends on `decision_id` overlap with
  `swiss_citation_extraction`.
