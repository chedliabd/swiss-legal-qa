# Dataset Card — Domain FT v1

## Source
- Rulings: `rcds/swiss_doc2doc_ir` filtered to SR-220-citing cases
- Law metadata: `rcds/swiss_legislation`
- RAG corpus: `data/raw/articles/RS-220-01012026-{FR,DE,IT}.xml`

## Filter counts
- Train pool (SR-220 citing): 8420
- Test pool  (SR-220 citing): 2675
- Gate (≥1500 train / ≥200 test): PASSED

## Language balance
- Post-SR-220-filter train: DE=1500, FR=1500, IT=542
- Post-SR-220-filter test:  DE=1237, FR=1330, IT=108
- **Balancing strategy:** capped proportional sampling (DE/FR capped at 1500, all IT retained).

## Training split (`domain_ft_train_v1`)
- Total: 3542 examples
- FR: 1500  DE: 1500  IT: 542

## Benchmark (`benchmark_v1`)
- Total: 180 cases  (60/lang target = 180)
- We report 95% bootstrap CIs on per-language metrics downstream.
- FR: 60  DE: 60  IT: 60

## Rehydration quality
- Inline match rate : 2.8%  (99 / 3542)
- Appended fallback : 3443
- Threshold used    : 70%

## Format
Each training example has a `messages` field (system / user / assistant).  
Pass directly to `SFTTrainer` with the Apertus chat template.

## Limitations
- SR 220 only; other cited laws appear in gold but not in the RAG index.
- Temporal mismatch: rulings 2018–2022, corpus snapshot 2026-01-01.
- `<ref-law>` ordering assumes left-to-right match with `laws_list`.
