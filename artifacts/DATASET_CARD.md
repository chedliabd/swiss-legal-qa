# Dataset Card - Domain FT v1

All text is real: court decisions and statutes. **No synthetic data** is used in this version.

## Source
- FT-train: `rcds/swiss_doc2doc_ir` facts (decisions citing at least one of the 20 indexed laws) -> unmasked
  considerations from `rcds/swiss_citation_extraction`, joined on `decision_id`
- Benchmark gold citations: `rcds/swiss_citation_extraction` (unmasked, NER-labelled considerations)
- Benchmark question text: `rcds/swiss_doc2doc_ir` facts, joined on `decision_id`
- RAG corpus: `data/raw/fedlex/RS-<sr>-*-{FR,DE,IT}.xml` for LTF (SR 173.110), Cst (SR 101), CC (SR 210), CP (SR 311.0), CO (SR 220), LPGA (SR 830.1), LAI (SR 831.20), CPP (SR 312.0), CPC (SR 272), LP (SR 281.1), LAA (SR 832.20), PA (SR 172.021), RAI (SR 831.201), PCF (SR 273), LAVS (SR 831.10), LACI (SR 837.0), OLAA (SR 832.202), LCR (SR 741.01), RAVS (SR 831.101), LIFD (SR 642.11)
  (chosen by how many train decisions cite them; see `docs/law_selection.md`)

## Filter counts (FT train)
- Train pool (cites an indexed law): 76063
- Test pool  (cites an indexed law): 27257
- Gate (>=1500 train / >=200 test): PASSED

## Language balance (FT train)
- Pool: DE=48075, FR=23495, IT=4493
- **Balancing strategy:** equal caps per language (DE 2000, FR 2000, IT 2000), seed 42.

## Training split (`domain_ft_train_v1`)
- Total: 5502 examples (498 dropped: no unmasked considerations)
- FR: 1661  DE: 1905  IT: 1936
- Targets are unmasked considerations; 76.0% contain >=1 extractable citation.

## Benchmark (`benchmark_v1`)
- Broad realistic benchmark; gold citations may include laws outside the indexed corpus.
- Total: 630 cases
- FR: 210  DE: 210  IT: 210
- Stratified by (language, primary law family); dev/test split in the `split` field: {'test': 315, 'dev': 315}.
- Drawn from a larger **retrieval benchmark** (`retrieval_benchmark_v1`, 1827 cases, up to 95 per cell, dev/test as well); the end-to-end benchmark keeps 30 per cell (15 dev + 15 test).
- Cells with fewer candidates than requested for the retrieval benchmark: {'it/private': 91, 'it/criminal': 31, 'it/criminal_procedure': 53, 'it/administrative': 37}
- Cases per cell: 15 per split in each of the 21 (language, family) cells
- FT-train decision IDs are excluded (no leakage).

## Format
Each training example has a `messages` field (system / user / assistant).
Pass directly to `SFTTrainer` with the Apertus chat template.

## Limitations
- These are Federal Court rulings: more than half cite the Federal Supreme Court Act (LTF/BGG), which is why the benchmark is stratified by law family.
- Gold may cite laws beyond the RAG corpus; the scoring code (`restrict_to_corpus`) restricts it to the 20 indexed laws.
- Temporal mismatch: rulings 2018-2022, law snapshots 2024-2026 (see `data/raw/fedlex/MANIFEST.json`).
- FT-train / benchmark coverage depends on `decision_id` overlap with `swiss_citation_extraction`.
