"""Dataset card text, shared by ``scripts/build_datasets.py`` and notebook 02 so they cannot drift apart.

``render_card`` takes the statistics dictionary that both write to ``artifacts/dataset_stats_<suffix>.json``.
"""
from __future__ import annotations

from ..corpus.laws import LAW_SPECS
from . import finetune as ft


def bench_pool_lines(st: dict) -> str:
    p = st["benchmark_pool_stats"]
    if "empty_gold_rate" in p:   # plain per-language sampling
        return (f"- Gold from NER spans; empty-gold rate over the candidate pool: {p['empty_gold_rate']:.1%}\n"
                f"- Usable candidates per language: {p['usable_by_lang']}")
    args = st.get("args", {})
    n_retr = st.get("retrieval_benchmark")
    cells = st.get("benchmark_by_cell", {})
    counts = sorted(set(cells.values()))
    cells_line = (f"{counts[0]} per split in each of the {len(cells) // 2} (language, family) cells" if len(counts) == 1
                  else str(cells))
    return (f"- Stratified by (language, primary law family); dev/test split in the `split` field: {st.get('benchmark_splits', {})}.\n"
            f"- Drawn from a larger **retrieval benchmark** (`retrieval_benchmark_{st['suffix']}`, {n_retr} cases, up to "
            f"{args.get('retrieval_per_cell', '?')} per cell, dev/test as well); the end-to-end benchmark keeps "
            f"{args.get('stratified', '?')} per cell ({int(args.get('stratified', 0)) // 2} dev + {int(args.get('stratified', 0)) // 2} test).\n"
            f"- Cells with fewer candidates than requested for the retrieval benchmark: {p['buckets_shorter_than_requested'] or 'none'}\n"
            f"- Cases per cell: {cells_line}")


def render_card(st: dict) -> str:
    laws = ", ".join(f"{l.code} (SR {l.sr})" for l in LAW_SPECS)
    tl, fl, bl = st["train_pool_languages"], st["ft_languages"], st["benchmark_languages"]
    return f"""# Dataset Card - Domain FT {st['suffix']}

All text is real: court decisions and statutes. **No synthetic data** is used in this version.

## Source
- FT-train: `rcds/swiss_doc2doc_ir` facts (decisions citing at least one of the {len(LAW_SPECS)} indexed laws) -> unmasked
  considerations from `rcds/swiss_citation_extraction`, joined on `decision_id`
- Benchmark gold citations: `rcds/swiss_citation_extraction` (unmasked, NER-labelled considerations)
- Benchmark question text: `rcds/swiss_doc2doc_ir` facts, joined on `decision_id`
- RAG corpus: `data/raw/fedlex/RS-<sr>-*-{{FR,DE,IT}}.xml` for {laws}
  (chosen by how many train decisions cite them; see `docs/law_selection.md`)

## Filter counts (FT train)
- Train pool (cites an indexed law): {st['train_pool_filtered']}
- Test pool  (cites an indexed law): {st['test_pool_filtered']}
- Gate (>={ft.TRAIN_MIN} train / >={ft.TEST_MIN} test): {'PASSED' if st['gate_ok'] else 'FAILED'}

## Language balance (FT train)
- Pool: DE={tl.get('de', 0)}, FR={tl.get('fr', 0)}, IT={tl.get('it', 0)}
- **Balancing strategy:** equal caps per language (DE {st['args']['de_cap']}, FR {st['args']['fr_cap']}, IT {st['args']['it_cap']}), seed {st['seed']}.

## Training split (`domain_ft_train_{st['suffix']}`)
- Total: {st['ft_examples']} examples ({st['ft_dropped_no_unmasked']} dropped: no unmasked considerations)
- FR: {fl.get('fr', 0)}  DE: {fl.get('de', 0)}  IT: {fl.get('it', 0)}
- Targets are unmasked considerations; {st['ft_citation_coverage']:.1%} contain >=1 extractable citation.

## Benchmark (`benchmark_{st['suffix']}`)
- Broad realistic benchmark; gold citations may include laws outside the indexed corpus.
- Total: {st['benchmark']} cases
- FR: {bl.get('fr', 0)}  DE: {bl.get('de', 0)}  IT: {bl.get('it', 0)}
{bench_pool_lines(st)}
- FT-train decision IDs are excluded (no leakage).

## Format
Each training example has a `messages` field (system / user / assistant).
Pass directly to `SFTTrainer` with the Apertus chat template.

## Limitations
- These are Federal Court rulings: more than half cite the Federal Supreme Court Act (LTF/BGG), which is why the benchmark is stratified by law family.
- Gold may cite laws beyond the RAG corpus; the scoring code (`restrict_to_corpus`) restricts it to the 20 indexed laws.
- Temporal mismatch: rulings 2018-2022, law snapshots 2024-2026 (see `data/raw/fedlex/MANIFEST.json`).
- FT-train / benchmark coverage depends on `decision_id` overlap with `swiss_citation_extraction`.
"""
