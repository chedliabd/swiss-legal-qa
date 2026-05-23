# Plan: Intermediate Submission (CS-552 MNLP M2, Group g64) — v2

**Deadline:** May 24, 2026 (≈ 2 days)
**Scope shift from v1:** Fine-tuning is **optional** for the intermediate. If we do ship a fine-tuned model, it is **Domain QLoRA** (legal knowledge adaptation), not full RAFT. Full RAFT moves to the final submission.

This v2 adapts the v1 plan to the team's revised scope. The four-notebook split is unchanged; the deliverables inside each notebook are simpler.

---

## 1. Why Domain QLoRA before Full RAFT

Two distinct questions:

1. **Does the model know Swiss law?** Answered by domain adaptation — train on legal text so the model learns vocabulary, citation patterns, and reasoning conventions.
2. **Does the model use retrieved context properly?** Answered by RAFT-style training — train on (oracle + distractor → quote-then-reason) so the model learns to ground answers in retrieved passages and abstain when context is insufficient.

Conflating them in one training pass makes failure modes hard to attribute. Splitting them gives you a richer ablation in the final report:

| Pipeline | Domain FT? | RAG? | Question answered |
|---|---|---|---|
| Baseline | ✗ | ✗ | What does Apertus know zero-shot? |
| RAG only | ✗ | ✓ | Does retrieval alone help? |
| Domain-FT only | ✓ | ✗ | Does adding legal knowledge to weights help? |
| Domain-FT + RAG | ✓ | ✓ | Are they complementary? |
| RAFT *(final)* | ✓ (RAFT) | ✓ | Does retrieval-aware training beat domain FT? |

Reviewers will read this as a clean experimental design, not a partial result.

**An honest prediction worth flagging in the report:** Domain-FT alone may *increase* hallucination rate, because the model sees citation patterns without being penalized for fabricating them. If that's what we observe, it motivates RAFT for the final. Either outcome is publishable signal.

---

## 2. Two intermediate submission paths

We commit to **Path A** as the target, with **Path B** as the hard fallback if anything goes wrong on Day 2.

| Path | Pipelines compared | Required for submission |
|---|---|---|
| **A (target)** | Baseline / RAG / Domain-FT / Domain-FT + RAG | All notebooks complete, training finished |
| **B (fallback)** | Baseline / RAG | Notebooks 1–3 complete; Léo's notebook documents the planned approach without finished weights |

Make the call by **end of Day 1**: if Leo's smoke training run on a small subset converges cleanly, commit to Path A; otherwise, commit to Path B and document Domain-FT as "infrastructure ready, training deferred."

---

## 3. State of the codebase (unchanged from v1)

Same as v1 plan:
- L0–L4 (`config.py`, `build_index.py`, `retriever.py`, `generator.py`, `rag_pipeline.py`) — works, don't touch.
- L5 (agent layer) — deprioritized for intermediate.
- Missing: RAFT data, benchmark, evaluation harness, training code.

---

## 4. Shared `code/` additions (do these first — half day, one person)

Identical to v1 plan with one simplification:

### 4.1 `code/citations.py` ✓ done

Same as v1.

### 4.2 `code/metrics.py` ✓ done

Same as v1.

### 4.3 ~~`code/raft_format.py`~~ → **deferred to final**

We do not need quote-then-reason templating or abstention strings for Domain QLoRA. The Domain FT data is plain `(facts, rehydrated_considerations)` pairs, formatted with the standard Apertus chat template.

### 4.4 `code/rehydration.py` ✓ done

Replace `<ref-law>` and `<ref-ruling>` placeholders in `considerations` text with readable citation markers. This is the only piece of Chedly's heavier RAFT work we still need.

```python
import re

REF_LAW_RE    = re.compile(r"<ref-law>")
REF_RULING_RE = re.compile(r"<ref-ruling>")

def rehydrate_citations(considerations, laws_list, law_lookup):
    """Replace <ref-law> placeholders with [ABBR] markers, left-to-right."""
    text = considerations or ""
    law_iter = iter(laws_list or [])
    def _sub(_m):
        try:
            u = next(law_iter)
            meta = law_lookup.get(u)
            return f"[{meta['abbreviation'] or meta['sr_number']}]" if meta else "<ref-law>"
        except StopIteration:
            return "<ref-law>"
    text = REF_LAW_RE.sub(_sub, text)
    # Rulings: leave as <ref-ruling> for now, or strip; not critical for v1
    text = REF_RULING_RE.sub("[ruling]", text)
    return text
```

**Validation:** sample 100 cases, check that `len(laws_list)` ≈ count of `<ref-law>` occurrences in `considerations`. If mismatch is severe (>30% of cases), fall back to appending `[Cited laws: ABBR1, ABBR2, ...]` at the end and document the choice.

---

## 5. The 4 team notebooks (revised)

### Notebook 1 — `aziz_hamza_351374.ipynb` (Aziz: Corpus & Retrieval)

**Unchanged from v1.** Extend the existing notebook with:
1. Build `corpus_articles.json` lookup for hallucination checks.
2. Retrieval evaluation on Chedly's benchmark (Recall@k, MRR, nDCG@10 per language).
3. End-to-end RAG smoke test (retrieve → generate, one question per language).

**Deliverable:** `artifacts/corpus_articles.json` and `artifacts/retrieval_metrics.parquet`.

**Time:** 0.5 day.

---

### Notebook 2 — `chedly_abdennebi_329514.ipynb` (Chedly: Domain FT Dataset + Benchmark)

**SIMPLIFIED from v1.** This notebook produces a **Domain FT dataset**, not RAFT examples.

**Sections:**

1. **Identify SR 220 UUIDs in `swiss_legislation`.** Same as v1.

2. **Filter `doc2doc_ir` to SR-220-citing cases.** Same as v1. Report counts. **Critical gate:** ≥1500 train + 200 test cases needed; otherwise document and fall back to a smaller eval.

3. **Build the Domain FT dataset.** For each filtered training case:
   ```python
   from code.rehydration import rehydrate_citations
   def make_domain_ft_example(row):
       rehydrated = rehydrate_citations(row["considerations"], row["laws_list"], law_lookup)
       return {
           "id":       row["decision_id"],
           "language": row["language"],
           "messages": [
               {"role": "system",
                "content": "You are a Swiss legal assistant. Given case facts, "
                           "write the legal considerations citing relevant articles."},
               {"role": "user",    "content": f"Facts:\n{row['facts'][:3000]}"},
               {"role": "assistant", "content": rehydrated[:4000]},
           ],
       }
   ```
   No retrieval context. No distractors. No abstention examples. Just real (facts → considerations) supervision.

4. **Language balance.** Same as v1: sample equal counts per language up to the minority's max. Target ~5000–10000 total examples (small is fine; QLoRA doesn't need huge datasets).

5. **Held-out benchmark.** Same as v1: 80 cases per language from `test_filtered`, 240 total. Each entry has `question` (facts), `gold_citations` (list of `(law, article_num)` tuples extracted via regex from the rehydrated considerations), `gold_considerations` for optional BERTScore.

**Deliverables:**
- `artifacts/domain_ft_train_v1/` (HF Dataset)
- `artifacts/benchmark_v1/` (HF Dataset)
- `DATASET_CARD.md` documenting filter counts and rehydration match rate

**Time:** **half day** (down from 1 full day — distractor mining and quote-then-reason were the expensive parts).

---

### Notebook 3 — `leo_bruneau_341902.ipynb` (Léo: Domain QLoRA Training)

**SIGNIFICANTLY SIMPLIFIED from v1.** Léo's notebook adds **Domain QLoRA** on top of his existing baseline + RAG exploration. No quote-then-reason format, no distractor handling, just standard SFT.

**Sections to add:**

1. **Load Chedly's domain FT dataset.** Already chat-templated; pass directly to `SFTTrainer`.

2. **QLoRA setup (lighter config than v1).**
   ```python
   from peft import LoraConfig
   from transformers import BitsAndBytesConfig
   import torch

   bnb = BitsAndBytesConfig(
       load_in_4bit=True,
       bnb_4bit_compute_dtype=torch.bfloat16,
       bnb_4bit_quant_type="nf4",
   )
   lora = LoraConfig(
       r=16, lora_alpha=32, lora_dropout=0.05, bias="none",
       target_modules=["q_proj", "k_proj", "v_proj", "o_proj"],
       task_type="CAUSAL_LM",
   )
   ```
   **Rank 16 (down from 32), attention-only targets (no MLP).** Smaller adapter is faster to train and harder to overfit a small dataset.

3. **Train with `SFTTrainer`.**
   ```python
   from trl import SFTTrainer, SFTConfig
   args = SFTConfig(
       output_dir=str(ARTIFACTS/"domain_adapter_v1"),
       num_train_epochs=1,
       per_device_train_batch_size=1,
       gradient_accumulation_steps=8,
       learning_rate=2e-4,
       lr_scheduler_type="cosine",
       warmup_ratio=0.03,
       logging_steps=10,
       save_strategy="epoch",
       bf16=True,
       max_seq_length=4096,
   )
   trainer = SFTTrainer(model=model, args=args, train_dataset=ds, peft_config=lora)
   trainer.train()
   ```
   With ~5k examples × 1 epoch, this should run in ~2–4 hours on one A100.

4. **Smoke eval on 20 held-out examples.** Just verify the adapter generates fluent text in all three languages — don't catastrophic-forget Italian. Full eval is Loïc's job.

5. **Save and hand off.** `model.save_pretrained(ARTIFACTS/"domain_adapter_v1"/"checkpoint-443")` — Loïc loads it into pipelines 3 and 4.

**Deliverable:** `artifacts/domain_adapter_v1/checkpoint-443/` (PEFT adapter).

**Time:** 2 hours setup + 2–4 hours training. Comfortably fits Day 1 afternoon + evening.

---

### Notebook 4 — `loic_domingos_330520.ipynb` (Loïc: Evaluation Harness & Pipeline Comparison)

**Mostly unchanged from v1, but with a 4-pipeline matrix.**

**Sections:**

1. Load Chedly's benchmark.

2. **Pipeline 1: Baseline** (zero-shot Apertus, no retrieval).

3. **Pipeline 2: Standard RAG** (existing `LegalRAG.answer()`).

4. **Pipeline 3: Domain-FT alone** (Léo's adapter loaded on Apertus, no retrieval).
   ```python
   from peft import PeftModel
   gen_ft = ApertusGenerator(GENERATION_MODEL)
   gen_ft.model = PeftModel.from_pretrained(gen_ft.model, ARTIFACTS/"domain_adapter_v1"/"checkpoint-443")
   ```

5. **Pipeline 4: Domain-FT + RAG** (Léo's adapter + retrieval). Reuse the `LegalRAG` machinery but swap the generator.

6. **Compute four-axis metrics per pipeline, per language.** Same metrics code as v1.

7. **Faithfulness on 50-example subsample** using `mDeBERTa-v3-xnli-multilingual`.

8. **Final comparison table** pivot by pipeline × language.

**If Léo's adapter isn't ready** (Path B), submit with pipelines 1 and 2 only, and document pipelines 3 and 4 as "infrastructure ready, training in progress."

**Deliverable:** `artifacts/results_v1.parquet` plus markdown table.

**Time:** 1 day (unchanged — adding two more pipelines is mostly loop iteration).

---

## 6. Revised parallelism

```
Day 1 morning:
  One member: Land shared code (code/citations.py, code/metrics.py, code/rehydration.py)
  Chedly:     Start filtering doc2doc_ir
  Aziz:       Skeleton retrieval-eval code (waiting for benchmark)
  Loïc:       Skeleton loic_domingos_330520.ipynb with baseline + RAG smoke tests
  Léo:        Verify QLoRA scaffolding runs on 100 synthetic examples

Day 1 afternoon:
  Chedly:     Ship domain_ft_train_v1 + benchmark_v1 (half-day deliverable)
  Aziz:       Run retrieval eval on benchmark, ship metrics
  Loïc:       Run pipelines 1 & 2 on full benchmark
  Léo:        Kick off Domain QLoRA training on full dataset

Day 1 evening:
  Léo: Training completes (~2–4h on A100); smoke-test the adapter
  DECISION POINT: Path A or Path B?

Day 2 morning:
  Loïc: Add pipelines 3 & 4 if Path A; otherwise polish 1 & 2
  All:  Iteration, debugging

Day 2 afternoon:
  All:    Integration smoke test (see §7)
  All:    Notebook narratives, clean outputs
  Chedly: Finalize DATASET_CARD.md

Day 2 evening: Submit.
```

The schedule has explicit slack on Day 2 — Chedly is no longer the bottleneck and Léo's training fits comfortably in Day 1 afternoon. This is the major win from switching to Domain QLoRA.

---

## 7. Integration smoke test

```python
# 1. Aziz's corpus lookup
import json
with open(ARTIFACTS/"corpus_articles.json") as f:
    corpus_articles = {k: set(v) for k, v in json.load(f).items()}
assert "OR" in corpus_articles or "CO" in corpus_articles

# 2. Chedly's benchmark
from datasets import load_from_disk
bench = load_from_disk(ARTIFACTS/"benchmark_v1")
assert len(bench) >= 200 and "gold_citations" in bench.features

# 3. Loïc's metrics
from code.metrics import citation_metrics
ex = bench[0]
ans = rag.answer(ex["question"])["answer"]
m = citation_metrics(ans, ex["gold_citations"], corpus_articles)
assert "hallucination_rate" in m

# 4. Léo's adapter (Path A only)
from peft import PeftModel
try:
    PeftModel.from_pretrained(gen.model, ARTIFACTS/"domain_adapter_v1"/"checkpoint-443")
    print("Path A: Domain adapter loaded ✓")
except FileNotFoundError:
    print("Path B: submitting with pipelines 1 & 2 only")
```

---

## 8. What moves to the final submission

Everything from §7 of the v1 plan still applies, plus the explicit RAFT extensions:

- **Full RAFT training** on top of the domain-adapted base (or from scratch). Oracle + distractor mining, 60/65/70/80 mix-ratio ablation, quote-then-reason reformatting (possibly with strong-LLM rewriting).
- **Distractor strategy ablation** (random vs hard distractors).
- **Abstention training quality** — does the model actually refuse when given distractor-only context, or does it confabulate?
- **Domain-FT + RAFT comparison** — does pretraining on domain knowledge help RAFT, or is RAFT alone enough?
- All the v1-deferred items: embedder ablation, broader corpus, agent-routed RAG, judge LLM SFT, external benchmarks.

The intermediate report should explicitly close with: "Next step: full RAFT on top of the domain-adapted checkpoint."

---

## 9. Limitations & defense

The intermediate report must explicitly name these. Naming them up front is the difference between "missed it" and "scoped it."

### 9.1 Two data sources play two distinct roles

| Role | Source | Why |
|---|---|---|
| **RAG corpus** (what gets retrieved) | Official Federal Council XML (`data/raw/articles/RS-220-01012026-*.xml`) | Cleaner article structure, fresher snapshot (01.01.2026), exact cross-lingual version alignment |
| **Training data & benchmark** (supervision and eval) | SCALE (`rcds/swiss_doc2doc_ir`, `rcds/swiss_legislation`) | Provides real `(facts → considerations → cited UUIDs)` tuples that official sources don't expose |

Make this split explicit in the report. It is a defensible design choice, not a gap.

### 9.2 Corpus narrowness — SR 220 only

**The issue.** Our RAG index covers only SR 220 (Code of Obligations / OR / CO). Benchmark cases from `doc2doc_ir` may cite SR 220 *alongside* other laws (StGB, ZGB, BGG, etc.). Under a naïve hallucination metric, citations to those other laws look like fabrications because the (abbreviation, article) pairs aren't in our corpus lookup.

**The fix for the metric (implemented in `loic_domingos_330520.ipynb`).** Compute citation metrics **two ways** and report both:

```python
# In code/metrics.py — extend citation_metrics with a corpus_filter param

def citation_metrics(generated_text, gold_citations, corpus_articles,
                     restrict_to_corpus=False):
    extracted = extract_citations(generated_text)
    extracted_pairs = {(c["law"], c["num"]) for c in extracted}
    gold = set(gold_citations)

    if restrict_to_corpus:
        # Only score citations whose law is in our RAG corpus.
        # Citations to laws we don't index are treated as "out of scope"
        # rather than hallucinations.
        in_corpus_laws = set(corpus_articles.keys())
        extracted_pairs = {p for p in extracted_pairs if p[0] in in_corpus_laws}
        gold            = {p for p in gold            if p[0] in in_corpus_laws}

    tp = len(extracted_pairs & gold)
    fp = len(extracted_pairs - gold)
    fn = len(gold - extracted_pairs)
    halluc = sum(1 for law, num in extracted_pairs
                 if num not in corpus_articles.get(law, set()))
    return {
        "citation_precision":     tp / max(tp + fp, 1),
        "citation_recall":        tp / max(tp + fn, 1),
        "citation_f1":            2*tp / max(2*tp + fp + fn, 1),
        "hallucination_rate":     halluc / max(len(extracted_pairs), 1),
        "n_extracted":            len(extracted_pairs),
        "restrict_to_corpus":     restrict_to_corpus,
    }
```

Loïc's results table reports both modes side by side per pipeline per language:

```
                  | overall hallucination | SR-220-only hallucination
Baseline (DE)     |        X.X%           |        Y.Y%
RAG (DE)          |        X.X%           |        Y.Y%
Domain-FT (DE)    |        X.X%           |        Y.Y%
Domain-FT+RAG (DE)|        X.X%           |        Y.Y%
... per language ...
```

The "overall" column shows the raw failure rate a real user would see. The "SR-220-only" column isolates what our system is actually responsible for. The gap is informative.

**Paragraph for the report:**

> *Corpus narrowness.* Our RAG index covers SR 220 only. Benchmark cases drawn from `doc2doc_ir` may legitimately cite additional Swiss laws (StGB, ZGB, BGG, etc.) alongside SR 220. We report two hallucination rates: an *overall* rate computed against all gold citations, and an *SR-220-restricted* rate that filters both predictions and gold to citations whose law is in our index. The overall rate reflects the user-visible failure mode of the current system; the restricted rate isolates the contribution of our pipeline. We expect a meaningful gap. The final submission will expand the corpus to ZGB, StGB, and BGG to close it.

### 9.3 Temporal mismatch — single corpus snapshot

**The issue.** Our corpus is SR 220 as of 01.01.2026. Benchmark cases are from `doc2doc_ir`'s test split (2018–2022). Swiss law evolves: article text can be revised, and on rare occasions articles are renumbered. We do not reconstruct historical versions per query.

**Why we can't fix it cheaply.** Temporal filtering requires version history, which `swiss_legislation` has (`version_active_since`, `is_active`) but the official XMLs don't. Implementing it would require switching the RAG corpus to SCALE, which costs cleanliness, freshness, and exact cross-lingual alignment — too much disruption two days before submission.

**Why it's acceptable for intermediate.** SR 220 has had no major article renumbering in the 2018–2022 window, so the practical impact on retrieval recall is bounded. Substantive content drift is harder to bound, but the user-facing reality is that anyone querying this system today wants the *current* law, not the law as of 2019.

**Paragraph for the report:**

> *Temporal mismatch.* Our RAG corpus is SR 220 consolidated as of 01.01.2026. Benchmark cases originate between 2018 and 2022, introducing a 0–4 year temporal mismatch between the version of the law cited in the ruling and the version retrieved by our system. We do not reconstruct historical law versions; we accept the mismatch as a limitation of v1. SR 220 article numbering has been stable in this window, so the impact on retrieval recall is expected to be small. Substantive content drift (article text changes without renumbering) is harder to bound and is not measured. The final submission will explore version-aware retrieval against the SCALE corpus.

### 9.4 Domain-FT may increase hallucination rate

Already discussed in §1. Predict it, measure it, defend the result either way. If it goes up, that's the empirical motivation for full RAFT.

### 9.5 Other accepted limitations

- **Per-language routing.** `langdetect` is unreliable on short queries. Documented, not fixed.
- **Single training run.** No seed averaging, no hyperparameter sweep. Numbers are point estimates.
- **No `law_area` stratification.** SR 220 is entirely civil law; we report per-language only.
- **Citation regex coverage.** Our regex catches ~70–80% of citation surface forms (validated against `swiss_citation_extraction` NER labels on a sample). Misses are a floor on every downstream metric.
- **`<ref-law>` rehydration ordering.** Chedly's rehydration assumes `laws_list` is ordered by appearance in `considerations`. The dataset card reports the empirical match rate; below 70% we fall back to appending citations.

### 9.6 What goes where in the report

A single "Limitations" subsection of the report, ~300 words, structured as:

1. *Two data sources, two roles* — the SCALE-vs-official-XML split is intentional (§9.1).
2. *Corpus narrowness* — SR 220 only; mitigated by dual-mode metric (§9.2).
3. *Temporal mismatch* — single snapshot accepted for v1 (§9.3).
4. *Domain-FT hallucination prediction* — predicted upfront; result motivates RAFT (§9.4).
5. *Other v1 limitations* — bullet list of §9.5.

This single section converts the obvious reviewer objections into pre-empted, scoped, future-work items.

---

## 10. Pre-submission checklist

- [ ] Shared code (`code/citations.py`, `code/metrics.py`, `code/rehydration.py`) landed
- [ ] `code/metrics.py` supports the `restrict_to_corpus` flag (§9.2)
- [ ] `aziz_hamza_351374.ipynb` ships `corpus_articles.json` + retrieval metrics + RAG smoke test
- [ ] `chedly_abdennebi_329514.ipynb` ships `domain_ft_train_v1` + `benchmark_v1` + dataset card
- [ ] `loic_domingos_330520.ipynb` reports citation metrics in **both** modes (overall and SR-220-only) per pipeline per language
- [ ] `loic_domingos_330520.ipynb` runs pipelines 1 & 2 on full benchmark
- [ ] Path A: `leo_bruneau_341902.ipynb` produces `domain_adapter_v1/checkpoint-443`, pipelines 3 & 4 added to `loic_domingos_330520.ipynb`
- [ ] Path B: `leo_bruneau_341902.ipynb` documents the planned approach and shows a smoke training run
- [ ] Integration smoke test passes
- [ ] `artifacts/DATASET_CARD.md` written, including rehydration match rate (§9.5)
- [ ] Report contains the Limitations section laid out in §9.6
- [ ] Report explicitly closes with "next step: full RAFT on top of the domain-adapted checkpoint" framing

Ship it.
