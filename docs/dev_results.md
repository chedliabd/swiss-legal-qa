# End-to-end results on the dev half (2026-12-01, fifth setup added 2026-12-02)

Five setups (the four below plus the second adapter, `raft`, see the last table row and `docs/second_adapter.md`), 315 dev cases each (105 per language), Apertus-8B-Instruct-2509, retrieval = dense, top 5 articles. The LoRA adapter was
trained on 5,502 court decisions (2 epochs, validation loss 0.819 then 0.794). Nothing was tuned on these answers; this is the dev half. The
test half is generated and scored once, later, with `--final`. Scores: `artifacts/runs/generation/score_dev_report.txt`.

| | citation F1 | answers with an invented citation | answers citing at least one article | answers cut at 512 tokens |
|---|---|---|---|---|
| Zero-shot | 0.038 [0.026, 0.052] | 6.7% | 59% | 51% |
| RAG | 0.053 [0.036, 0.071] | 8.6% | 88% | 31% |
| Fine-tuned | **0.169** [0.141, 0.200] | **1.0%** | 84% | 2.5% |
| Fine-tuned + RAG | 0.163 [0.133, 0.192] | 1.3% | 84% | 3.8% |
| Fine-tuned with articles in training (`raft`, second adapter) | 0.157 [0.127, 0.189] | **0.6%** | 78% | 4.1% |

"Invented" = a citation of a corpus law whose article number does not exist (repealed articles count as existing). It does not detect a real
article described wrongly. F1 compares the cited articles with the articles the court cited (corpus laws only).

Paired differences with zero-shot (same 315 cases, 95% interval): F1 fine-tuned +0.131 [+0.100, +0.161], fine-tuned+RAG +0.124 [+0.095, +0.156],
RAG +0.014 [-0.002, +0.031]; answers with an invented citation: fine-tuned -5.7 points [-8.9, -2.9], fine-tuned+RAG -5.4 [-8.6, -2.5],
RAG +1.9 [-2.2, +6.0] (no difference).

## What is behind the numbers (extra analysis on the same answers)

* **The fine-tuned gain is mostly one generic paragraph.** 87% of the fine-tuned model's correct citations are LTF (Federal Supreme Court Act: arts.
  82, 95, 96, 105, 106), the standard opening of a judgment (second adapter: 83%). On the 19 other laws (275 of 315 cases have such a gold article;
  computed by `evaluation/breakdown.py`, notebook 04 section 8): F1 zero-shot 0.045, RAG 0.074, fine-tuned 0.058, fine-tuned+RAG 0.049,
  second adapter 0.070. Paired with zero-shot: RAG +0.028 [+0.005, +0.054] (the only clear gain), second adapter +0.025 [-0.001, +0.052],
  fine-tuned +0.013 [-0.013, +0.039] (no difference), fine-tuned+RAG +0.003. The adapter taught the style and the boilerplate, not more law.
  (An earlier version of this note had 0.047 / 0.077 / 0.058 / 0.046 over 270 cases, from ad hoc code that was not kept; the numbers above replace it.)
* **Fewer invented citations, partly because it cites fewer risky ones.** Citations of corpus laws per answer: zero-shot 4.7, RAG 1.9,
  fine-tuned 2.7. Fine-tuned: 714 LTF citations (1 invented) and only 123 other-law citations (4 invented, 3.3%); zero-shot: 1,222 other-law
  citations of which 84 invented (6.9%). The reduction is real on this measure, but most of it comes from reciting safe LTF articles.
* **RAG is limited by retrieval.** The retriever finds a court-cited article in the top 5 for only about 16% of cases. 84% of RAG's real
  citations come from the provided articles (grounded), but they are often the wrong ones.
* **Fine-tuned + RAG ignores the articles** (9% of its citations come from the context) and equals fine-tuned alone: the adapter never saw articles
  in its training prompts.
* **Training with articles did not fix that.** The second adapter (five articles in every training prompt) takes 10.5% of its citations from the context
  and its F1 is not better than the first adapter's (-0.012 [-0.040, +0.018]); it has the fewest invented citations (0.6%, a difference too small
  to claim). Validation loss 0.779 against 0.794 for the first adapter.
* **Truncation:** half of the zero-shot answers and a third of the RAG answers hit the 512-token cap (long lists of articles). The effect on their
  scores is unknown and can go either way.

## Caveats

* Dev half only; confidence intervals are bootstrap intervals over cases.
* The invented-citation measure checks existence of the article number only.
* Pilot reading of answers: two RAG answers showed prompt glitches (a literal "[The answer in French]" and an invented "Question/Answer" format).

## Decisions taken before the one test run (2026-12-02)

1. The second adapter was trained (result above).
2. The token cap is raised to 1,024 for every setup in the test run; zero-shot and RAG are rerun on dev with the same cap to see the effect
   (`scripts/run_final_on_pod.sh`, results in `artifacts/runs/generation_dev_1024`). The prompts are not changed.
3. The test half is generated once, for all five setups.
