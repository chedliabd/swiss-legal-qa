# Second adapter: fine-tuning with articles in the prompt (RAFT-style)

## Why

The dev results (`docs/dev_results.md`) showed that the first adapter ignores retrieved articles: `ft_rag` equals `ft` and only 9% of its real
citations come from the context. The adapter never saw articles in training, so it learned to write without them. The second adapter is trained
with five articles in every prompt, as at test time, so that "fine-tuning + retrieval" becomes a trained combination (Zhang et al., RAFT, 2024).

## The training set (`src/swiss_legal_qa/data/raft.py`, built by `scripts/build_raft_data.py`)

Same 5,502 court decisions, same target (the real court considerations). Only the prompt changes: `Articles: <5 articles> Facts: <facts>`.

* The five articles start from what the **dense retriever really returns** for those facts (same retriever, same K = 5 as the evaluation), so the
  model learns from the same mistakes it will meet at test time.
* For 80% of the examples whose court text cites at least one corpus article, up to **2 articles that the court cites** replace the lowest-ranked
  retrieved ones, at a random position. Substantive-law articles are preferred over the Federal Supreme Court Act boilerplate (LTF), which the first
  adapter already recites from memory. The other examples keep only retrieved articles, so the model also learns to answer when the right article is
  absent, which is the usual case (about 16% of the time the retriever finds one).
* Articles are cut at 1,500 characters in the prompt (training and generation use the same function, `rag.prompts.raft_messages`).
* Seeded per example (`42` + decision id): the set can be rebuilt identically. No synthetic text: articles are statute text, targets are court text.

What the built set looks like: 5,502 examples; the target cites a corpus article in 3,722 (67.6%); oracle articles were added in 2,975 (54.1%; two in 1,945,
one in 1,030); the retriever alone already returned a cited article in only 209 (3.8%); 3,018 prompts (54.9%) contain at least one article that the target
cites. Oracle share per language: IT 51%, DE 57%, FR 55%. Tokens per epoch: 11.6 million (mean 2,104 per example, longest 3,519, nothing cut at 4,096)
against 4.9 million for the first adapter: training takes about 2.4 times as long (about 3.1 hours for two epochs).

## Choices made in advance (not tuned on the dev answers)

Oracle probability 0.8, at most 2 oracle articles, K = 5, 1,500-character cut, same LoRA settings as the first adapter (r 16, alpha 32, attention matrices, lr 2e-4,
2 epochs unless the budget says otherwise). With one training run affordable, none of them can be compared; they are reported as design choices.

## What to expect and how it will be judged

* Only 23% of the training targets cite an article outside the LTF boilerplate (about 1,300 examples), so the model has limited material to learn from.
* The retriever finds a cited article for about 16% of the benchmark cases. A model that trusts its context more will cite more wrong-but-real articles
  when the context is wrong: precision can fall while recall rises. That is a possible outcome, not a failure of the method.
* Read on the dev half: citation F1 overall and on the 19 laws other than LTF, the share of citations that come from the context, and the answers with an
  invented citation, next to `ft`, `ft_rag` and `rag`. The test half is generated once, later, for all five setups.

## Result (dev half, 2026-12-02)

Trained for two epochs (1,322 steps, 199 minutes, 9.0 s per step, 29.3 GB peak): validation loss 0.802 then 0.779, against 0.819 then 0.794 for the first
adapter on the same 220 held-out decisions (the articles in the prompt help the loss only a little). On the 315 dev cases (`score_dev_report_with_raft.txt`):

| | F1 (all laws) | F1 (19 laws other than LTF, 275 cases) | invented-citation answers | cited articles that were in the context |
|---|---|---|---|---|
| first adapter, no articles in training (`ft`) | 0.169 | 0.058 | 1.0% | n/a |
| first adapter + RAG (`ft_rag`) | 0.163 | 0.049 | 1.3% | 9.1% |
| **second adapter + RAG (`raft`)** | 0.157 | 0.070 | 0.6% | 10.5% |

The second adapter is **not better** than the first on all laws (-0.012 [-0.040, +0.018]); on the 19 other laws it is nominally higher (+0.012 [-0.018, +0.042]
against `ft`, +0.021 [0.000, +0.045] against `ft_rag`), but the intervals contain or touch 0. It still takes only about one citation in ten from the context. The
expectation written above (modest effect, limited by the 23% of training targets that cite a non-LTF article and by retrieval at about 16%) held.
