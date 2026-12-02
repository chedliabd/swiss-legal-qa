# GPU plan: what needs a GPU, how long it takes, what it costs

Everything below that is marked *estimate* has not been measured on a GPU. The first real run gives the measured
numbers (the training log prints the time per step), and the plan says when to stop and recompute.

The exact commands, in order, are in [`gpu_runbook.md`](gpu_runbook.md).

## What needs a GPU and what does not

| Step | Where | Command |
|---|---|---|
| Corpus, index, benchmark, retrieval experiments | Mac (done) | notebooks 00, 01, 02, 05 |
| Retrieval contexts for the benchmark (`dense`) | Mac or GPU box, about a minute | `run_pipelines.py` computes them and caches them in `artifacts/runs/generation/retrieval__*.json` |
| LoRA training of Apertus-8B | **GPU** | `python scripts/train_lora.py` (notebook 03) |
| Answers of the 4 pipelines (dev, then test) | **GPU** | `python scripts/run_pipelines.py` (notebook 04) |
| Scoring, tables, confidence intervals, escalation threshold | Mac, free | `python scripts/score_runs.py` |

Both GPU scripts were tested on the Mac with a 0.5B stand-in model: tokenisation with answer-only loss, the training loop
(real loss, adapter saved), batched generation (identical to one-by-one), resuming, scoring. What cannot be tested without a
GPU is the speed and the memory of the 8B model.

## Sizes (measured)

* Fine-tuning set: 5,502 examples, **4.90 M tokens per epoch**, of which 1.76 M are learned (the court reasoning); the longest
  example is 1,794 tokens, nothing is truncated at 2,048.
* End-to-end benchmark: 630 cases (315 dev + 315 test). 4 pipelines give **2,520 generations** per full pass, 1,260 for dev and 1,260 for test.
  (The retrieval benchmark of about 1,800 cases needs no GPU: retrieval is evaluated on the Mac.)
* RAG prompts are about 2,500 tokens (facts + 5 articles); answers are capped at 512 new tokens.

## Time (estimates, A100 80 GB)

**Training.** LoRA with gradient checkpointing costs about 6 FLOPs per parameter per token (forward, recomputed forward,
backward through the frozen weights). For 2 epochs: 6 x 8e9 x 9.8e6 tokens = 4.7e17 FLOPs. An A100 does 312 TFLOP/s in bf16;
a realistic 25 to 45% utilisation gives 80 to 140 TFLOP/s, so **0.9 to 1.7 hours**, plus about 15 minutes to load the model
and validate. An H100 is roughly twice as fast.

**Generation.** Batched greedy decoding of 8 sequences at a time; each decoding step reads the 16 GB of weights, about 25 to
35 ms per step with Hugging Face `generate` (LoRA unmerged). 512 steps x 30 ms = 15 s per batch of 8, so about 2 s per case:
1,260 generations (one split, 4 pipelines) take **about 45 to 75 minutes**.

## Plan and cost

| Item | GPU hours |
|---|---|
| First launch: download Apertus (16 GB), smoke run (`--limit 8 --max-steps 4`), check memory | 0.5 |
| Training, 2 epochs | 1.0 to 1.7 |
| One training rerun (a bug or a hyperparameter change) | 1.0 to 1.7 |
| Dev generation, 4 pipelines (1,260 generations) | 0.75 to 1.25 |
| One dev rerun (prompt or retrieval change) | 0.75 to 1.25 |
| **Test generation, once** | 0.75 to 1.25 |
| Idle time, transfers, a failed start | 1.0 |
| **Total** | **about 6 to 8.5 hours** |

| Rental price (Aug-Sep 2026, per GPU-hour) | A100 80 GB | H100 80 GB |
|---|---|---|
| RunPod (community to secure cloud) | about $1.2 to 2.1 | about $2.0 to 2.9 |
| Lambda | about $2.8 | about $4.0 |
| Vast.ai marketplace | from about $0.4 (volatile) | from about $1.5 |

* **Expected: about $7 to $18** on an A100 (6 to 8.5 hours at $1.2 to 2.1), or the same on an H100 (half the hours, twice the price).
* **Pessimistic: about $35 to $45** if everything takes twice as long and two more reruns are needed. That is the top of the accepted budget; the levers to stay under it are the cheaper $1.2/hour pods, skipping the dev rerun, and stopping at the first sign of a slow step.
* Storage for a persistent 100 GB volume (so the 16 GB model is downloaded once) costs a few dollars a month.
* The budget cap is $120 and the accepted budget is $45. The expected cost is well under it.
* Not included: the optional RAFT step (synthetic training data with distractor articles; generation plus a second training
  run, roughly another 3 hours and $5 to $10).
* There is no campus GPU. Budget accepted: up to $45. Loading only that amount as prepaid credit makes it a hard cap.

## Memory

Training at `--batch 4 --accum 2` needs about 40 GB at 2,048 tokens (weights 16 GB, activations and the 131k-token vocabulary
logits for the rest); an 80 GB card is comfortable. On a 40 GB card use `--batch 2 --accum 4` (same effective batch).

## Rules for spending

1. Start the cheapest suitable pod, run the smoke test (`--limit 8 --max-steps 4`) and read the time per step.
2. Multiply: steps x seconds per step. If the projected training time is more than 2 hours, stop and change the plan.
3. Run the real training. The adapter is saved at each epoch, so an interrupted run loses at most one epoch.
4. Generate **dev** first, look at the tables, fix problems, and only then generate **test** once (`--final`).
5. Stop the pod as soon as the files are copied back.

Price sources (checked 2026-11-29, secondhand and dated Aug-Sep 2026, so confirm on the provider's page before renting):
[RunPod pricing](https://www.runpod.io/gpu-cloud/pricing), [comparison of RunPod, Lambda and Vast.ai](https://tech-insider.org/runpod-vs-lambda-vs-vast-ai-2026/),
[ComputePrices: RunPod A100 PCIe 80GB](https://computeprices.com/providers/runpod/gpus/a100-pcie-80gb).
