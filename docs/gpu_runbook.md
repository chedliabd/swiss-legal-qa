# GPU day runbook (RunPod, one A100 80 GB)

Order matters: everything free is done on the Mac first, so the paid machine is never idle. `IP` and `PORT` come from the machine's
**Connect** tab in the RunPod console ("SSH over exposed TCP"). The key is the one made for this project, `~/.ssh/runpod_key`.

## A. On the Mac, before starting the machine (free)

```bash
source ~/.venvs/swiss-legal-qa/bin/activate
python scripts/run_pipelines.py --split dev --retrieve-only     # retrieves the 5 articles of each of the 315 dev cases, no model
bash scripts/make_gpu_bundle.sh                                 # -> ~/Desktop/nightcall_gpu_bundle.tar.gz (about 7 MB)
```

The bundle holds the code, the fine-tuning set, the benchmark and the retrieved articles, so the machine needs neither the search
index nor the embedding model.

## B. Start the machine (console, billing starts)

+ New, Pod; template: the newest official **PyTorch** one (needs PyTorch 2.6 or newer); tick **SSH terminal access**; GPU: **A100 80GB**;
check the hourly price in the summary panel; Deploy Pod.

## C. Upload and connect (Mac)

```bash
scp -P PORT -i ~/.ssh/runpod_key ~/Desktop/nightcall_gpu_bundle.tar.gz root@IP:/workspace/
ssh -p PORT -i ~/.ssh/runpod_key root@IP
```

Note the capital `-P` for scp and the lower-case `-p` for ssh.

## D. Prepare the machine (on the machine)

```bash
cd /workspace && tar -xzf nightcall_gpu_bundle.tar.gz && cd swiss-legal-qa
bash scripts/pod_setup.sh        # checks GPU and torch, installs the project and the tested library versions
source ~/.bashrc                 # keeps the 16 GB model download on /workspace
```

## E. Quick test (4 steps) and the stop rule

```bash
python scripts/train_lora.py --limit 8 --max-steps 4 --out artifacts/smoke_adapter
```

The first run downloads Apertus (16 GB). Read the last lines: **time per optimizer step** and **peak GPU memory**.
Full training is about 1,320 optimizer steps (2 epochs of 661). Expected 3 to 5 seconds per step (1.1 to 1.8 hours).
**If it is above 5.5 seconds per step (more than 2 hours), stop and re-plan.** The loss in the test must be a real number (about 2 to 3), not 0.

## F. Training (about 1 to 1.8 hours)

```bash
nohup python scripts/train_lora.py > train.log 2>&1 &
tail -f train.log                # Ctrl+C stops watching only; training continues
```

Result: `artifacts/domain_adapter_v1/final` (the adapter), one checkpoint per epoch, `training_summary.json`.

## G. Practice answers, dev split (about 1 hour), same machine

First a pilot of 8 cases (32 answers, a couple of minutes) to read the real speed and look at a few answers; its results are kept,
because the full run skips finished cases:

```bash
python scripts/run_pipelines.py --split dev --limit 8 --adapter artifacts/domain_adapter_v1/final
```

Then the full dev run:

```bash
nohup python scripts/run_pipelines.py --split dev --adapter artifacts/domain_adapter_v1/final > gen_dev.log 2>&1 &
tail -f gen_dev.log
```

Resumable: if it stops, run the same command again and finished cases are skipped.

## H. Copy results back (Mac), then stop paying

Right after training (the adapter is the most valuable file), then again after the answers:

```bash
mkdir -p ~/Desktop/open-project-m2-nightcall/artifacts/domain_adapter_v1
scp -r -P PORT -i ~/.ssh/runpod_key root@IP:/workspace/swiss-legal-qa/artifacts/domain_adapter_v1/final ~/Desktop/open-project-m2-nightcall/artifacts/domain_adapter_v1/
scp -P PORT -i ~/.ssh/runpod_key root@IP:/workspace/swiss-legal-qa/artifacts/domain_adapter_v1/training_summary.json ~/Desktop/open-project-m2-nightcall/artifacts/domain_adapter_v1/
scp -P PORT -i ~/.ssh/runpod_key root@IP:/workspace/swiss-legal-qa/train.log ~/Desktop/open-project-m2-nightcall/artifacts/domain_adapter_v1/
scp -r -P PORT -i ~/.ssh/runpod_key root@IP:/workspace/swiss-legal-qa/artifacts/runs/generation ~/Desktop/open-project-m2-nightcall/artifacts/runs/
```

(The per-epoch checkpoints stay on the machine; the final adapter is what is used.)

Check the files exist on the Mac, then **Stop** the machine in the console (the disk keeps costing about $0.20 per GB per month) or
**Terminate** it once nothing else is needed (deletes everything on it).

## Second session: the second adapter (articles in the training prompt)

Design and reasons: `docs/second_adapter.md`. Everything free is done first on the Mac: the training set `artifacts/domain_raft_train_v1`
(built with `scripts/build_raft_data.py`, 5,502 prompts with five articles each, mean 2,104 tokens, longest 3,519).

**A.** On the Mac: `bash scripts/make_gpu_bundle.sh` (it now also packs the first adapter and the new training set, about 60 MB).
**B-D.** As above (deploy the A100, upload, `pod_setup.sh`).

**E. Quick test and the stop rule** (batches are smaller because the prompts are 2.4 times longer; effective batch stays 8):

```bash
python scripts/train_lora.py --data artifacts/domain_raft_train_v1 --out artifacts/domain_adapter_raft_v1 \
    --max-length 4096 --batch 2 --accum 4 --limit 16 --max-steps 4
```

Expected about 8 to 9 seconds per optimizer step. **Above 10.5 seconds, or a peak memory above 70 GB: stop and re-plan.**

**F. Training** (2 epochs: 1,322 steps, about 3.1 hours; 1 epoch: about 1.6 hours, add `--epochs 1`):

```bash
nohup python scripts/train_lora.py --data artifacts/domain_raft_train_v1 --out artifacts/domain_adapter_raft_v1 \
    --max-length 4096 --batch 2 --accum 4 > train_raft.log 2>&1 &
tail -f train_raft.log
```

**G. Dev answers of the new setup** (315 cases, about 15 minutes; pilot of 8 first):

```bash
python scripts/run_pipelines.py --split dev --limit 8 --pipelines raft --adapter artifacts/domain_adapter_raft_v1/final
nohup python scripts/run_pipelines.py --split dev --pipelines raft --adapter artifacts/domain_adapter_raft_v1/final \
    --batch 16 > gen_raft_dev.log 2>&1 &
```

**H. Copy back** `artifacts/domain_adapter_raft_v1/final`, `training_summary.json`, `train_raft.log` and `artifacts/runs/generation/raft__dev.jsonl`
(same `scp` commands as above with the new folder names), then score on the Mac with `python scripts/score_runs.py --split dev`.

One run of `run_pipelines.py` uses one adapter: the first four setups use `domain_adapter_v1/final`, `raft` uses the new one.

## The final (test) generation

Separate session after the dev results are read. On the Mac: `python scripts/run_pipelines.py --split test --final --retrieve-only`, then
`GENERATE_ONLY=1 bash scripts/make_gpu_bundle.sh` (small bundle: code, benchmark, both adapters, retrieved articles; no training sets).
Upload, unpack and `bash scripts/pod_setup.sh` as in sections C and D, then on the machine ONE line:

```bash
bash scripts/run_final_on_pod.sh
```

It starts two jobs that share the GPU: **A** = test split, zero-shot + RAG + fine-tuned + fine-tuned+RAG (first adapter); **B** = test split,
`raft` (second adapter), then a dev rerun of zero-shot and RAG with the same cap. Every setup uses a cap of **1,024 new tokens** (the dev
answers used 512, and half of the zero-shot answers were cut). Jobs are resumable: if one dies, run the script again.
Logs: `final_A.log`, `final_B.log`, `dev1024_C.log`. Test answers: `artifacts/runs/generation/<setup>__test.jsonl`; the dev rerun:
`artifacts/runs/generation_dev_1024/`.

Copy the generations back and score once with `python scripts/score_runs.py --split test --final`. Once. Expected: about 1 hour of generation
(about 2.2 USD) plus 15 minutes of setup.
