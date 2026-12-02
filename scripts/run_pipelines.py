#!/usr/bin/env python
"""Generate the answers of the four pipelines on the benchmark (batched, resumable).

    python scripts/run_pipelines.py --split dev --adapter artifacts/domain_adapter_v1/final
    python scripts/run_pipelines.py --split test --final ...                       # the reported run: once
    python scripts/run_pipelines.py --split dev --retrieve-only                    # on the Mac, before renting a GPU
    python scripts/run_pipelines.py --model Qwen/Qwen2.5-0.5B-Instruct --limit 3 --cpu --retrieval dense \\
        --adapter <tiny adapter> --out-dir /tmp/gen_smoke                           # laptop smoke test
    (On a Mac, run it twice: faiss and torch crash together in one process (exit 139) when the retrieved articles
    are not cached yet; the first run, or --retrieve-only, fills the cache, the second generates. The GPU machine
    never retrieves: it reads the cached articles.)

Pipelines: baseline (zero-shot) | rag (retrieved articles) | ft (domain adapter) | ft_rag (adapter + articles) |
raft (second adapter trained with articles; run it separately: --pipelines raft --adapter <second adapter>).
The default is the first four; one run uses ONE adapter, so ft/ft_rag and raft need two runs.
Output: <out-dir>/<pipeline>__<split>.jsonl (one line per case; reruns skip finished cases) and the retrieved
contexts in <out-dir>/retrieval__<config>__<split>.json. Score them with ``scripts/score_runs.py``.
"""
import argparse
from pathlib import Path

from datasets import load_from_disk

from swiss_legal_qa.config import ARTIFACTS, GENERATION_MODEL
from swiss_legal_qa.evaluation.generation import load_model, retrieve_contexts, run_pipeline
from swiss_legal_qa.rag.prompts import PIPELINES, USES_ADAPTER, USES_RETRIEVAL


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--split", choices=["dev", "test"], default="dev")
    ap.add_argument("--final", action="store_true", help="required to generate on the test split")
    ap.add_argument("--pipelines", default=",".join(PIPELINES))
    ap.add_argument("--retrieval", default="dense", help="retrieval configuration for rag / ft_rag (rag.hybrid names)")
    ap.add_argument("--k", type=int, default=5, help="articles given to the model")
    ap.add_argument("--model", default=GENERATION_MODEL)
    ap.add_argument("--adapter", default=None, help="LoRA adapter directory (needed for ft and ft_rag)")
    ap.add_argument("--batch", type=int, default=8)
    ap.add_argument("--max-new-tokens", type=int, default=512)
    ap.add_argument("--limit", type=int, default=None, help="only the first N cases (smoke tests)")
    ap.add_argument("--out-dir", default=str(ARTIFACTS / "runs" / "generation"))
    ap.add_argument("--cpu", action="store_true")
    ap.add_argument("--retrieve-only", action="store_true",
                    help="only compute and save the retrieved articles (no model, runs on the Mac); the GPU run then reuses them")
    a = ap.parse_args()
    if a.split == "test" and not a.final:
        raise SystemExit("The test split is generated once, for the final number: add --final.")

    names = a.pipelines.split(",")
    if not a.retrieve_only and any(USES_ADAPTER[n] for n in names) and not a.adapter:
        raise SystemExit("ft and ft_rag need --adapter (or drop them from --pipelines)")
    bench = [dict(x) for x in load_from_disk(str(ARTIFACTS / "benchmark_v1"))]
    cases = [x for x in bench if x["split"] == a.split][: a.limit]
    out = Path(a.out_dir)
    print(f"{len(cases)} {a.split} cases | pipelines {names} | retrieval {a.retrieval} | model {a.model}")

    retrieved = None
    if any(USES_RETRIEVAL[n] for n in names):
        retrieved = retrieve_contexts(cases, a.retrieval, a.k, out / f"retrieval__{a.retrieval}__{a.split}.json")
    if a.retrieve_only:
        print(f"retrieved articles saved in {out}; no model was loaded.")
        return
    model, tok = load_model(a.model, a.adapter, cpu=a.cpu)
    for n in names:
        run_pipeline(n, cases, model, tok, out / f"{n}__{a.split}.jsonl", retrieved, a.batch, a.max_new_tokens)
    print(f"\ndone. score with: python scripts/score_runs.py --split {a.split}" + (" --final" if a.final else ""))


if __name__ == "__main__":
    main()
