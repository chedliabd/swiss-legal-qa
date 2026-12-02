#!/usr/bin/env python
"""LoRA fine-tuning of Apertus on the domain set (answer-only loss, 2048 tokens).

    python scripts/train_lora.py                                  # the real run (needs a CUDA GPU)
    python scripts/train_lora.py --model Qwen/Qwen2.5-0.5B-Instruct --limit 12 --max-steps 3 \\
        --max-length 512 --batch 2 --accum 1 --cpu --out /tmp/lora_smoke   # laptop smoke test

Output: <out>/final (the adapter), <out>/checkpoint-* (one per epoch), <out>/training_summary.json.
"""
import argparse

from swiss_legal_qa.config import ARTIFACTS, GENERATION_MODEL
from swiss_legal_qa.training.lora import TrainConfig, train


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--model", default=GENERATION_MODEL)
    ap.add_argument("--data", default=str(ARTIFACTS / "domain_ft_train_v1"))
    ap.add_argument("--out", default=str(ARTIFACTS / "domain_adapter_v1"))
    ap.add_argument("--epochs", type=float, default=2.0)
    ap.add_argument("--lr", type=float, default=2e-4)
    ap.add_argument("--batch", type=int, default=4, help="per-device batch size")
    ap.add_argument("--accum", type=int, default=2, help="gradient accumulation (effective batch = batch x accum)")
    ap.add_argument("--max-length", type=int, default=2048)
    ap.add_argument("--max-steps", type=int, default=-1)
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--cpu", action="store_true")
    a = ap.parse_args()
    cfg = TrainConfig(model_name=a.model, data_dir=a.data, out_dir=a.out, epochs=a.epochs, learning_rate=a.lr,
                      per_device_batch=a.batch, grad_accum=a.accum, max_length=a.max_length,
                      max_steps=a.max_steps, limit=a.limit, cpu=a.cpu)
    train(cfg)


if __name__ == "__main__":
    main()
