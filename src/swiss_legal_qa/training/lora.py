"""LoRA fine-tuning of Apertus on the domain set (case facts -> court considerations).

What differs from a plain ``SFTTrainer`` run, and why:

* **Loss on the answer only.** Each example is tokenised as ``prompt`` (system + facts + the
  assistant-start marker) and ``answer`` (the court reasoning + end-of-turn). Prompt tokens get the
  label -100, so the model is trained to write the reasoning, not to predict the facts.
* **No silent truncation.** Examples are cut at ``max_length`` (2048 by default; the longest example
  of the current set is about 1,700 tokens) and the number of truncated examples is reported.
  A default of 1,024 would cut the citations at the end of 43% of the examples.
* **Chat template owns the special tokens** (``apply_chat_template(tokenize=True)``): re-tokenising a
  rendered string would add a second ``<s>``.
* **Validation loss** on a held-out slice of the fine-tuning set, every epoch.
* Plain ``transformers.Trainer`` + PEFT: no dependence on TRL's changing API.

``scripts/train_lora.py`` is the command line; notebook 03 calls the same functions.
"""
from __future__ import annotations

import json
import random
from dataclasses import asdict, dataclass, field
from pathlib import Path

IGNORE = -100


# ------------------------------------------------------------------------ tokenisation
def _ids(tokenizer, messages, **kw) -> list[int]:
    out = tokenizer.apply_chat_template(messages, tokenize=True, **kw)
    out = out["input_ids"] if hasattr(out, "keys") else out
    return list(out)


def build_example(tokenizer, messages: list[dict], max_length: int = 2048) -> dict:
    """``messages`` = [system, user, assistant]. Returns input_ids / attention_mask / labels / truncated.

    Labels are -100 on the prompt, so only the assistant turn is learned."""
    prompt = _ids(tokenizer, messages[:-1], add_generation_prompt=True)
    full = _ids(tokenizer, messages)
    if full[: len(prompt)] != prompt:
        raise ValueError("the chat template does not render the prompt as a prefix of the full conversation")
    labels = [IGNORE] * len(prompt) + full[len(prompt):]
    truncated = len(full) > max_length
    full, labels = full[:max_length], labels[:max_length]
    return {"input_ids": full, "attention_mask": [1] * len(full), "labels": labels,
            "length": len(full), "truncated": truncated, "n_prompt": min(len(prompt), max_length)}


def tokenize_examples(tokenizer, examples, max_length: int = 2048) -> list[dict]:
    return [build_example(tokenizer, ex["messages"], max_length) for ex in examples]


def token_stats(rows: list[dict]) -> dict:
    """Sizes of a tokenised set: what a training run will process."""
    import numpy as np

    lengths = np.array([r["length"] for r in rows])
    learned = np.array([sum(1 for x in r["labels"] if x != IGNORE) for r in rows])
    return {
        "examples": len(rows), "tokens_total": int(lengths.sum()), "tokens_learned": int(learned.sum()),
        "mean": float(lengths.mean()), "p50": float(np.percentile(lengths, 50)),
        "p99": float(np.percentile(lengths, 99)), "max": int(lengths.max()),
        "truncated": int(sum(r["truncated"] for r in rows)),
    }


class PadCollator:
    """Pads a batch on the right; labels are padded with -100 (ignored by the loss)."""

    def __init__(self, pad_token_id: int):
        self.pad = pad_token_id

    def __call__(self, batch: list[dict]) -> dict:
        import torch

        n = max(len(b["input_ids"]) for b in batch)
        ids = torch.full((len(batch), n), self.pad, dtype=torch.long)
        att = torch.zeros((len(batch), n), dtype=torch.long)
        lab = torch.full((len(batch), n), IGNORE, dtype=torch.long)
        for i, b in enumerate(batch):
            m = len(b["input_ids"])
            ids[i, :m] = torch.tensor(b["input_ids"])
            att[i, :m] = torch.tensor(b["attention_mask"])
            lab[i, :m] = torch.tensor(b["labels"])
        return {"input_ids": ids, "attention_mask": att, "labels": lab}


# ----------------------------------------------------------------------------- training
@dataclass
class TrainConfig:
    model_name: str = "swiss-ai/Apertus-8B-Instruct-2509"
    data_dir: str = ""                  # HF dataset saved by notebook 02 (domain_ft_train_v1)
    out_dir: str = ""
    epochs: float = 2.0
    learning_rate: float = 2e-4
    lr_scheduler: str = "cosine"
    warmup_ratio: float = 0.03
    per_device_batch: int = 4
    grad_accum: int = 2                 # effective batch = per_device_batch x grad_accum
    max_length: int = 2048
    val_fraction: float = 0.04
    seed: int = 42
    lora_r: int = 16
    lora_alpha: int = 32
    lora_dropout: float = 0.05
    target_modules: tuple = ("q_proj", "k_proj", "v_proj", "o_proj")
    max_steps: int = -1                 # >0 for smoke tests
    limit: int | None = None            # use only the first N examples (smoke tests)
    cpu: bool = False                   # smoke tests on a laptop
    extra: dict = field(default_factory=dict)


def split_train_val(rows: list[dict], val_fraction: float, seed: int):
    idx = list(range(len(rows)))
    random.Random(seed).shuffle(idx)
    n_val = max(1, round(len(rows) * val_fraction)) if val_fraction > 0 and len(rows) > 1 else 0
    val = [rows[i] for i in idx[:n_val]]
    train = [rows[i] for i in idx[n_val:]]
    return train, val


def train(cfg: TrainConfig) -> dict:
    import torch
    from datasets import Dataset, load_from_disk
    from peft import LoraConfig, TaskType, get_peft_model
    from transformers import AutoModelForCausalLM, AutoTokenizer, Trainer, TrainingArguments

    out_dir = Path(cfg.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    tok = AutoTokenizer.from_pretrained(cfg.model_name, trust_remote_code=True)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token

    ds = load_from_disk(cfg.data_dir)
    examples = list(ds if cfg.limit is None else ds.select(range(min(cfg.limit, len(ds)))))
    rows = tokenize_examples(tok, examples, cfg.max_length)
    stats = token_stats(rows)
    print("tokenised:", stats)
    if stats["truncated"]:
        print(f"WARNING: {stats['truncated']} examples are longer than max_length={cfg.max_length} and were cut")
    train_rows, val_rows = split_train_val(rows, cfg.val_fraction, cfg.seed)
    keep = ("input_ids", "attention_mask", "labels", "length")
    train_ds = Dataset.from_list([{k: r[k] for k in keep} for r in train_rows])
    val_ds = Dataset.from_list([{k: r[k] for k in keep} for r in val_rows]) if val_rows else None

    use_cuda = torch.cuda.is_available() and not cfg.cpu
    dtype = torch.bfloat16 if use_cuda else torch.float32
    load_kw = dict(device_map={"": 0} if use_cuda else None, trust_remote_code=True)
    try:                                                  # transformers >= 4.56 says dtype=, older ones torch_dtype=
        model = AutoModelForCausalLM.from_pretrained(cfg.model_name, dtype=dtype, **load_kw)
    except TypeError:
        model = AutoModelForCausalLM.from_pretrained(cfg.model_name, torch_dtype=dtype, **load_kw)
    model.config.use_cache = False                       # needed for gradient checkpointing
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    model.enable_input_require_grads()                   # PEFT + gradient checkpointing
    model = get_peft_model(model, LoraConfig(
        r=cfg.lora_r, lora_alpha=cfg.lora_alpha, lora_dropout=cfg.lora_dropout, bias="none",
        target_modules=list(cfg.target_modules), task_type=TaskType.CAUSAL_LM))
    model.print_trainable_parameters()

    probe = tok("Bonjour", return_tensors="pt").to(model.device)      # NaN logits break training silently
    with torch.no_grad():
        if not torch.isfinite(model(**probe).logits).all():
            raise RuntimeError("the base model produces non-finite logits: check dtype / bitsandbytes")

    # warmup as an explicit number of steps: `warmup_ratio` was removed in transformers 5
    steps_per_epoch = max(1, -(-len(train_rows) // (cfg.per_device_batch * cfg.grad_accum)))
    total_steps = cfg.max_steps if cfg.max_steps > 0 else int(steps_per_epoch * cfg.epochs)
    warmup_steps = max(1, round(cfg.warmup_ratio * total_steps))
    print(f"{len(train_rows)} train / {len(val_rows)} validation examples, {steps_per_epoch} steps per epoch, "
          f"{total_steps} steps in total, {warmup_steps} warmup steps")

    import inspect

    kw = dict(
        output_dir=str(out_dir), num_train_epochs=cfg.epochs, max_steps=cfg.max_steps,
        per_device_train_batch_size=cfg.per_device_batch, per_device_eval_batch_size=cfg.per_device_batch,
        gradient_accumulation_steps=cfg.grad_accum, learning_rate=cfg.learning_rate,
        lr_scheduler_type=cfg.lr_scheduler, warmup_steps=warmup_steps,
        logging_steps=10, save_strategy="epoch" if cfg.max_steps < 0 else "no",
        eval_strategy="epoch" if (val_ds is not None and cfg.max_steps < 0) else "no",
        bf16=use_cuda, use_cpu=not use_cuda, length_column_name="length",
        gradient_checkpointing=False,                    # enabled on the model above
        save_total_limit=3, seed=cfg.seed, report_to="none", remove_unused_columns=False,
    )
    supported = inspect.signature(TrainingArguments.__init__).parameters
    # batches of similar length waste less padding; the argument was renamed in transformers 5
    if "group_by_length" in supported:
        kw["group_by_length"] = True
    elif "train_sampling_strategy" in supported:
        kw["train_sampling_strategy"] = "group_by_length"
    dropped = sorted(k for k in kw if k not in supported)
    if dropped:
        print("WARNING: this transformers version does not know:", dropped)
    args = TrainingArguments(**{k: v for k, v in kw.items() if k in supported})
    trainer = Trainer(model=model, args=args, train_dataset=train_ds, eval_dataset=val_ds,
                      data_collator=PadCollator(tok.pad_token_id))
    result = trainer.train()
    final = out_dir / "final"
    trainer.save_model(str(final))
    tok.save_pretrained(str(final))
    runtime = result.metrics.get("train_runtime")
    steps_done = trainer.state.global_step
    peak_gb = None
    if use_cuda:
        import torch

        peak_gb = round(torch.cuda.max_memory_allocated() / 1e9, 1)
    summary = {
        "config": {k: (list(v) if isinstance(v, tuple) else v) for k, v in asdict(cfg).items()},
        "tokens": stats, "n_train": len(train_rows), "n_val": len(val_rows),
        "train_runtime_s": runtime, "train_loss": result.metrics.get("train_loss"),
        "eval_loss": [h["eval_loss"] for h in trainer.state.log_history if "eval_loss" in h],
        "steps": steps_done, "seconds_per_step": round(runtime / steps_done, 2) if runtime and steps_done else None,
        "peak_gpu_gb": peak_gb,
    }
    (out_dir / "training_summary.json").write_text(json.dumps(summary, indent=2))
    print(f"time per optimizer step: {summary['seconds_per_step']} s | peak GPU memory: {peak_gb} GB | "
          f"one epoch = {steps_per_epoch} steps")
    print("saved adapter ->", final)
    return summary
