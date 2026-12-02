"""Batched greedy generation for the four pipelines, with resumable JSONL output.

Why not one case at a time (as the first notebook did): an 8B model decodes one sequence at about the speed
it decodes sixteen, so batching cuts the wall-clock time (and the GPU bill) by an order of magnitude.

* prompts are built by ``rag.prompts`` (the chat template owns the special tokens), sorted by length,
  left-padded and generated in batches; results are put back in the original order;
* the base-model pipelines run with the LoRA adapter disabled (``disable_adapter()``), the fine-tuned
  ones with it enabled, on ONE copy of the model;
* every finished chunk is appended to a JSONL file, and a rerun skips the ids already there.
"""
from __future__ import annotations

import json
import time
from contextlib import nullcontext
from pathlib import Path

from ..rag.prompts import USES_ADAPTER, USES_RETRIEVAL, messages_for


def load_model(model_name: str, adapter_path=None, cpu: bool = False):
    """Return ``(model, tokenizer)``; the adapter (if any) is attached but can be disabled per call."""
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    tok = AutoTokenizer.from_pretrained(model_name, trust_remote_code=True)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    tok.padding_side = "left"
    use_cuda = torch.cuda.is_available() and not cpu
    dtype = torch.bfloat16 if use_cuda else torch.float32
    kw = dict(device_map={"": 0} if use_cuda else None, trust_remote_code=True)
    try:
        model = AutoModelForCausalLM.from_pretrained(model_name, dtype=dtype, **kw)
    except TypeError:
        model = AutoModelForCausalLM.from_pretrained(model_name, torch_dtype=dtype, **kw)
    if adapter_path:
        from peft import PeftModel

        model = PeftModel.from_pretrained(model, str(adapter_path))
    model.eval()
    return model, tok


def _prompt_ids(tok, messages) -> list[int]:
    out = tok.apply_chat_template(messages, add_generation_prompt=True, tokenize=True)
    return list(out["input_ids"] if hasattr(out, "keys") else out)


def _eos_ids(model, tok) -> set[int]:
    ids = {tok.eos_token_id}
    g = getattr(getattr(model, "generation_config", None), "eos_token_id", None)
    ids |= set(g if isinstance(g, (list, tuple)) else [g]) if g is not None else set()
    return {i for i in ids if i is not None}


def generate(model, tok, messages_list: list[list[dict]], max_new_tokens: int = 512, batch_size: int = 8,
             use_adapter: bool = True) -> list[dict]:
    """Greedy decoding of every conversation; returns ``[{text, n_prompt, n_new, hit_limit}]`` in input order."""
    import torch

    ids = [_prompt_ids(tok, m) for m in messages_list]
    order = sorted(range(len(ids)), key=lambda i: -len(ids[i]))        # longest first: an OOM shows up at once
    eos = _eos_ids(model, tok)
    out: list[dict | None] = [None] * len(ids)
    adapter_off = (not use_adapter) and hasattr(model, "disable_adapter")
    with (model.disable_adapter() if adapter_off else nullcontext()), torch.no_grad():
        for start in range(0, len(order), batch_size):
            idx = order[start:start + batch_size]
            n = max(len(ids[i]) for i in idx)
            input_ids = torch.full((len(idx), n), tok.pad_token_id, dtype=torch.long)
            attn = torch.zeros((len(idx), n), dtype=torch.long)
            for r, i in enumerate(idx):
                input_ids[r, n - len(ids[i]):] = torch.tensor(ids[i])
                attn[r, n - len(ids[i]):] = 1
            gen = model.generate(input_ids=input_ids.to(model.device), attention_mask=attn.to(model.device),
                                 max_new_tokens=max_new_tokens, do_sample=False, pad_token_id=tok.pad_token_id)
            for r, i in enumerate(idx):
                toks = gen[r, n:].tolist()
                cut = next((k for k, t in enumerate(toks) if t in eos), None)
                hit_limit = cut is None
                toks = toks if hit_limit else toks[:cut]
                out[i] = {"text": tok.decode(toks, skip_special_tokens=True).strip(),
                          "n_prompt": len(ids[i]), "n_new": len(toks), "hit_limit": hit_limit}
    return out  # type: ignore[return-value]


def retrieve_contexts(cases: list[dict], retrieval: str, k: int, cache_path: Path, factory=None) -> dict:
    """``{case id: [hit, ...]}`` for the top-``k`` articles of a retrieval configuration (cached on disk)."""
    from ..rag.hybrid import RetrieverFactory

    cache = json.loads(cache_path.read_text()) if cache_path.exists() else {}
    todo = [c for c in cases if c["id"] not in cache]
    if todo:
        factory = factory or RetrieverFactory()
        retrievers = {lang: factory.build(retrieval, lang) for lang in sorted({c["language"] for c in todo})}
        t0 = time.time()
        for i, c in enumerate(todo, 1):
            hits = retrievers[c["language"]].search(c["question"], k)
            cache[c["id"]] = [{key: h[key] for key in ("citation", "law", "article_num", "text", "score")} for h in hits]
            if i % 20 == 0 or i == len(todo):
                print(f"  retrieval {i}/{len(todo)}  ({time.time() - t0:.0f}s)", flush=True)
        cache_path.parent.mkdir(parents=True, exist_ok=True)
        cache_path.write_text(json.dumps(cache, ensure_ascii=False))
    return cache


def run_pipeline(name: str, cases: list[dict], model, tok, out_path: Path, retrieved: dict | None = None,
                 batch_size: int = 8, max_new_tokens: int = 512, chunk: int = 32) -> Path:
    """Generate one pipeline's answers for ``cases``; appends to ``out_path`` and skips ids already done."""
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    done = {json.loads(line)["id"] for line in out_path.open()} if out_path.exists() else set()
    todo = [c for c in cases if c["id"] not in done]
    print(f"[{name}] {len(done)} already done, {len(todo)} to generate", flush=True)
    t0 = time.time()
    for start in range(0, len(todo), chunk):
        part = todo[start:start + chunk]
        ctx = (lambda c: (retrieved or {}).get(c["id"], [])) if USES_RETRIEVAL[name] else (lambda c: None)
        msgs = [messages_for(name, c["question"], c["language"], ctx(c)) for c in part]
        res = generate(model, tok, msgs, max_new_tokens, batch_size, use_adapter=USES_ADAPTER[name])
        with out_path.open("a", encoding="utf-8") as f:
            for c, r in zip(part, res):
                f.write(json.dumps({
                    "id": c["id"], "language": c["language"], "stratum": c.get("stratum"), "split": c.get("split"),
                    "pipeline": name, "answer": r["text"], "n_prompt": r["n_prompt"], "n_new": r["n_new"],
                    "hit_limit": r["hit_limit"],
                    "retrieved": [h["citation"] for h in ctx(c)] if USES_RETRIEVAL[name] else None,
                }, ensure_ascii=False) + "\n")
        print(f"[{name}] {min(start + chunk, len(todo))}/{len(todo)}  ({time.time() - t0:.0f}s)", flush=True)
    return out_path
