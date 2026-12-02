"""Batched generation on a tiny local model (skipped when the model is not in the Hugging Face cache)."""
import json

import pytest

TINY = "Qwen/Qwen2.5-0.5B-Instruct"


@pytest.fixture(scope="module")
def tiny():
    pytest.importorskip("transformers")
    from swiss_legal_qa.evaluation.generation import load_model
    try:
        import transformers
        transformers.AutoTokenizer.from_pretrained(TINY, local_files_only=True)
    except Exception:
        pytest.skip("tiny model not cached")
    return load_model(TINY, cpu=True)


def msgs(text):
    return [{"role": "system", "content": "You are brief."}, {"role": "user", "content": text}]


def test_batch_generation_equals_one_by_one_despite_left_padding(tiny):
    from swiss_legal_qa.evaluation.generation import generate
    model, tok = tiny
    convs = [msgs("Say hello in French."), msgs("List three Swiss cantons and explain, in one long sentence, why each one is famous.")]
    batched = generate(model, tok, convs, max_new_tokens=12, batch_size=2)
    single = [generate(model, tok, [c], max_new_tokens=12, batch_size=1)[0] for c in convs]
    assert [b["text"] for b in batched] == [s["text"] for s in single]
    assert batched[0]["n_prompt"] < batched[1]["n_prompt"]           # different lengths were really padded


def test_run_pipeline_resumes_and_writes_one_line_per_case(tiny, tmp_path):
    from swiss_legal_qa.evaluation.generation import run_pipeline
    model, tok = tiny
    cases = [{"id": f"c{i}", "language": "fr", "question": "Le contrat est nul.", "stratum": "private", "split": "dev"} for i in range(3)]
    out = tmp_path / "baseline__dev.jsonl"
    run_pipeline("baseline", cases[:2], model, tok, out, batch_size=2, max_new_tokens=6, chunk=2)
    run_pipeline("baseline", cases, model, tok, out, batch_size=2, max_new_tokens=6, chunk=2)      # only c2 is new
    rows = [json.loads(line) for line in out.read_text().splitlines()]
    assert [r["id"] for r in rows] == ["c0", "c1", "c2"]
    assert all(r["pipeline"] == "baseline" and r["retrieved"] is None for r in rows)
