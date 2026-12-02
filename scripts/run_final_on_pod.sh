#!/usr/bin/env bash
# On the GPU machine, from /workspace/swiss-legal-qa:   bash scripts/run_final_on_pod.sh
#
# The ONE test generation for all five setups, plus a dev rerun of the two setups that were cut at 512 tokens.
# Two jobs share the GPU (each needs about 35 GB, the card has 80 GB):
#   A  test split, baseline + rag + ft + ft_rag   (first adapter)
#   B  test split, raft                           (second adapter), then dev baseline + rag again with the same cap
# Every job is resumable: if one dies, run this script again and finished cases are skipped.
# The cap is 1,024 new tokens for every setup (it was 512 on dev, where 51% of zero-shot and 31% of RAG answers were cut).
set -u
cd "$(dirname "$0")/.."
export HF_HOME="${HF_HOME:-/workspace/hf}"
CAP=1024
BATCH="${BATCH:-16}"

for f in artifacts/domain_adapter_v1/final/adapter_model.safetensors \
         artifacts/domain_adapter_raft_v1/final/adapter_model.safetensors \
         artifacts/runs/generation/retrieval__dense__test.json \
         artifacts/runs/generation/retrieval__dense__dev.json; do
  [ -f "$f" ] || { echo "missing: $f (is the bundle complete?)"; exit 1; }
done
if pgrep -f 'scripts/[r]un_pipelines.py' >/dev/null; then
  echo "a generation is already running on this machine: not starting another one"; exit 1
fi

# the model (16 GB) is downloaded once here, so the two jobs do not both download it at the same time
echo "making sure the model is on the disk (16 GB the first time, a few minutes)..."
python - <<'PY'
from huggingface_hub import snapshot_download
from swiss_legal_qa.config import GENERATION_MODEL
print("model files at", snapshot_download(GENERATION_MODEL))
PY
[ $? -eq 0 ] || { echo "the model download failed: check the internet access of the machine and run this script again"; exit 1; }

# dev rerun writes to its own folder, so it cannot mix with the 512-token answers kept on the Mac
mkdir -p artifacts/runs/generation_dev_1024
cp artifacts/runs/generation/retrieval__dense__dev.json artifacts/runs/generation_dev_1024/

setsid nohup python scripts/run_pipelines.py --split test --final --batch "$BATCH" --max-new-tokens $CAP \
  --adapter artifacts/domain_adapter_v1/final > final_A.log 2>&1 < /dev/null &

setsid nohup bash -c "
python scripts/run_pipelines.py --split test --final --batch $BATCH --max-new-tokens $CAP --pipelines raft \
  --adapter artifacts/domain_adapter_raft_v1/final > final_B.log 2>&1
python scripts/run_pipelines.py --split dev --batch $BATCH --max-new-tokens $CAP --pipelines baseline,rag \
  --out-dir artifacts/runs/generation_dev_1024 > dev1024_C.log 2>&1
" > /dev/null 2>&1 < /dev/null &

sleep 2
echo "started: job A (test: baseline, rag, ft, ft_rag) and job B (test: raft, then dev rerun at 1,024 tokens)."
echo "progress:  tail -c 300 final_A.log | tr '\\r' '\\n' | tail -n 2     (same for final_B.log, dev1024_C.log)"
echo "You can leave the terminal; the files are written as the answers come in."
