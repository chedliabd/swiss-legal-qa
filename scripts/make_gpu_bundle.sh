#!/usr/bin/env bash
# Pack what the rented GPU machine needs into ONE file (run on the Mac, from anywhere).
#
#   bash scripts/make_gpu_bundle.sh [output.tar.gz]        default: ~/Desktop/nightcall_gpu_bundle.tar.gz
#   GENERATE_ONLY=1 bash scripts/make_gpu_bundle.sh        small bundle for answering only (no training sets): code, benchmark, both adapters, retrieval
#
# Inside the file (top folder swiss-legal-qa/): the code (src/, scripts/, pyproject.toml), the fine-tuning set
# (and the second adapter's, if built), the end-to-end benchmark, and the articles already retrieved for the benchmark (so the machine needs neither
# the 350 MB search index nor the embedding model). Not included: raw laws, search index, anything private.
set -euo pipefail

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
OUT="${1:-$HOME/Desktop/nightcall_gpu_bundle.tar.gz}"
STAGE="$(mktemp -d)/swiss-legal-qa"
mkdir -p "$STAGE/artifacts/runs/generation"

GENERATE_ONLY="${GENERATE_ONLY:-0}"
need_list="artifacts/benchmark_v1 src scripts pyproject.toml"
[ "$GENERATE_ONLY" = "1" ] || need_list="artifacts/domain_ft_train_v1 $need_list"
for need in $need_list; do
  [ -e "$ROOT/$need" ] || { echo "missing: $need"; exit 1; }
done

rsync -a --exclude '__pycache__' --exclude '*.egg-info' --exclude '.DS_Store' \
  "$ROOT/src" "$ROOT/scripts" "$ROOT/pyproject.toml" "$STAGE/"
rsync -a --exclude '.DS_Store' "$ROOT/artifacts/benchmark_v1" "$STAGE/artifacts/"
[ "$GENERATE_ONLY" = "1" ] || rsync -a --exclude '.DS_Store' "$ROOT/artifacts/domain_ft_train_v1" "$STAGE/artifacts/"
# the first adapter (54 MB, final weights only), so one machine session can run every setup without another upload
if [ -d "$ROOT/artifacts/domain_adapter_v1/final" ]; then
  mkdir -p "$STAGE/artifacts/domain_adapter_v1"
  rsync -a --exclude '.DS_Store' "$ROOT/artifacts/domain_adapter_v1/final" "$STAGE/artifacts/domain_adapter_v1/"
  echo "including the first adapter (domain_adapter_v1/final)"
fi
# the second adapter (final weights only)
if [ -d "$ROOT/artifacts/domain_adapter_raft_v1/final" ]; then
  mkdir -p "$STAGE/artifacts/domain_adapter_raft_v1"
  rsync -a --exclude '.DS_Store' "$ROOT/artifacts/domain_adapter_raft_v1/final" "$STAGE/artifacts/domain_adapter_raft_v1/"
  echo "including the second adapter (domain_adapter_raft_v1/final)"
fi
# the second adapter's training set (articles in the prompt), when it has been built
if [ "$GENERATE_ONLY" != "1" ] && [ -d "$ROOT/artifacts/domain_raft_train_v1" ]; then
  rsync -a --exclude '.DS_Store' "$ROOT/artifacts/domain_raft_train_v1" "$STAGE/artifacts/"
  echo "including the second adapter's training set (domain_raft_train_v1)"
fi

n=0
for f in "$ROOT"/artifacts/runs/generation/retrieval__dense__*.json; do
  [ -e "$f" ] || continue
  cp "$f" "$STAGE/artifacts/runs/generation/"; n=$((n + 1))
done
[ "$n" -gt 0 ] || { echo "no retrieved articles found. First run:  python scripts/run_pipelines.py --split dev --retrieve-only"; exit 1; }

COPYFILE_DISABLE=1 tar -czf "$OUT" -C "$(dirname "$STAGE")" swiss-legal-qa
echo "bundle written: $OUT ($(du -h "$OUT" | cut -f1)), $n retrieval file(s)"
echo "contents:"; tar -tzf "$OUT" | grep -v '/$' | sed 's|/[^/]*$||' | sort | uniq -c | sort -rn | head -12
