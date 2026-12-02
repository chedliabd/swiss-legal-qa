#!/usr/bin/env bash
# Run ONCE on the rented GPU machine, inside the unpacked folder:   bash scripts/pod_setup.sh
# Checks the GPU, installs the project and the exact library versions tested on the Mac, keeps the model download on /workspace.
set -euo pipefail
cd "$(dirname "$0")/.."

echo "== GPU =="; nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv
echo "== disk =="; df -h /workspace . | cat

python - <<'EOF'
import sys, torch
print("python", sys.version.split()[0], "| torch", torch.__version__, "| cuda", torch.version.cuda)
major, minor = (int(x) for x in torch.__version__.split("+")[0].split(".")[:2])
assert (major, minor) >= (2, 6), "torch is older than 2.6 (needed by transformers 5): pick a newer PyTorch template"
assert torch.cuda.is_available(), "no CUDA GPU visible"
print("gpu:", torch.cuda.get_device_name(0), f"{torch.cuda.get_device_properties(0).total_memory / 1e9:.0f} GB")
EOF

# the model (16 GB) is downloaded into /workspace/hf, which survives a stop of the machine
mkdir -p /workspace/hf
grep -q "HF_HOME=/workspace/hf" ~/.bashrc 2>/dev/null || echo "export HF_HOME=/workspace/hf" >> ~/.bashrc
export HF_HOME=/workspace/hf

# one pip call so the three pinned libraries are resolved together with the project
pip install -q -e . "transformers==5.24.1" "peft==0.22.0" "accelerate==1.16.0"

python - <<'EOF'
import transformers, peft, accelerate, datasets, torch
import swiss_legal_qa
print("transformers", transformers.__version__, "| peft", peft.__version__, "| accelerate", accelerate.__version__,
      "| datasets", datasets.__version__)
print("project at", swiss_legal_qa.__file__)
EOF
echo
echo "setup done. In THIS terminal run:   source ~/.bashrc"
