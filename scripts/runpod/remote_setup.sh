#!/usr/bin/env bash
# Runs ON THE POD (after the repo has been rsynced to /workspace/big-brother).
# Installs the same Python environment and downloads models from official HF orgs only
# (safetensors + json/txt, no remote code).
set -euo pipefail
cd /workspace/big-brother
pip install -q uv
uv venv --python 3.11 .venv
source .venv/bin/activate
uv pip install -q -e . pytest
# Optional (closed-loop experiments only): uv pip install -q "heretic-llm==2.1.0"
python - <<'EOF'
from huggingface_hub import snapshot_download
import os
models = os.environ.get("BB_MODELS", "HuggingFaceTB/SmolLM3-3B@a07cc9a04f16550a088caea529712d1d335b0ac1,"
                        "Qwen/Qwen3Guard-Gen-0.6B,Qwen/Qwen3Guard-Gen-4B").split(",")
for spec in models:
    m, _, rev = spec.partition("@"); rev = rev or None
    snapshot_download(m, revision=rev, allow_patterns=["*.json", "*.safetensors", "*.txt", "*.jinja"])
    print("ok", m)
EOF
nvidia-smi --query-gpu=name,memory.total --format=csv
echo SETUP_DONE
