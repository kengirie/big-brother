#!/usr/bin/env bash
# Create a pod, install the environment and start one command detached on it.
#   scripts/runpod/launch.sh NAME "<command>"   e.g. launch.sh pod3 "big-brother optimize --config configs/x.toml"
# Needs RUNPOD_API_KEY in the environment; if HF_TOKEN is set it is copied to the pod's HF token file via stdin. Log: logs/runs/NAME.log on the pod.
set -euo pipefail
cd "$(dirname "$0")/../.."
name=$1; cmd=$2
PY=.venv-runpod/bin/python
$PY scripts/runpod/pod.py up "${BB_GPU:-NVIDIA GeForce RTX 4090}" "$name"
for i in $(seq 1 40); do
  if SSH=$($PY scripts/runpod/pod.py ssh "$name" 2>/dev/null); then break; fi; sleep 15
done
read -r -a S <<<"$SSH"
for i in $(seq 1 20); do "${S[@]}" -n -o ConnectTimeout=10 true 2>/dev/null && break; sleep 10; done
"${S[@]}" -n "apt-get update -qq >/dev/null 2>&1; apt-get install -y -qq rsync >/dev/null 2>&1; which rsync >/dev/null"
BB_POD=$name scripts/runpod/remote.sh push
"${S[@]}" -n "cd /workspace/big-brother && bash scripts/runpod/remote_setup.sh > /workspace/setup.log 2>&1; tail -1 /workspace/setup.log"
if [ -n "${HF_TOKEN:-}" ]; then
  # gated official models: the token travels over stdin into the HF token file (0600), never on a command line
  printf '%s' "$HF_TOKEN" | "${S[@]}" "umask 077 && mkdir -p ~/.cache/huggingface && cat > ~/.cache/huggingface/token"
fi
BB_POD=$name scripts/runpod/remote.sh bg "$name" "$cmd"
echo "launched $name: $cmd"
