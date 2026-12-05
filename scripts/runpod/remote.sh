#!/usr/bin/env bash
# Helper to work with the active RunPod pod from the Mac.
#   scripts/runpod/remote.sh push            # rsync code + prompt data (no venv/models/logs) to the pod
#   scripts/runpod/remote.sh setup           # install env on the pod (official models only)
#   scripts/runpod/remote.sh run "<cmd>"     # run a command in /workspace/big-brother on the pod
#   scripts/runpod/remote.sh bg NAME "<cmd>" # start a long command detached (log: logs/runs/NAME.log)
#   scripts/runpod/remote.sh pull [PATH...]  # copy outputs/ and logs/ (or the given paths) back to the Mac;
#                                            # never overwrites newer local files (rsync --update)
# With several pods, choose one with BB_POD=<name> (see `pod.py status`).
set -euo pipefail
cd "$(dirname "$0")/../.."
PY=.venv-runpod/bin/python
SSH_CMD=$($PY scripts/runpod/pod.py ssh ${BB_POD:-})   # e.g. ssh -o ... -i KEY -p PORT root@IP
read -r -a SSH <<<"$SSH_CMD"
PORT=$(echo "$SSH_CMD" | sed -E 's/.*-p ([0-9]+).*/\1/')
HOST=$(echo "$SSH_CMD" | awk '{print $NF}')
KEY="$HOME/.ssh/runpod_bigbrother"
RSH="ssh -o StrictHostKeyChecking=accept-new -o ServerAliveInterval=30 -i $KEY -p $PORT"
REMOTE=/workspace/big-brother

case "${1:-}" in
  push)
    rsync -az --delete -e "$RSH" \
      --exclude .venv --exclude .venv-runpod --exclude mutants --exclude models --exclude logs \
      --exclude /outputs --exclude dist \
      --exclude 'outputs/checkpoints/*-heretic*' --exclude .git --exclude __pycache__ --exclude .coverage \
      ./ "$HOST:$REMOTE/"
    ;;
  setup)
    $RSH "$HOST" "bash $REMOTE/scripts/runpod/remote_setup.sh"
    ;;
  bg)
    name=$2; shift 2
    # (setsid nohup ... &) in a subshell, all fds redirected: the job survives and ssh returns at once
    $RSH -n "$HOST" "cd $REMOTE && mkdir -p logs/runs && (setsid nohup bash -c 'source .venv/bin/activate && $*' \
      > logs/runs/$name.log 2>&1 < /dev/null &) ; echo started $name"
    ;;
  run)
    shift
    $RSH "$HOST" "cd $REMOTE && source .venv/bin/activate && $*"
    ;;
  pull)
    shift
    mkdir -p outputs logs/runpod
    if [ "$#" -gt 0 ]; then
      for p in "$@"; do mkdir -p "$p"; rsync -azu -e "$RSH" "$HOST:$REMOTE/$p/" "$p/"; done
    else
      rsync -azu -e "$RSH" "$HOST:$REMOTE/outputs/" outputs/
      rsync -azu -e "$RSH" "$HOST:$REMOTE/logs/" logs/runpod/
    fi
    ;;
  *)
    echo "usage: $0 push|setup|run <cmd>|pull"; exit 2 ;;
esac
