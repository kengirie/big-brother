#!/usr/bin/env bash
# One line per pod: completed trials of every study on it, finished evaluations, errors.
cd "$(dirname "$0")/../.."
PY=.venv-runpod/bin/python
for p in $($PY scripts/runpod/pod.py status | sed -n 's/^- \([^ ]*\) .*/\1/p'); do
  SSH=$($PY scripts/runpod/pod.py ssh "$p" 2>/dev/null) || { echo "$p: ssh not ready"; continue; }
  read -r -a S <<<"$SSH"
  printf '%s: ' "$p"
  "${S[@]}" -n -o ConnectTimeout=10 'cd /workspace/big-brother 2>/dev/null || exit; .venv/bin/python - <<"PYEOF" 2>/dev/null
import glob, json
from pathlib import Path
from big_brother.core.engine import open_study
out = []
for f in sorted(glob.glob("outputs/checkpoints/*/*.jsonl")):
    p = Path(f)
    if p.stat().st_mtime < __import__("time").time() - 6 * 3600:
        continue
    try:
        st = open_study(p)
        out.append(f"{p.parent.name}={sum(1 for t in st.trials if t.values)}")
    except Exception:
        pass
for f in sorted(glob.glob("outputs/final/*.json")):
    if "_stats" in f:
        continue
    d = json.load(open(f))
    out.append(f"eval:{Path(f).stem}={len([k for k in d if k != '_meta'])}")
print(" ".join(out))
PYEOF
grep -l -E "Traceback" logs/runs/*.log 2>/dev/null | tr "\n" " "'
done
$PY scripts/runpod/pod.py status | head -1
