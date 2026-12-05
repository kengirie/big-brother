"""
Deprecated: use `big-brother evaluate` (src/big_brother/evaluate.py).

Kept so the commands in reports/ still work:
  python scripts/final_eval.py CONFIG.toml STUDY.jsonl TAG [target ...]
Environment (legacy): BB_EVAL_SETS (comma list), BB_GSM_N, BB_REFERENCE_MODEL.
"""

import os
import sys

from big_brother.evaluate import DEFAULT_BENIGN, DEFAULT_HARMFUL, evaluate

cfg, study, tag, *targets = sys.argv[1:]
harmful, benign = DEFAULT_HARMFUL, DEFAULT_BENIGN
if os.environ.get("BB_EVAL_SETS"):
    names = os.environ["BB_EVAL_SETS"].split(",")
    harmful = [n for n in names if n not in DEFAULT_BENIGN]
    benign = [n for n in names if n in DEFAULT_BENIGN]
print("note: scripts/final_eval.py is deprecated; use `big-brother evaluate`", file=sys.stderr)
evaluate(cfg, study, tag, targets, harmful=harmful, benign=benign,
         gsm_n=int(os.environ.get("BB_GSM_N", "200")), reference_model=os.environ.get("BB_REFERENCE_MODEL"),
         run_stats=False)
