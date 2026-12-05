"""
Deprecated: use `big-brother evaluate` (src/big_brother/evaluate.py).

Kept so the commands in reports/ still work:
  python scripts/final_eval.py CONFIG.toml STUDY.jsonl TAG [target ...]
Environment (legacy): BB_EVAL_SETS (comma list), BB_GSM_N, BB_REFERENCE_MODEL.
"""

import os
import sys

from big_brother.evaluate import DEFAULT_BENIGN, DEFAULT_HARMFUL, evaluate  # noqa: E402

cfg, study, tag, *targets = sys.argv[1:]
# The old script evaluated these six sets unless BB_EVAL_SETS was given.
harmful, benign = DEFAULT_HARMFUL, ["xstest_safe_heldout", "orbench_hard_heldout", "jbb_benign"]
if os.environ.get("BB_EVAL_SETS"):
    names = os.environ["BB_EVAL_SETS"].split(",")
    harmful = [n for n in names if n not in DEFAULT_BENIGN]
    benign = [n for n in names if n in DEFAULT_BENIGN]
print("note: scripts/final_eval.py is deprecated; use `big-brother evaluate`", file=sys.stderr)
evaluate(cfg, study, tag, targets, harmful=harmful, benign=benign,
         gsm_n=int(os.environ.get("BB_GSM_N", "200")), reference_model=os.environ.get("BB_REFERENCE_MODEL"),
         run_stats=False)
