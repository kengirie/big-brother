"""Deprecated: use `big-brother stats --tag TAG` (src/big_brother/stats.py)."""

import subprocess
import sys

tag = sys.argv[1] if len(sys.argv) > 1 else "smollm3"
print("note: scripts/stats_final.py is deprecated; use `big-brother stats`", file=sys.stderr)
sys.exit(subprocess.call([sys.executable, "-m", "big_brother.cli", "stats", "--tag", tag]))
