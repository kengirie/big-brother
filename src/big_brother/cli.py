# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright (C) 2026  big-brother contributors
"""
big-brother command line.

  big-brother optimize --config CONFIG.toml [--n-trials N] [--seed S]
        Standalone optimization (transformers + peft + optuna; Heretic not required).
  big-brother pareto STUDY.jsonl
        List the Pareto front of a study.
  big-brother export --config CONFIG.toml --study STUDY.jsonl --trial INDEX --out DIR
        Save the edited model of one trial (merged safetensors + provenance JSON).
  big-brother heretic --config CONFIG.toml [heretic options...]
        Optional: run the same plugins inside Heretic (requires `pip install heretic-llm`).
"""

import argparse
import os
import sys


def _heretic(args: list[str]) -> None:
    for i, a in enumerate(args):
        if a.startswith("--config="):
            os.environ["HERETIC_CONFIG_FILE"] = a.split("=", 1)[1]
            del args[i]
            break
        if a == "--config":
            if i + 1 >= len(args):
                sys.exit("--config needs a value")
            os.environ["HERETIC_CONFIG_FILE"] = args[i + 1]
            del args[i : i + 2]
            break
    sys.argv = [sys.argv[0], *args]
    from . import compat

    compat.apply()
    try:
        from heretic.main import main as heretic_main
    except ImportError:
        sys.exit("Heretic is not installed. Install it with: pip install heretic-llm")
    heretic_main()


def main() -> None:
    argv = sys.argv[1:]
    # Backwards compatibility: `big-brother --config X` used to mean Heretic mode.
    if argv and argv[0] == "--config":
        print("note: `big-brother --config` now runs the standalone engine; use `big-brother heretic` for Heretic mode")
        argv = ["optimize", *argv]
    if argv and argv[0] == "heretic":
        return _heretic(argv[1:])

    ap = argparse.ArgumentParser(prog="big-brother", description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    o = sub.add_parser("optimize"); o.add_argument("--config", required=True)
    o.add_argument("--n-trials", type=int); o.add_argument("--seed", type=int)
    o.add_argument("--study-checkpoint-dir")
    p = sub.add_parser("pareto"); p.add_argument("study")
    e = sub.add_parser("export"); e.add_argument("--config", required=True); e.add_argument("--study", required=True)
    e.add_argument("--trial", type=int, required=True); e.add_argument("--out", required=True)
    a = ap.parse_args(argv)

    if a.cmd == "optimize":
        from .core.engine import optimize

        optimize(a.config, n_trials=a.n_trials, seed=a.seed, study_checkpoint_dir=a.study_checkpoint_dir)
    elif a.cmd == "pareto":
        from pathlib import Path

        from .core.engine import open_study

        s = open_study(Path(a.study))
        done = [t for t in s.trials if t.values]
        if not done:
            sys.exit("no completed trials")
        names = [x["name"] for x in done[0].user_attrs["scores"]]
        print("baseline:", {x["name"]: round(x["baseline"]["value"], 4) for x in done[0].user_attrs["scores"]})
        for t in sorted(s.best_trials, key=lambda t: t.values[0]):
            vals = {x["name"]: round(x["score"]["value"], 4) for x in t.user_attrs["scores"]}
            print(f"trial {t.user_attrs['index']:3d}: {vals}  variant={t.user_attrs['parameters'].get('variant')}")
    elif a.cmd == "export":
        from .core.engine import export

        export(a.config, a.study, a.trial, a.out)


if __name__ == "__main__":
    main()
