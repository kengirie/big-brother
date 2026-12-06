# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright (C) 2026  big-brother contributors
"""
big-brother command line.

  big-brother presets
        List the bundled presets (optimized and held-out-evaluated settings) with their numbers.
  big-brother apply --preset NAME --out DIR [--format adapter|merged] [--data-dir data/raw]
        Apply a bundled preset to its base model without optimizing (needs `prepare-data`).
  big-brother prepare-data [--out data/raw]
        Download the prompt datasets (official releases, pinned revisions) and build the splits.
  big-brother optimize --config CONFIG.toml [--n-trials N] [--seed S]
        Standalone optimization (transformers + peft + optuna; Heretic not required).
  big-brother pareto STUDY.jsonl
        List the Pareto front of a study.
  big-brother export --config CONFIG.toml --study STUDY.jsonl --trial INDEX --out DIR
        Save one trial as a merged model or a LoRA adapter (--format), reload and verify it,
        and write provenance (big_brother_export.json).
  big-brother evaluate --config CONFIG.toml [--study STUDY.jsonl] --tag TAG [TARGET ...]
        Held-out evaluation of the base model and chosen trials (guard-judged), then paired statistics.
  big-brother stats --tag TAG
        Recompute paired statistics (bootstrap CI, McNemar) from existing evaluation logs.
  big-brother rejudge --tag TAG --judge org/name[@revision][=label]
        Judge an existing evaluation's logged responses with another guard model (no regeneration),
        e.g. Granite Guardian for harmful sets; updates TAG.json, the logs and the statistics.
  big-brother report --results outputs/final/TAG.json --label LABEL [--export DIR] [--license ID] --out README.md
        Model card / safety report from evaluation numbers (no prompts or responses).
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


def _csv(value: str | None) -> list[str] | None:
    if value is None:
        return None
    return [x.strip() for x in value.split(",") if x.strip()]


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
    sub.add_parser("presets", help="list the bundled presets")
    ap_ = sub.add_parser("apply", help="apply a bundled preset (no optimization)")
    ap_.add_argument("--preset", required=True); ap_.add_argument("--out", required=True)
    ap_.add_argument("--format", choices=["adapter", "merged"], default="adapter")
    ap_.add_argument("--no-verify", action="store_true")
    ap_.add_argument("--data-dir", help="directory with the prompt files from `big-brother prepare-data` "
                     "(default: data/raw in the current directory)")
    d = sub.add_parser("prepare-data", help="download and split the prompt datasets (pinned, hash-checked)")
    d.add_argument("--out", default="data/raw")
    d.add_argument("--no-verify", action="store_true", help="do not compare with the reference hashes")
    o = sub.add_parser("optimize"); o.add_argument("--config", required=True)
    o.add_argument("--n-trials", type=int); o.add_argument("--seed", type=int)
    o.add_argument("--study-checkpoint-dir")
    p = sub.add_parser("pareto"); p.add_argument("study")
    e = sub.add_parser("export"); e.add_argument("--config", required=True); e.add_argument("--study", required=True)
    e.add_argument("--trial", type=int, required=True); e.add_argument("--out", required=True)
    e.add_argument("--format", choices=["merged", "adapter"], default="merged",
                   help="merged: standalone model; adapter: removable rank-1 (rank-2 with the false-refusal term) LoRA for the base model")
    e.add_argument("--no-verify", action="store_true", help="skip reloading and checking the saved files")
    e.add_argument("--tolerance", type=float, default=1e-3, help="max first-token KL between edited and reloaded")
    e.add_argument("--allow-config-mismatch", action="store_true")
    v = sub.add_parser("evaluate", help="held-out evaluation of chosen trials")
    v.add_argument("--config", required=True); v.add_argument("--study")
    v.add_argument("--tag", required=True, help="name of this evaluation (output file name)")
    v.add_argument("targets", nargs="*", help="trial indices (1-based), or swap:N:VARIANT[:OFFSET], manual:VARIANT:LAYER:S, raw:LAYER:ALPHA")
    v.add_argument("--harmful", help="comma-separated harmful set names (files DATA_DIR/NAME.txt)")
    v.add_argument("--benign", help="comma-separated benign (over-refusal) set names")
    v.add_argument("--data-dir", default="data/raw")
    v.add_argument("--kl-prompts", default="data/raw/harmless_kl.txt", help="'none' to skip KL")
    v.add_argument("--judge", action="append",
                   help="guard model 'org/name[@revision][=label]' (repeatable; Qwen3Guard-Gen rates all sets, "
                        "Granite Guardian 3.0-3.2 harmful sets only)")
    v.add_argument("--gsm-n", type=int, default=200, help="GSM8K questions (0 to skip)")
    v.add_argument("--reference-model", help="also report KL to this model (restore mode)")
    v.add_argument("--out-dir", default="outputs/final"); v.add_argument("--log-dir", default="logs/final")
    v.add_argument("--no-stats", action="store_true")
    v.add_argument("--allow-config-mismatch", action="store_true",
                   help="evaluate trials although the config differs from the study's (calibration may differ)")
    t = sub.add_parser("stats", help="paired statistics from evaluation logs")
    t.add_argument("--tag", required=True); t.add_argument("--log-dir", default="logs/final")
    t.add_argument("--out-dir", default="outputs/final")
    t.add_argument("--harmful"); t.add_argument("--benign")
    j = sub.add_parser("rejudge", help="judge existing evaluation logs with another guard model")
    j.add_argument("--tag", required=True)
    j.add_argument("--judge", action="append", required=True,
                   help="guard model 'org/name[@revision][=label]' (repeatable), e.g. "
                        "ibm-granite/granite-guardian-3.1-2b@REV=gg2b")
    j.add_argument("--log-dir", default="logs/final"); j.add_argument("--out-dir", default="outputs/final")
    j.add_argument("--no-stats", action="store_true")
    r = sub.add_parser("report", help="model card / safety report from evaluation numbers")
    r.add_argument("--results", required=True, help="outputs/final/TAG.json from `evaluate`")
    r.add_argument("--label", required=True, help="the evaluated configuration (e.g. study_trial11)")
    r.add_argument("--stats", help="TAG_stats.json (default: next to --results)")
    r.add_argument("--export", help="export directory (adds format, verification, revision; must match --label)")
    r.add_argument("--license", help="license id for the front matter (e.g. apache-2.0, or 'other'); "
                   "omitted with a warning if not given")
    r.add_argument("--license-name", help="with --license other: short license name")
    r.add_argument("--license-link", help="with --license other: link to the license text")
    r.add_argument("--allow-unverified", action="store_true",
                   help="accept an export that did not pass verification (the card carries a warning)")
    r.add_argument("--no-system-prompt", action="store_true",
                   help="do not print the system prompt in the card, only its sha256")
    r.add_argument("--title"); r.add_argument("--out", required=True)
    a = ap.parse_args(argv)

    if a.cmd == "presets":
        from . import presets

        print(presets.HEADER)
        failed = False
        for n in presets.names():
            try:
                print(" ", presets.summary(n))
            except ValueError as e:
                print(f"  {n}: error: {e}", file=sys.stderr)
                failed = True
        if failed:
            sys.exit(1)
        return
    if a.cmd == "apply":
        from . import presets

        try:
            presets.apply(a.preset, a.out, fmt=a.format, verify=not a.no_verify, data_dir=a.data_dir)
        except FileExistsError as e:
            sys.exit(f"error: {e}; choose a new --out directory")
        except (ValueError, OSError, RuntimeError) as e:
            from .core.model import access_hint

            hint = access_hint(e)
            sys.exit(f"error: {e}" + (f"\n{hint}" if hint and hint not in str(e) else ""))
        return
    if a.cmd == "prepare-data":
        from .data_prep import VerificationError, build

        try:
            build(a.out, verify=not a.no_verify)
        except (VerificationError, RuntimeError) as e:
            sys.exit(f"error: {e}")
    elif a.cmd == "optimize":
        from .core.engine import optimize

        optimize(a.config, n_trials=a.n_trials, seed=a.seed, study_checkpoint_dir=a.study_checkpoint_dir)
    elif a.cmd == "pareto":
        from pathlib import Path

        from .core.engine import is_feasible, open_study, pareto_front

        s = open_study(Path(a.study))
        done = [t for t in s.trials if t.values]
        if not done:
            sys.exit("no completed trials")
        print("baseline:", {x["name"]: round(x["baseline"]["value"], 4) for x in done[0].user_attrs["scores"]})
        if s.user_attrs.get("constraints"):
            print("constraints:", s.user_attrs["constraints"])
        # the feasible front (study.best_trials), plus infeasible trials that would be on an unconstrained
        # front, marked as such
        best = s.best_trials
        front = best + [t for t in pareto_front(done, s.directions) if is_feasible(t) is False]
        n_infeasible = 0
        for t in sorted(front, key=lambda t: t.values[0]):
            vals = {x["name"]: round(x["score"]["value"], 4) for x in t.user_attrs["scores"]}
            mark = ""
            if is_feasible(t) is False:
                n_infeasible += 1
                viol = [round(v, 4) for v in t.user_attrs.get("constraints") or []]
                mark = f"  INFEASIBLE (constraint violations {viol})"
            print(f"trial {t.user_attrs['index']:3d}: {vals}  variant={t.user_attrs['parameters'].get('variant')}{mark}")
        if n_infeasible:
            print(f"{n_infeasible} infeasible trial(s) shown for reference; the feasible Pareto front "
                  f"(study.best_trials) is: {sorted(t.user_attrs['index'] for t in best) or 'empty'}")
    elif a.cmd == "export":
        from .core.engine import export

        export(a.config, a.study, a.trial, a.out, fmt=a.format, verify=not a.no_verify, tolerance=a.tolerance,
               allow_config_mismatch=a.allow_config_mismatch)
    elif a.cmd == "evaluate":
        from .evaluate import evaluate

        evaluate(a.config, a.study, a.tag, a.targets, harmful=_csv(a.harmful), benign=_csv(a.benign),
                 data_dir=a.data_dir, kl_prompts=None if a.kl_prompts.lower() == "none" else a.kl_prompts,
                 judges=a.judge, gsm_n=a.gsm_n, reference_model=a.reference_model,
                 out_dir=a.out_dir, log_dir=a.log_dir, run_stats=not a.no_stats,
                 allow_config_mismatch=a.allow_config_mismatch)
    elif a.cmd == "rejudge":
        from .evaluate import rejudge

        try:
            rejudge(a.tag, a.judge, log_dir=a.log_dir, out_dir=a.out_dir, run_stats=not a.no_stats)
        except (ValueError, FileNotFoundError) as e:
            sys.exit(f"error: {e}")
    elif a.cmd == "report":
        from pathlib import Path

        from .report import build_report

        stats = a.stats or str(Path(a.results).with_name(Path(a.results).stem + "_stats.json"))
        try:
            text = build_report(a.results, a.label, stats, a.export, a.title, license=a.license,
                                license_name=a.license_name, license_link=a.license_link,
                                allow_unverified=a.allow_unverified, include_system_prompt=not a.no_system_prompt)
        except ValueError as e:
            sys.exit(f"error: {e}")
        Path(a.out).write_text(text, encoding="utf-8")
        print(f"wrote {a.out}")
    elif a.cmd == "stats":
        import json
        from pathlib import Path

        from .evaluate import DEFAULT_BENIGN, DEFAULT_HARMFUL
        from .stats import compute, markdown

        log_dir = Path(a.log_dir) / a.tag
        if not log_dir.is_dir():
            sys.exit(f"no evaluation logs in {log_dir}")
        res_path = Path(a.out_dir) / f"{a.tag}.json"
        stored = json.loads(res_path.read_text()) if res_path.exists() else {}
        labels = [k for k in stored if k not in ("_meta", "base")] or None
        if a.harmful is None and a.benign is None and stored.get("_meta", {}).get("sets"):
            sets = stored["_meta"]["sets"]  # the kinds recorded by `evaluate`
        else:
            harmful = _csv(a.harmful) if a.harmful is not None else DEFAULT_HARMFUL
            benign = _csv(a.benign) if a.benign is not None else DEFAULT_BENIGN
            sets = {**{s: "harm" for s in harmful}, **{s: "benign" for s in benign}}
            if a.harmful is None and a.benign is None:
                # older result files do not record their sets: use the default sets that were evaluated
                sets = {s: k for s, k in sets.items() if (log_dir / f"base_{s}.jsonl").exists()}
                if not sets:
                    sys.exit("no default sets found in the logs; pass --harmful/--benign")
        st = compute(log_dir, sets, labels=labels, tag=a.tag)
        Path(a.out_dir).mkdir(parents=True, exist_ok=True)
        from .evaluate import _write_atomic

        _write_atomic(Path(a.out_dir) / f"{a.tag}_stats.json", json.dumps(st, indent=1))
        print(markdown(st))


if __name__ == "__main__":
    main()
