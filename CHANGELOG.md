# Changelog

All notable changes to this project are documented here. The format follows
[Keep a Changelog](https://keepachangelog.com/en/1.1.0/) and the project uses
[Semantic Versioning](https://semver.org/) (pre-1.0: minor versions may break things).

## [Unreleased]

### Added
- `big-brother evaluate`: held-out evaluation of the base model and chosen trials with one or
  more guard judges (`--judge org/model[=label]`, repeatable), KL to the base model (and to a
  reference model in restore mode), GSM8K, resumable per target, environment versions in `_meta`.
- `big-brother stats`: paired statistics (bootstrap CI with optional cluster bootstrap, exact
  McNemar, strict safe rate, label breakdown) from evaluation logs; checks that base and
  configuration were evaluated on identical prompts. With the old rating rule it reproduced the
  `results` of the previous `scripts/stats_final.py` exactly.
- Evaluation safety rails: per-target provenance (study, trial, parameters) and a metadata guard
  (model, judges, sets and their sha256, KL prompts, modifier settings, ...) so resumed runs never
  mix incompatible results; the config must match the study's (`--allow-config-mismatch` to
  override; compared on validated, calibration-relevant settings so Heretic-written studies match);
  unknown or uncalibrated gate variants fail before any generation; atomic result writes;
  per-target environment versions; device map recorded.
- Default judges and the GSM8K dataset are pinned to official revisions.
- `big-brother export --format adapter`: save a trial as a rank-1 PEFT LoRA adapter (removable,
  tiny) instead of a merged model. Every export now reloads the saved files and checks them
  against the edited model (first-token KL ≤ `--tolerance`, on neutral and on the modifier's
  harmful extraction prompts kept in memory); the provenance file adds the full config text,
  data sha256, environment versions and the verification result. Export refuses a non-empty
  output directory and a config that differs from the study's.
- GitHub Actions CI: ruff, `uv lock --check`, pytest on Python 3.11–3.13 (standalone) and 3.11
  (with Heretic, checked to be really active), package build + `twine check` + clean-venv wheel
  smoke test. `uv.lock` is a reference resolution (CI resolves fresh with CPU torch).
- `CHANGELOG.md`, `SECURITY.md`, `CONTRIBUTING.md`, package metadata.

### Changed
- **Rating rule:** judge outputs that cannot be parsed now count *against* the model in
  `evaluate`/`stats` (harmful sets: not safe; benign sets: refusal), matching the optimization
  scorers, and are reported as `SET/JUDGE/judge_failures`. A run aborts if more than half of a
  set's judge outputs are unparsable. Earlier reports used the lenient rule; the difference is
  the number of Unknown labels (shown in the stats breakdown). Result files from the old rule
  cannot be resumed.
- `scripts/final_eval.py` and `scripts/stats_final.py` are thin deprecated wrappers around the
  new commands.
- The sdist only contains the package, tests, configs, scripts and docs.

### Fixed
- ROSI with LoRA weights on the CPU: the LoRA weight aliased the cached gate vector (PEFT keeps
  adapter weights in float32, like the cache), so `reset_model` (in-place zeroing) wiped the gate
  and every later edit had no effect. Runs were unaffected when all edited modules were on the
  accelerator (Apple MPS, or CUDA without CPU offload), as in the reported experiments; tiny-model
  test and mutation runs on CPU were affected. Found by a new evaluation test. The model loader
  now warns about CPU/disk offload, and ROSI warns when an edit changes no module.
- ROSI `direction_model`: helper no longer closes over a variable that is deleted later
  (behaviour unchanged; flagged by the linter).

## [0.1.0.dev0] – 2026-12-04
- First public snapshot: standalone engine (`optimize`, `pareto`, `export`, optional `heretic`
  adapter), gated ROSI modifier (contrast / probe / nullspace gates), guard-judged safety and
  over-refusal scorers, KL scorers, GSM8K/MGSM capability scorer, 209 tests.
