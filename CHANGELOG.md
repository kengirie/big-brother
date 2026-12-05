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
  McNemar, strict safe rate, label breakdown) from evaluation logs. Reproduces the numbers of
  the previous `scripts/stats_final.py` exactly.
- GitHub Actions CI: ruff, pytest on Python 3.11–3.13 (standalone) and 3.11 (with Heretic),
  package build + `twine check`.
- `CHANGELOG.md`, `SECURITY.md`, `CONTRIBUTING.md`, package metadata.

### Changed
- `scripts/final_eval.py` and `scripts/stats_final.py` are thin deprecated wrappers around the
  new commands.
- The sdist only contains the package, tests, configs, scripts and docs.

### Fixed
- ROSI `direction_model`: helper no longer closes over a variable that is deleted later
  (behaviour unchanged; flagged by the linter).

## [0.1.0.dev0] – 2026-12-04
- First public snapshot: standalone engine (`optimize`, `pareto`, `export`, optional `heretic`
  adapter), gated ROSI modifier (contrast / probe / nullspace gates), guard-judged safety and
  over-refusal scorers, KL scorers, GSM8K/MGSM capability scorer, 209 tests.
