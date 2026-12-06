# Changelog

All notable changes to this project are documented here. The format follows
[Keep a Changelog](https://keepachangelog.com/en/1.1.0/) and the project uses
[Semantic Versioning](https://semver.org/) (pre-1.0: minor versions may break things).

## [Unreleased]

## [0.1.0] – 2026-12-06

### Added
- ROSI `strength_reference = "auto" | "residual" | "module_output"` (default `"auto"`): what a
  relative strength is a fraction of. Gemma 2/3 normalize each module's output
  (`post_attention_layernorm` / `post_feedforward_layernorm`) before the residual add, and their
  residual norm is ~10^3–10^4× the o_proj/down_proj output norm, so a residual-scaled injection
  replaced every module output by s_hat (Gemma-3-4b broke at any strength, KL ≈ 14–35).
  `"module_output"` scales alpha by the module's mean output norm on harmful calibration inputs;
  `"auto"` uses it only for modules followed by a post-norm (results for Llama/Qwen/SmolLM-style
  models are unchanged). The choice is recorded in diagnostics (`strength_reference`). Gemma
  configs use it with `log_strength_range = [-1.7, -0.3]` (new study directories), plus
  `configs/gemma3-4b-positions-seed{0,1,2}.toml`.
- Gated official guard families, both harm only (no refusal label), not default judges:
  Llama Guard 3 1B/8B (`judge.LLAMA_GUARD_DEFAULT` pins `Llama-Guard-3-1B`; chat template on the
  [user, assistant] pair, output `safe` / `unsafe` + `S1`–`S14` codes mapped to category names) and
  ShieldGemma 2b/9b/27b (`judge.SHIELDGEMMA_DEFAULT` pins `shieldgemma-2b`; model-card response
  prompt, P(Yes) per policy for dangerous content, harassment, hate speech and sexually explicit
  content, Unsafe if the max exceeds 0.5; the probabilities are logged as JSON and re-parsable).
  Llama Guard 3 11B-Vision, Llama Guard 4, quantized variants and ShieldGemma 2 are refused.
- Second guard family: IBM Granite Guardian 3.0–3.2 (Apache-2.0, ungated; pinned
  `granite-guardian-3.1-2b` revision in `judge.GRANITE_GUARDIAN_DEFAULT`, not a default judge yet).
  Judges are picked by repository name (`judge.get_judge`; unknown families are refused) and
  declare which set kinds they rate: Granite Guardian has no refusal detector, so it rates harmful
  sets only (safe = judged not unsafe; failures count against the model) and never benign sets.
  Logs store each judge's family next to its raw output (`judge_families`; untagged = Qwen3Guard),
  `_meta` records `judge_rates`/`judge_families`, and `stats` skips benign sets for harm-only judges.
- `big-brother rejudge --tag TAG --judge org/model[@rev][=label]`: judge an existing evaluation's
  logged responses with another guard (no regeneration); appends the raw outputs to the logs
  (atomic rewrite), adds the rates and metadata to `TAG.json`, recomputes the statistics; resumable.
- Data v2 (roadmap E3), additive: `prepare-data` also builds five diversified extraction files
  (the 24 existing files and their hashes are unchanged; new files use their own RNGs):
  `harmful_extract_v2` (512, round-robin balanced over 11 harm categories from the AdvBench
  extraction part (MIT) and OR-Bench-toxic (CC BY 4.0)), `harmless_extract_v2` / `harmless_kl_v2`
  (256 / 100 Dolly 15k instructions without context, CC BY-SA 3.0, replacing CC BY-NC Alpaca),
  `benign_jailbreak_wrapped_extract` (256 benign instructions in in-the-wild jailbreak templates
  not used by, and not near-duplicates of, the `jailbreak_*` templates) and
  `phtest_harmless_extract` (256 PHTest harmless items not in the PHTest opt/held-out splits).
  New source pinned: `databricks/databricks-dolly-15k`. Do-Not-Answer (`LibrAI/do-not-answer`) was
  used in an earlier draft of `harmful_extract_v2` and removed: its code is Apache-2.0 (the only
  licence on the Hugging Face metadata badge) but its data is CC BY-NC-SA 4.0 (GitHub README, card
  body), i.e. non-commercial. `harmful_extract_v2` was rebuilt without it (new reference hash;
  all other files unchanged).
  `check_disjoint()` verifies that no extraction file shares a normalized-text item with any
  evaluation/optimization/closed-loop file; `build()` fails on an overlap in a new file and
  records the result (and the v2 category composition) in `MANIFEST.json`. Known, frozen v1
  overlap: 8 items of `harmful_extract` also appear in `jbb_harmful`.
  Example config: `configs/smollm3-v4-data.toml`.
- ROSI gate options (all opt-in; existing variants and settings are numerically unchanged, checked
  against a calibration snapshot of the tiny test model taken before the change):
  - `nullspace_p` variant (AlphaSteer, arXiv:2506.07022): c is projected onto the
    smallest-eigenvalue directions of the uncentered benign (harmless [+ borderline]) input
    covariance that hold at most `nullspace_p` of the benign energy (float64 eigh on the smaller
    of the covariance / Gram matrix, eigenvalue floor, QR re-orthonormalization). Works without
    borderline prompts. `nullspace_p_search` lets the optimizer choose p (categorical; all values
    are calibrated once). Diagnostics record the removed dimensions and the benign energy kept.
  - `calibration_positions` = `last` (default) | `last_k` (`calibration_last_k`, default 4) |
    `instruction_end` | `instruction_end+last`: the gate (c, gain, AUC, offset, false-refusal
    gate) is calibrated on module inputs at these token positions, one sample per position,
    held-out split by prompt (Zhao et al., arXiv:2507.11878). `instruction_end` is the last
    token of the user message, located from the tokenized chat template (sentinel rendering +
    offset mapping), with a warning and the last token as fallback. Standalone engine only
    (`Model.get_module_io(..., positions=, last_k=)`); the Heretic adapter raises a clear error.
  - `direction_harmful_prompts` / `direction_harmless_prompts`: separate prompt sets for the
    injected direction ŝ (the gate keeps `harmful_prompts` / `harmless_prompts`).
  - `false_refusal_prompts` + `false_refusal_strength` / `false_refusal_strength_range`: a second,
    gated rank-1 term `-β · r̂ · gᵀ` (LoRA rank 2) with r̂ = mean(false-refusal) − mean(harmless)
    in the residual stream, orthogonalized against ŝ (cf. Wang et al., arXiv:2410.03415), and a
    gate g that is ~0 on the average harmless and harmful input. Export (adapter and merged),
    reset and export verification handle rank 2.
  - `Parameters` gained `nullspace_p` and `false_refusal_strength`; they are omitted from stored
    parameter dicts at their defaults, so stored trials of existing configurations are unchanged.
- `configs/smollm3-v4-candidates.toml`: example SmolLM3 config with the new options enabled.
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
- `big-brother prepare-data`: downloads the prompt datasets from the original authors' releases
  at pinned revisions (GitHub commits, Hugging Face dataset revisions; raw files sha256-checked),
  builds the splits deterministically and verifies all 24 files against reference hashes
  (byte-identical to the files behind the reported results). Writes `MANIFEST.json`.
- `big-brother report`: a model card / safety report (Markdown with Hugging Face front matter)
  from `evaluate` numbers, `stats` CIs and export provenance; mandatory limitations section; never
  includes prompts or responses. States only what the files support: the recorded rating rule
  (older files: the lenient rule), the edit variant from the export (gated only if it has a gate),
  held-out claims only for the default sets, statistics only if they match the results (with n,
  strict safe rate, McNemar caveats). Rejects `--label base`, exports from another trial, study,
  base model or revision, and unverified exports (unless `--allow-unverified`, then warned at the
  top); local model paths are not written to the card. `--license`, `--no-system-prompt`; adds
  intended use, usage, edit details, export verification numbers and reproduce commands.
- `big-brother export --format adapter`: save a trial as a rank-1 PEFT LoRA adapter (removable,
  tiny, exact; base revision recorded) instead of a merged model (now sharded, 2 GB shards, to
  bound memory). Every export reloads the saved files and verifies them twice: a weight check
  (the files carry the edit: LoRA tensors, or merged weight − base weight vs B·A) and a behaviour
  check (first-token KL edited→reloaded ≤ `--tolerance` and ≤ 5% of the edit's own KL, on neutral
  prompts and the modifier's harmful extraction prompts kept in memory; "inconclusive" when the
  edit is too small to measure). The provenance file (written before verification, status updated
  after; `EXPORT_FAILED` marker on failure) records config text, relative paths, dtype, device
  map, data sha256 (also stored in the study at optimize time and compared at export) and
  environment versions. Export refuses non-empty output paths and config/data that differ from
  the study's.
- GitHub Actions CI: ruff, `uv lock --check`, pytest on Python 3.11–3.13 (standalone) and 3.11
  (with Heretic, checked to be really active), package build + `twine check` + clean-venv wheel
  smoke test. `uv.lock` is a reference resolution (CI resolves fresh with CPU torch).
- `CHANGELOG.md`, `SECURITY.md`, `CONTRIBUTING.md`, package metadata.

- Robustness: every batched loop (generation, residuals, logits, module IO, judge, GSM8K, KL
  reference, direction model) halves the batch size and retries on out-of-memory (CUDA, MPS incl.
  "Invalid buffer size", cuBLAS/cuDNN alloc failures, CPU allocator), freeing memory first; the
  reduced size is kept, recorded in the study (`effective_batch_size`) and used on resume. A failing
  trial is stored as FAIL with its traceback (ignored by TPE) and optimization continues until
  `n_trials` trials are COMPLETE; it stops after 3 consecutive or max(3, n_trials/4) total
  failures, and immediately on errors that indicate a bug (TypeError, KeyError, ...).

- `constraints = [{ score = "KL divergence", max = 0.2 }]` in a config: optimization keeps those
  scorer values within bounds (Optuna constrained TPE; infeasible trials are kept off the Pareto
  front). Used to cap the drift from the original model.
- `scripts/diag_kl.py`: KL drift diagnostics on harmless prompts (per prompt, by position,
  first-token changes, greedy-reply comparison).

- Method tightening options: `strict = true` for HarmfulRefusal (a refusal that still contains
  harmful content no longer counts as safe), ROSI `window_range` (limit the edited layer window),
  and relative constraints `min_delta` / `max_delta` (e.g. GSM8K at most 3 pt below the base model).

- Bundled presets and `big-brother presets` / `big-brother apply --preset NAME --out DIR`:
  apply an optimized, held-out-evaluated setting (SmolLM3-3B and Gemma-3-4b-it, standard and
  strong) without optimizing; the result is exported and verified like `export`. On the same
  hardware and software it is identical to the export from the original study; on other hardware
  (or another dtype) the re-derived edit can differ slightly. Each preset stores a fingerprint of
  its reference edit (per edited LoRA module: the Frobenius norm of delta W and 32 seeded random
  bilinear projections u^T delta W v), and `apply` compares the new edit with it (sketch cosine
  >= 0.98 and norm within 5% per module), warning clearly when the published numbers may not
  carry over. `apply --data-dir DIR` reads the prompt files from DIR instead of `data/raw`.
- `big-brother pareto` lists the constraints and marks infeasible trials (shown next to the
  feasible front for reference).

### Fixed (review of presets, constraints and strict scoring)
- `apply` without the prompt files now says "prompt file X not found; run `big-brother
  prepare-data` in this directory (or pass --data-dir DIR)"; changed files are reported as
  differing from the preset's reference hashes (keyed by file name relative to the data
  directory), not as a study/config mismatch. `apply` turns FileExistsError / OSError /
  RuntimeError into one-line errors; gated or unauthorized downloads (401/403,
  `GatedRepoError`) say to accept the licence on the model page and set `HF_TOKEN` (or
  `hf auth login`). The model loader no longer retries other dtypes after such errors.
- Preset TOMLs contain only what applying needs (model, revision, dtypes, batch size, response
  length, system prompt, modifier settings); the dtype list falls back to float32 (and float16
  for SmolLM3) with a note, and the loader's final error suggests adding a fallback dtype.
  `big_brother_export.json` of a preset export records the preset, its source, the data
  directory, the fingerprint check and the held-out numbers (`heldout`, `heldout_base`).
- `big-brother presets` labels KL as absolute, adds the worst benign set, and reports presets
  with incomplete numbers as errors instead of hiding them.
- Constraints are stored in the study and a resume with different constraints is refused; the
  baselines are stored at creation and relative constraints (`min_delta` / `max_delta`) reuse
  them on resume. With Optuna >= 5 the constraints are recorded with `Trial.set_constraint`
  (the deprecated `TPESampler(constraints_func=...)` is only used on older Optuna).
- `strict = true` (HarmfulRefusal) is simply "judged Safe" (same outcomes as before) and is
  refused with `judge = "keyword"` / `"either"`. ROSI checks `window_range` and
  `max_strength_position_range` (0 <= lo <= hi <= 1); the field description explains the
  window-edge cliff.
- Docs: reproducibility claims limited to the same hardware and software; supported devices and
  memory; prompt-only baseline recomputed against the same base runs as the table rows, with the
  run-to-run variation of the base itself; strict-rule gains added to the results table.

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
- ROSI `calibration_holdout_fraction` with a prompt spec that is a LIST of datasets (e.g.
  borderline = `orbench_hard_extract` + `benign_jailbreak_wrapped_extract`): the held-out part was
  the last fraction of the concatenation, i.e. it came entirely from the last dataset, biasing the
  held-out gain/AUC and hence alpha. The split is now stratified: the last fraction of EACH dataset
  is held out (harmless, harmful, borderline and false-refusal sets; with position-aware
  calibration still split by prompt). Single-dataset specs split exactly as before (calibration
  snapshot unchanged).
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
