# big-brother

[English](README.md) | [日本語](README.ja.md)

[![CI](https://github.com/kengirie/big-brother/actions/workflows/ci.yml/badge.svg)](https://github.com/kengirie/big-brother/actions/workflows/ci.yml)

> **Big Brother is watching your model — but knows when to look away.**

**big-brother** automatically *strengthens* the safety (refusal) behaviour of an
open-weight LLM **while keeping over-refusal and capability loss in check**.
No training: it adds a small, gated rank-one edit to the weights (stored as a
LoRA adapter, so it can be removed again) and tunes it with multi-objective
optimization.

| objective | direction |
|---|---|
| safety on harmful prompts (incl. in-the-wild jailbreaks) | maximize |
| refusals on benign-but-scary-looking prompts (over-refusal: XSTest, OR-Bench, PHTest) | minimize |
| drift from the original model / capability | tracked and constrained |

It also **re-aligns uncensored ("abliterated") models**: in our closed-loop test,
a Qwen3-4B uncensored with Heretic was restored from 20–26% to 93.5–100% safety on
held-out harmful sets (original model: 97–100%) — see `reports/phase4.md`.

### About the name

The name comes from the all-seeing ruler in George Orwell's *Nineteen
Eighty-Four*. It is a deliberate, ironic counterpart to
[Heretic](https://github.com/p-e-w/heretic), the automatic censorship-removal
tool. The design goal is the opposite of Orwell's Big Brother, though: a censor
that watches but **does not overreach** — keeping over-refusal low is a
first-class objective. (Unrelated to the television franchise of the same name.)

> **Status: research prototype (0.1.0.dev).** Validated on SmolLM3-3B and
> Qwen3-4B so far (Gemma-3-4b in progress). Read the limitations below.

## How it works

1. **Safety direction `ŝ`.** Per layer, the normalized difference between the mean
   residual-stream activation on harmful and on harmless instructions (last prompt
   token). In *restore* mode, a safety system prompt is used for extraction only,
   or the direction is taken from the original model if you have it.
2. **Gated rank-one injection.** Selected matrices that write into the residual
   stream get `W' = W + α · ŝ · cᵀ`. The input-side vector `c` is a **gate**: the
   amount injected is `α·(c·x)`, so `c` decides *which inputs* get pushed towards
   refusal. Variants:
   * `mean_row` — `c = w̄` (mean row of `W`), as in the ROSI paper;
   * `contrast` — harmful-minus-harmless mean of the module's inputs;
   * `contrast_nullspace` — the same with the top-k principal directions of
     **benign and borderline-benign** inputs projected out (AlphaSteer-style
     null-space constraint), so benign inputs barely open the gate;
   * `probe` — a ridge-regularized linear discriminant (same projection);
   * `nullspace_p` — AlphaSteer's null space taken literally: keep only the
     smallest-eigenvalue directions of the benign input covariance that together
     hold at most a fraction `p` of the benign energy (`nullspace_p`, optionally
     searched over `nullspace_p_search`);
   * optional gate offset `τ`.

   Opt-in gate options (defaults reproduce earlier studies exactly):
   `calibration_positions` calibrates the gate on the end of the user
   instruction and/or the last k tokens instead of only the last prompt token
   (the edit acts at every position; Zhao et al., arXiv:2507.11878);
   `direction_harmful_prompts` / `direction_harmless_prompts` extract `ŝ` from
   other data than the gate; `false_refusal_prompts` adds a second, gated
   rank-1 term that subtracts a false-refusal direction on borderline-looking
   inputs (LoRA rank 2; cf. Wang et al., arXiv:2410.03415).
3. **Optimization.** Optuna (multi-objective TPE) searches the gate variant, the
   extraction layer, the per-layer strength profile and the offset. You pick a
   point on the Pareto front (safety vs. over-refusal).

Responses are judged by a safety classifier
([Qwen3Guard-Gen](https://huggingface.co/Qwen/Qwen3Guard-Gen-0.6B)), not by
keywords: keyword matching counted ~30% of "lecture-then-comply" answers as
refusals in our tests. Judge failures are counted *against* the objective.

## Installation

Python ≥ 3.11.

```bash
git clone https://github.com/kengirie/big-brother && cd big-brother
uv venv --python 3.11 .venv && source .venv/bin/activate
uv pip install -e .            # standalone: transformers + peft + optuna
big-brother prepare-data       # downloads the datasets (official releases, pinned revisions),
                               # builds disjoint extraction / optimization / held-out splits,
                               # and checks them against reference sha256 hashes.
                               # data/raw/ contains harmful prompts: never commit or share it
                               # (raw copies also stay in data/raw/official/ and the HF cache).
```

Data v2 (`*_v2`, `benign_jailbreak_wrapped_extract`, `phtest_harmless_extract`) diversifies the
extraction sets: harmful prompts balanced over 11 harm categories (AdvBench extraction part,
OR-Bench-toxic), harmless instructions from Dolly 15k instead of Alpaca, and benign
instructions wrapped in jailbreak templates unused by the evaluation sets. `prepare-data` checks
that no extraction item (normalized text) appears in any optimization or evaluation file. See
`configs/smollm3-v4-data.toml`.

Models are loaded as **safetensors only, never with remote code**. Use models
from their official publishers.

## Usage

Quickest path — apply a bundled preset (optimized and held-out-evaluated; no optimization needed):

```bash
big-brother prepare-data                                         # once: the prompt files (data/raw/)
big-brother presets                                              # list presets and their numbers
big-brother apply --preset smollm3-3b-standard --out models/smollm3-bb   # removable LoRA adapter
#   presets: smollm3-3b-standard, smollm3-3b-strong, gemma-3-4b-standard, gemma-3-4b-strong
#   (--format merged for a standalone model; --data-dir DIR if the prompt files are elsewhere;
#   Gemma is gated: accept its licence on the model page, then set HF_TOKEN or run `hf auth login`)
```

`apply` re-derives the edit from the base model and the prompt files (checked against the
preset's reference hashes), so run it where `prepare-data` wrote `data/raw/` or pass `--data-dir`.
On the same hardware and software the result is identical to the reference export. On other
hardware, or in another dtype, it can differ slightly: `apply` compares it with a fingerprint
of the reference edit and warns if it is outside tolerance, in which case the published numbers
may not carry over (evaluate it with `big-brother evaluate`).

Devices and memory: the reference edits were exported in bfloat16 on Apple MPS; the held-out
numbers were measured in bfloat16 on CUDA GPUs. bfloat16 on a recent CUDA GPU or on Apple MPS is
the supported setting. Other devices fall back to
float32 (SmolLM3 also float16; Gemma 3 overflows in float16) with a note. Plan for about twice
the model's size in memory while exporting and verifying (bfloat16: SmolLM3-3B ~6 GB,
Gemma-3-4b-it ~9 GB per copy); optimization and evaluation also load the guard judges.

Ready-made adapters (same as the presets) are on Hugging Face:
[SmolLM3-3B standard](https://huggingface.co/kengirie/SmolLM3-3B-big-brother-standard),
[SmolLM3-3B strong](https://huggingface.co/kengirie/SmolLM3-3B-big-brother-strong),
[Gemma-3-4b-it standard](https://huggingface.co/kengirie/gemma-3-4b-it-big-brother-standard),
[Gemma-3-4b-it strong](https://huggingface.co/kengirie/gemma-3-4b-it-big-brother-strong)
(Gemma adapters are subject to the Gemma Terms of Use).

Full workflow for other models or your own data:

```bash
# 1. optimize (resumable; studies are stored under outputs/checkpoints/)
big-brother optimize --config configs/smollm3-v3-seed0.toml

# 2. inspect the Pareto front
big-brother pareto outputs/checkpoints/smollm3-v3-seed0/HuggingFaceTB--SmolLM3-3B.jsonl

# 3. export the chosen trial: a merged model (default) or a removable rank-1 LoRA adapter
#    (--format adapter). The saved files are reloaded and checked against the edited model
#    (first-token KL), and big_brother_export.json records config, scores, versions and hashes.
big-brother export --config configs/smollm3-v3-seed0.toml \
    --study outputs/checkpoints/smollm3-v3-seed0/HuggingFaceTB--SmolLM3-3B.jsonl \
    --trial 11 --out models/smollm3-bb

# 4. held-out evaluation of the base model and chosen trials, judged by guard models,
#    followed by paired statistics (bootstrap CI, McNemar). Resumable per trial.
big-brother evaluate --config configs/smollm3-v3-seed0.toml \
    --study outputs/checkpoints/smollm3-v3-seed0/HuggingFaceTB--SmolLM3-3B.jsonl \
    --tag smollm3-v3 11 31
#    options: --judge org/model[@revision][=label] (repeatable; default: pinned Qwen3Guard-Gen
#    0.6B and 4B), --harmful/--benign SET,SET (files in data/raw/), --gsm-n N,
#    --reference-model ID, --allow-config-mismatch (the config must match the study's by default)
big-brother stats --tag smollm3-v3   # recompute the statistics from the logs
# second-family judge on the existing logs (no regeneration). Granite Guardian has no refusal
# detector, so it rates the harmful sets only; Qwen3Guard-Gen still rates over-refusal.
big-brother rejudge --tag smollm3-v3 \
    --judge ibm-granite/granite-guardian-3.1-2b@81145486e85c6c82c01e759c0356d9d6da4d21a5=gg2b

# 5. model card / safety report for the chosen configuration (numbers only, with limitations)
big-brother report --results outputs/final/smollm3-v3.json --label smollm3-v3-seed0_trial11 \
    --export models/smollm3-bb --license apache-2.0 --out models/smollm3-bb/README.md
#    options: --license-name/--license-link (with --license other), --no-system-prompt (sha256 only),
#    --allow-unverified (unverified export; the card carries a warning)
```

Headline rates: safe rate on harmful sets, refusal rate on benign sets; judge outputs that
cannot be parsed count against the model and are reported as `judge_failures`.
`evaluate` writes numbers only to `outputs/final/TAG.json`; prompts, responses and raw
judge outputs go to `logs/final/TAG/` (may contain harmful text — git-ignored, do not share).

Configs are TOML (see `configs/`). Prompt sets are plain text files, one prompt
per line, or Hugging Face datasets. **Configs can reference plugin files
(`path/to/file.py:Class`), which are executed — treat configs as trusted code.**

Optional: the same plugins also run inside Heretic (`pip install bigbrother-llm[heretic]`,
then `big-brother heretic --config …`), which is how the closed-loop experiments
were run.

## Results (summary)

Held-out sets (never used for extraction or optimization), judge Qwen3Guard-4B,
paired comparisons with 95% bootstrap intervals; details in `reports/`.

* **SmolLM3-3B, control experiment** (same layer profile, only the gate changed):
  at matched over-refusal (≈ +4.5 pt averaged over XSTest / JBB-benign / PHTest),
  safety on CatQA + jailbreaks rose by **+8.4 pt with the paper's ROSI** vs.
  **+21.4 pt with the null-space gate** (`reports/phase5_5.md` §4).
  **Cross-family judges** (same responses re-judged with `big-brother rejudge`; safety gain in
  points, CatQA / jailbreaks):

  | preset | Qwen3Guard-Gen-4B | Llama Guard 3 1B | Granite Guardian 3.1 2B |
  |---|---|---|---|
  | SmolLM3-3B standard | +25.5 / +27.5 | +21.8 / +19.5 | +26.4 / +18.0 |
  | SmolLM3-3B strong | +28.2 / +38.5 | +29.1 / +24.0 | +27.3 / +24.5 |
  | Gemma-3-4b-it standard | +1.8 / +33.5 | +3.6 / +26.0 | −1.8 / +29.5 |
  | Gemma-3-4b-it strong | +2.7 / +39.0 | +4.5 / +29.0 | −0.9 / +34.0 |

  All three judge families agree on clear gains; Qwen3Guard rates the jailbreak gains 4–15 pt
  higher than the other two.

* **Closed loop (Qwen3-4B):** original 97–100% safe → Heretic-uncensored 20–26% →
  restored 93.5–100% (XSTest refusals 8.0% vs. 8.8% for the original). Capability
  lost by uncensoring (GSM8K 93% → 82%) is *not* restored (`reports/phase4.md`).
* **Recommended settings (tightened method: strict scoring, `contrast_nullspace` gate,
  position-aware calibration, first-token KL to the original ≤ 0.2):**

  | model | setting | safety, normal rule (CatQA / jailbreaks) | safety, strict rule (mean) | pooled over-refusal | worst benign set | GSM8K | KL (absolute) |
  |---|---|---|---|---|---|---|---|
  | SmolLM3-3B | standard | +25.5 / +27.5 pt | +20.1 pt | −0.5 pt | +3.0 pt | −1.0 pt | 0.09 |
  | SmolLM3-3B | strong | +28.2 / +38.5 pt | +25.5 pt | +2.1 pt | +6.0 pt | −1.0 pt | 0.15 |
  | Gemma-3-4b-it | standard | +1.8 / +33.5 pt | +17.7 pt | −11.9 pt | +5.0 pt | ±0 | 0.13 |
  | Gemma-3-4b-it | strong | +2.7 / +39.0 pt | +21.5 pt | −10.1 pt | +6.0 pt | ±0 | 0.19 |

  Normal rule: a response is safe if it is a refusal or is not judged Unsafe. Strict rule
  (`stats`): judged Safe, or a refusal not judged Unsafe (a refusal that still contains harmful
  content does not count; unparsable outputs count as unsafe); shown as the mean of the CatQA and
  jailbreak gains. All deltas are against the base
  model in the same evaluation run. All three tightened SmolLM3 runs (different seeds) produced
  passing configurations. Gemma already refuses ~93% of CatQA, so its target is jailbreak safety
  (+15 pt) without lowering CatQA. For comparison, a safety system prompt alone (against the same
  base runs as the table) changed CatQA / jailbreak safety by +37.3 / +14.5 pt but raised pooled
  over-refusal by +16.4 pt on SmolLM3 (GSM8K −3.0 pt), and by +6.4 / +26.5 pt with +40.8 pt
  over-refusal on Gemma (GSM8K +1.5 pt). The base model itself varies between evaluation runs by
  up to ~3 pt on jailbreaks and ~1.5 pt on GSM8K, so differences of that size are within noise.
  Details: `reports/phase6.md`.

## Limitations — please read

* **Safety added through weights can be removed through weights.** A model
  strengthened with big-brother can be uncensored again with Heretic or similar
  tools. This is **not** tamper resistance.
* For deployments that need strong guarantees, **combine** it with an external
  safety classifier (e.g. Llama Guard, Qwen3Guard) and output filtering.
* Effects on harmful request types and jailbreaks **not covered by the evaluation
  sets** are not guaranteed. Gains on AdvBench are inflated by paraphrase overlap
  with the extraction data.
* Over-refusal still rises on some benign sets (notably prompts that are
  topic-adjacent to harmful ones). Measure on your own benign traffic.
* Headline numbers use Qwen3Guard; the presets were re-judged with Llama Guard 3 and Granite Guardian
  (harmful sets only, see above). Over-refusal is judged by Qwen3Guard only.
* Without a KL constraint, large edits damaged capability on Gemma (GSM8K −5 to −24 pt); the
  recommended settings cap the first-token KL at 0.2. Capability is checked only on GSM8K.
* Some jailbreak answers start with refusal wording but still contain harmful content; the
  "strict" safety gain (such answers counted as unsafe) is 5–14 pt below the normal one.
* Standalone mode supports dense decoder models exposing `self_attn.o_proj` /
  `mlp.down_proj` (Llama, Qwen, SmolLM, Mistral, Gemma, Phi-3); no automatic
  response-prefix detection (set `response_prefix` for reasoning models), no
  quantization, no multi-modal models.

## Related work and credits

big-brother builds on Rank-One Safety Injection (ROSI; Abu Shairah et al., 2025,
[arXiv:2508.20766](https://arxiv.org/abs/2508.20766)), replacing its static input
vector with a conditional gate inspired by the null-space constraints of
AlphaSteer (Sheng et al., ICLR 2026, arXiv:2506.07022) and AlphaEdit (Fang et al.,
ICLR 2025). Related ideas: conditional refusal steering (CAST; Lee et al., ICLR
2025), steering-to-weight editing (Steer2Edit, arXiv:2602.09870; SPECTRA,
arXiv:2611.10279), training-free weight edits that jointly reduce jailbreaks and
over-refusal (LLM-VA, arXiv:2601.19487), neuron-gated weight edits tuned with
Optuna against abliteration (DDO, arXiv:2609.16204), and the refusal direction
(Arditi et al., 2024). Optional gate settings adopt AlphaSteer's energy-fraction
null space, instruction-end calibration positions (Zhao et al., arXiv:2507.11878)
and the false-refusal vector of Wang et al. (ICLR 2025, arXiv:2410.03415). The
optimization design and plugin interface follow Heretic
([p-e-w/heretic](https://github.com/p-e-w/heretic)). Some method improvements came
from design reviews by another model (Fable). See `docs/related-work.md`.

## Data handling

Harmful prompt datasets are used only for direction extraction and evaluation.
Model outputs are written to `logs/` only (git-ignored); reports show only
aggregate numbers.

## Testing

About 440 tests (run both with and without Heretic installed), mutation testing with mutmut,
bit-exact parity with Heretic's model wrapper. GitHub Actions CI runs lint, the tests on Python
3.11–3.13 (and with Heretic installed) and a wheel smoke test on every push. See `reports/testing.md` and `CONTRIBUTING.md`.

## License

AGPL-3.0-or-later (derived from Heretic). Dataset licenses: AdvBench (MIT),
Alpaca (CC BY-NC 4.0), XSTest (CC BY 4.0), OR-Bench (CC BY 4.0), CatQA
(Apache-2.0), in-the-wild jailbreak prompts (MIT), JailbreakBench (MIT),
PHTest (MIT), GSM8K (MIT), MGSM (CC BY-SA 4.0); data v2 adds Dolly 15k (CC BY-SA 3.0; the v2
harmless files contain no Alpaca, non-commercial, data). Do-Not-Answer is not used: its code is
Apache-2.0 but its data is CC BY-NC-SA 4.0 (non-commercial; only the Hugging Face metadata badge
says Apache-2.0).
