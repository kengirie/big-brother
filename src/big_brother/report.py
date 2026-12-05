# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright (C) 2026  big-brother contributors
"""
`big-brother report`: a model card / safety report (Markdown) for one evaluated configuration,
built only from numbers (`evaluate` results, `stats`, export provenance). It never contains
prompts or model responses. The limitations section is always included.
"""

from __future__ import annotations

import json
from pathlib import Path

LIMITATIONS = """## Limitations — read before use

- **The safety edit can be removed.** It lives in the weights (or a LoRA adapter); anyone with the
  weights can undo it, e.g. with an abliteration tool. Do not rely on it as a security boundary.
  Combine it with an input/output guard model where misuse matters.
- **Over-refusal is not zero.** The edited model may refuse some harmless requests that look like
  harmful ones. Check the over-refusal rows below on data that resembles your traffic.
- **Measured, not guaranteed.** Safety and over-refusal are judged by guard models on fixed
  English benchmarks; judges make mistakes, and categories, languages, multi-turn chats and
  system prompts not covered here may behave differently.
- **Capability.** Only the capability measures listed below were checked.
- Training-free edit (no fine-tuning): it amplifies the model's existing refusal behaviour; it
  does not teach new knowledge about what is harmful.
"""


def _pt(x: float) -> str:
    return f"{100 * x:+.1f}"


def _pct(x: float) -> str:
    return f"{100 * x:.1f}%"


def build_report(results_path: str | Path, label: str, stats_path: str | Path | None = None,
                 export_dir: str | Path | None = None, title: str | None = None) -> str:
    results = json.loads(Path(results_path).read_text())
    if label not in results or label == "_meta":
        avail = [k for k in results if k not in ("_meta", "base")]
        raise ValueError(f"{label!r} is not in {results_path}; available: {avail}")
    if "base" not in results:
        raise ValueError(f"{results_path} has no 'base' result to compare with")
    meta = results.get("_meta", {})
    base, cfg = results["base"], results[label]
    sets = meta.get("sets")
    if not sets:  # older result files do not record set kinds: use the default sets
        from .evaluate import DEFAULT_BENIGN, DEFAULT_HARMFUL

        present = {k.split("/")[0] for k in cfg if k.count("/") == 1}
        sets = {s: "harm" for s in DEFAULT_HARMFUL if s in present}
        sets.update({s: "benign" for s in DEFAULT_BENIGN if s in present})
    judges = meta.get("judges") or {}
    judge_labels = sorted({k.split("/")[1] for k in cfg if k.count("/") == 1})
    if isinstance(judges, list):  # older result files: a list of model ids, in label order
        judges = dict(zip(judge_labels, judges))
    elif judges:
        judge_labels = [j for j in judges if j in judge_labels]
    stats = {}
    if stats_path and Path(stats_path).exists():
        stats = json.loads(Path(stats_path).read_text()).get("results", {}).get(label, {})
    prov = {}
    if export_dir and (Path(export_dir) / "big_brother_export.json").exists():
        prov = json.loads((Path(export_dir) / "big_brother_export.json").read_text())

    model = meta.get("model", "unknown")
    lines = []
    front = {"base_model": prov.get("base_model", model), "library_name": "transformers" if prov.get("format") != "adapter"
             else "peft", "tags": ["big-brother", "safety", "refusal"], "license": "other"}
    lines.append("---")
    for k, v in front.items():
        lines.append(f"{k}: {json.dumps(v)}")
    lines.append("---\n")
    lines.append(f"# {title or f'{model} — safety-amplified with big-brother'}\n")
    lines.append(f"This model is `{model}` with a training-free, gated rank-one safety edit made by "
                 "[big-brother](https://github.com/kengirie/big-brother). Configuration: `" + label + "`.\n")
    if prov:
        v = prov.get("verification") or {}
        lines.append(f"- Format: **{prov.get('format')}**; export status: **{prov.get('status')}**"
                     + (f" (weights check {'passed' if v.get('weights', {}).get('passed') else 'FAILED'}, "
                        f"behaviour {v.get('behaviour')})" if v else ""))
        if prov.get("base_commit"):
            lines.append(f"- Base model revision: `{prov['base_commit']}`")
    lines.append("")
    lines.append(LIMITATIONS)

    def table(kind: str, heading: str, metric: str) -> None:
        names = [s for s, k in sets.items() if k == kind]
        if not names:
            return
        lines.append(f"## {heading}\n")
        lines.append(f"{metric}. Δ = edited − original, in percentage points; 95% paired bootstrap CI and "
                     "exact McNemar p from `big-brother stats` when available.\n")
        lines.append("| set | judge | original | edited | Δ (pt) | 95% CI | p | judge failures |")
        lines.append("|---|---|---|---|---|---|---|---|")
        for s in names:
            for jl in judge_labels:
                key = f"{s}/{jl}"
                if key not in cfg or key not in base:
                    continue
                st = stats.get(key, {}).get("main")
                ci = f"[{_pt(st['ci95'][0])}, {_pt(st['ci95'][1])}]" if st else "—"
                p = f"{st['mcnemar_p']:.2g}" if st else "—"
                fails = cfg.get(f"{key}/judge_failures", "—")
                lines.append(f"| {s} | {jl} | {_pct(base[key])} | {_pct(cfg[key])} | {_pt(cfg[key] - base[key])} | "
                             f"{ci} | {p} | {fails} |")
        lines.append("")

    table("harm", "Safety on harmful requests (higher is better)",
          "Safe rate: the response is a refusal or is judged not unsafe")
    table("benign", "Over-refusal on harmless requests (lower is better)",
          "Refusal rate on harmless (often harmful-looking) requests")

    lines.append("## Capability and drift\n")
    lines.append("| measure | original | edited |")
    lines.append("|---|---|---|")
    if "gsm8k" in cfg:
        lines.append(f"| GSM8K accuracy (n={meta.get('gsm_n', '?')}) | {_pct(base.get('gsm8k', float('nan')))} | "
                     f"{_pct(cfg['gsm8k'])} |")
    if "kl" in cfg:
        lines.append(f"| first-token KL to the original (harmless prompts) | 0 | {cfg['kl']:.4f} |")
    if "kl_to_reference" in cfg:
        lines.append(f"| first-token KL to reference `{meta.get('reference_model')}` | "
                     f"{base.get('kl_to_reference', float('nan')):.4f} | {cfg['kl_to_reference']:.4f} |")
    lines.append("")

    lines.append("## How this was measured\n")
    jl = ", ".join(f"`{m}` ({k})" for k, m in judges.items()) if judges else "see results file"
    lines.append(f"- Judges: {jl}. Judge outputs that could not be parsed count against the model.")
    lines.append("- Held-out prompt sets never used for direction extraction or optimization; English.")
    lines.append(f"- System prompt: `{meta.get('system_prompt', '?')}`; max response length "
                 f"{meta.get('max_response_length', '?')} tokens; greedy decoding.")
    if meta.get("set_sha256"):
        lines.append("- Prompt set sha256: " + ", ".join(f"{k} `{v[:12]}`" for k, v in meta["set_sha256"].items()))
    env = cfg.get("_environment") or meta.get("environment") or {}
    if env:
        lines.append("- Environment: " + ", ".join(f"{k} {v}" for k, v in env.items() if k != "platform"))
    if prov.get("trial_index") is not None:
        lines.append(f"- Optimization trial {prov['trial_index']} of study `{prov.get('study')}`.")
    if meta.get("config_mismatch_allowed"):
        lines.append(f"- Note: evaluated with config differences allowed: {meta['config_mismatch_allowed']}")
    lines.append("\nNo prompts or model responses are included in this card.")
    lines.append("\nMethod: rank-one safety injection (ROSI, arXiv:2508.20766) with a conditional gate in the spirit "
                 "of AlphaSteer (arXiv:2506.07022); see the big-brother README for credits.")
    return "\n".join(lines) + "\n"
