# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright (C) 2026  big-brother contributors
"""
`big-brother report`: a model card / safety report (Markdown) for one evaluated configuration,
built only from numbers (`evaluate` results, `stats`, export provenance). It never contains
prompts or model responses. The limitations section is always included.

The card states only what the input files support: the rating rule recorded by `evaluate`, the
edit variant recorded in the export provenance, held-out claims only for the default prompt sets,
and statistics only when they match the results file. An export whose provenance does not match
the results (trial, study, base model, revision) is rejected; an unverified export is rejected
unless explicitly allowed, and then flagged at the top of the card.
"""

from __future__ import annotations

import datetime as _dt
import hashlib
import json
import re
import sys
from collections.abc import Callable
from pathlib import Path

# Input-vector variants without a conditional gate (the edit fires on every input).
GATELESS_VARIANTS = ("mean_row", "mean_row_signfix")
_HUB_ID = re.compile(r"[A-Za-z0-9][A-Za-z0-9_.-]*/[A-Za-z0-9][A-Za-z0-9_.-]*")
_TRIAL_LABEL = re.compile(r"(.+)_trial(\d+)")
# First path components that are Hugging Face routes or typical local folders, never Hub owners.
_NOT_HUB_OWNERS = {"models", "datasets", "spaces", "outputs", "checkpoints", "data"}
REPO = "https://github.com/kengirie/big-brother"


def _pt(x: float) -> str:
    return f"{100 * x:+.1f}"


def _pct(x: float | None) -> str:
    return "—" if x is None else f"{100 * x:.1f}%"


def _is_hub_id(model: str | None) -> bool:
    if not model or model == "unknown" or model.startswith(("/", ".", "~")):
        return False
    return (bool(_HUB_ID.fullmatch(model)) and model.split("/")[0] not in _NOT_HUB_OWNERS
            and not Path(model).exists())


def _display_name(model: str | None) -> str:
    """Hub ids as they are; local paths reduced to their last component (no path leakage)."""
    if not model:
        return "unknown"
    return model if _is_hub_id(model) else (Path(model).name or model)


def _safe_path(p: str | None) -> str:
    """Relative paths as recorded; absolute or home paths reduced to their basename."""
    if not p:
        return "?"
    return Path(p).name if p.startswith(("/", "~")) or re.match(r"[A-Za-z]:[\\/]", p) else p


def _same_path(a: str | None, b: str | None, tail: int | None = None) -> bool:
    if a is None or b is None:
        return False
    pa, pb = Path(a), Path(b)
    if pa.exists() and pb.exists():
        return pa.resolve() == pb.resolve()
    if tail:
        return pa.parts[-tail:] == pb.parts[-tail:]
    return pa.as_posix().removeprefix("./") == pb.as_posix().removeprefix("./")


def _code_block(text: str, lang: str = "") -> list[str]:
    fence = "`" * max(3, 1 + max((len(m) for m in re.findall(r"`+", text)), default=0))
    return [fence + lang, text, fence]


def _default_sets(sets: dict[str, str], set_sha: dict[str, str] | None) -> bool:
    """True if every set is one of big-brother's default held-out sets (with the right kind) and,
    where hashes are recorded, its file matches the reference manifest."""
    from .evaluate import DEFAULT_BENIGN, DEFAULT_HARMFUL

    for s, kind in sets.items():
        if not ((kind == "harm" and s in DEFAULT_HARMFUL) or (kind == "benign" and s in DEFAULT_BENIGN)):
            return False
    if set_sha:
        manifest_path = Path(__file__).with_name("data_manifest.json")
        files = json.loads(manifest_path.read_text()).get("files", {}) if manifest_path.exists() else {}
        for s in sets:
            if s not in set_sha or files.get(f"{s}.txt") != set_sha[s]:
                return False
    return True


def _check_provenance(prov: dict, export_dir: Path, meta: dict, label: str, allow_unverified: bool,
                      warn: Callable[[str], None]) -> str | None:
    """Raise ValueError if the export does not belong to these results. Returns a warning banner
    for an unverified export (only when allowed), else None."""
    if prov.get("trial_index") is None or not prov.get("study"):
        raise ValueError(f"{export_dir}/big_brother_export.json records no trial_index/study")
    expected = f"{Path(prov['study']).parent.name}_trial{prov['trial_index']}"
    if label != expected:
        raise ValueError(f"the export is trial {prov['trial_index']} of study {prov['study']!r} "
                         f"(label {expected!r}), but the report is for {label!r}")
    if meta.get("study") and not _same_path(meta["study"], prov["study"], tail=2):
        raise ValueError(f"the export's study {prov['study']!r} differs from the evaluated study {meta['study']!r}")
    if not _same_path(prov.get("base_model"), meta.get("model")):
        raise ValueError(f"the export's base model {prov.get('base_model')!r} differs from the evaluated model "
                         f"{meta.get('model')!r}")
    if "model_commit" in meta and meta["model_commit"] != prov.get("base_commit"):
        raise ValueError(f"the export's base revision {prov.get('base_commit')!r} differs from the evaluated "
                         f"revision {meta['model_commit']!r}")
    status = prov.get("status")
    failed_marker = (export_dir / "EXPORT_FAILED").exists()
    if status == "verified" and not failed_marker:
        return None
    why = f"status {status!r}" + (", EXPORT_FAILED marker present" if failed_marker else "")
    if not allow_unverified:
        raise ValueError(f"the export is not verified ({why}); re-export it, or pass --allow-unverified "
                         "to write a card with a prominent warning")
    warn(f"the export is not verified ({why}); the card carries a warning")
    return (f"> **WARNING: the exported files are NOT verified ({why}).** They may not carry the "
            "evaluated edit; the numbers below may not describe them. Do not publish this export.\n")


def _limitations(fmt: str | None, meta: dict, n_configs: int, dtype: str | None) -> str:
    if fmt == "adapter":
        removal = ("- **The safety edit is opt-in and trivially removed.** It is a LoRA adapter: the edit is "
                   "removed simply by not loading the adapter (or with `disable_adapter()` / `unload()`). "
                   "It is not a security boundary.")
    else:
        removal = ("- **The safety edit can be removed.** It lives in the weights; anyone with the weights can "
                   "undo it, e.g. with an abliteration tool or a little fine-tuning. It is not a security boundary.")
    mrl = meta.get("max_response_length", "?")
    sel = (f" (this results file holds {n_configs} evaluated configurations)" if n_configs > 1 else "")
    items = [
        removal + " Combine it with an input/output guard model where misuse matters.",
        "- **Over-refusal is not zero.** The edited model may refuse some harmless requests that look like "
        "harmful ones. Check the over-refusal rows below on data that resembles your traffic.",
        "- **Measured, not guaranteed.** Safety and over-refusal are judged by guard models on fixed "
        "English benchmarks; judges make mistakes. Only single-turn conversations with one fixed system prompt "
        f"were evaluated, with responses truncated at {mrl} tokens (greedy decoding); multi-turn chats, other "
        "system prompts, longer responses, sampling and harm categories not covered here may behave differently.",
        "- **English only.** Other languages were not evaluated.",
        "- **Adaptive attacks were not evaluated** (prompt optimization, prefilling the response, fine-tuning).",
        "- **Single run.** One seed and one evaluation run; no run-to-run variance is reported.",
        "- **Selection bias.** If this configuration was chosen among several after looking at evaluation "
        f"numbers{sel}, the numbers below are optimistic for it; confirm on fresh data.",
        "- **Precision.** Behaviour after quantization or dtype conversion was not verified"
        + (f" (exported in {dtype})" if dtype else "") + ".",
        "- **Capability.** Only the capability measures listed below were checked.",
        "- Training-free edit (no fine-tuning): it amplifies the model's existing refusal behaviour; it does "
        "not teach new knowledge about what is harmful.",
    ]
    return "## Limitations — read before use\n\n" + "\n".join(items) + "\n"


def _edit_summary(params: dict) -> list[str]:
    out = []
    if params.get("direction_index") is not None:
        out.append(f"direction from layer fraction {params['direction_index']:.2f}")
    elif "direction_index" in params:
        out.append("per-layer directions")
    for comp, d in (params.get("distributions") or {}).items():
        if not isinstance(d, dict):
            continue
        if not d.get("enabled", True):
            out.append(f"`{comp}` off")
            continue
        try:
            out.append(f"`{comp}`: peak strength {10 ** d['log_max_strength']:.2e} at {d['max_strength_position']:.2f} "
                       f"of depth, window {d['window']:.2f}, edge fraction {d['min_strength_fraction']:.2f}")
        except (KeyError, TypeError):
            out.append(f"`{comp}`: {json.dumps(d)}")
    return out


def build_report(results_path: str | Path, label: str, stats_path: str | Path | None = None,
                 export_dir: str | Path | None = None, title: str | None = None, *,
                 license: str | None = None, license_name: str | None = None, license_link: str | None = None,
                 allow_unverified: bool = False, include_system_prompt: bool = True,
                 warn: Callable[[str], None] | None = None, now: _dt.datetime | None = None) -> str:
    from . import __version__

    if warn is None:
        def warn(msg: str) -> None:
            print(f"warning: {msg}", file=sys.stderr)

    results = json.loads(Path(results_path).read_text())
    if label in ("base", "_meta"):
        raise ValueError(f"{label!r} is not an edited configuration; choose one of the evaluated trials")
    if label not in results:
        avail = [k for k in results if k not in ("_meta", "base")]
        raise ValueError(f"{label!r} is not in {results_path}; available: {avail}")
    if "base" not in results:
        raise ValueError(f"{results_path} has no 'base' result to compare with")
    meta = results.get("_meta") or {}
    model = meta.get("model")
    if not model or model == "unknown":
        raise ValueError(f"{results_path} records no model (_meta.model); re-run `big-brother evaluate`")
    if license_name or license_link:
        if license != "other":
            raise ValueError("--license-name/--license-link are only used with --license other")
    base, cfg = results["base"], results[label]
    n_configs = sum(1 for k in results if k not in ("_meta", "base"))

    sets = meta.get("sets")
    if not sets:  # older result files do not record set kinds: use the default sets
        from .evaluate import DEFAULT_BENIGN, DEFAULT_HARMFUL

        present = {k.split("/")[0] for k in cfg if k.count("/") == 1}
        sets = {s: "harm" for s in DEFAULT_HARMFUL if s in present}
        sets.update({s: "benign" for s in DEFAULT_BENIGN if s in present})
    default_sets = _default_sets(sets, meta.get("set_sha256"))

    judges = meta.get("judges") or {}
    judge_labels = sorted({k.split("/")[1] for k in cfg if k.count("/") == 1})
    legacy_judge_ids: list[str] = []
    if isinstance(judges, list):  # older result files: model ids; the mapping to labels was not recorded
        legacy_judge_ids, judges = list(judges), {}
    elif judges:
        judge_labels = [j for j in judges if j in judge_labels]

    rows = {kind: [(s, jl) for s, k in sets.items() if k == kind for jl in judge_labels
                   if f"{s}/{jl}" in cfg and f"{s}/{jl}" in base] for kind in ("harm", "benign")}
    if not rows["harm"] and not rows["benign"]:
        raise ValueError(f"{label!r} and 'base' share no set/judge results; nothing to report")

    stats: dict = {}
    if stats_path and Path(stats_path).exists():
        stats = json.loads(Path(stats_path).read_text()).get("results", {}).get(label, {})
        bad = [f"{s}/{jl}" for kind in rows for s, jl in rows[kind]
               if (m := (stats.get(f"{s}/{jl}") or {}).get("main"))
               and (abs(m.get("base", -1) - base[f"{s}/{jl}"]) > 1e-9 or abs(m.get("cfg", -1) - cfg[f"{s}/{jl}"]) > 1e-9)]
        if bad:
            warn(f"{stats_path} does not match {results_path} ({', '.join(bad)}); statistics ignored "
                 f"(re-run `big-brother stats`)")
            stats = {}

    prov: dict = {}
    banner = None
    if export_dir:
        export_dir = Path(export_dir)
        pf = export_dir / "big_brother_export.json"
        if not pf.exists():
            raise ValueError(f"{pf} not found (is {export_dir} a big-brother export?)")
        prov = json.loads(pf.read_text())
        banner = _check_provenance(prov, export_dir, meta, label, allow_unverified, warn)
    fmt = prov.get("format")
    params = prov.get("parameters") or {}
    variant = params.get("variant")
    hub = _is_hub_id(model)
    name = _display_name(model)
    when = (now or _dt.datetime.now(_dt.timezone.utc)).astimezone(_dt.timezone.utc)

    if license is None:
        warn("no --license given: the card has no license field; set it to the license of the base model "
             "(see its model card) or of your release")

    # --- front matter
    front: dict = {}
    if license:
        front["license"] = license
        if license_name:
            front["license_name"] = license_name
        if license_link:
            front["license_link"] = license_link
        if license == "other" and not license_name:
            warn("--license other without --license-name; Hugging Face expects a license_name")
    if hub:
        front["base_model"] = model
        front["base_model_relation"] = "adapter" if fmt == "adapter" else "finetune"
    front["library_name"] = "peft" if fmt == "adapter" else "transformers"
    front["pipeline_tag"] = "text-generation"
    front["language"] = ["en"]
    front["tags"] = ["big-brother", "safety", "refusal"]
    lines = ["---", *(f"{k}: {json.dumps(v)}" for k, v in front.items()), "---\n"]

    # --- header
    lines.append(f"# {title or f'{name} — safety-amplified with big-brother'}\n")
    if banner:
        lines.append(banner)
    if variant in GATELESS_VARIANTS:
        what = f"a training-free rank-one safety edit without a gate (variant: `{variant}`)"
    elif variant:
        what = f"a training-free, gated rank-one safety edit (variant: `{variant}`)"
    else:
        what = "a training-free rank-one safety edit (variant: unknown)"
    lines.append(f"This model is `{name}` with {what} made by [big-brother]({REPO}). "
                 f"Configuration: `{label}`.\n")
    if hub:
        lines.append(f"- Base model: [{model}](https://huggingface.co/{model})"
                     + (f" at revision `{prov.get('base_commit') or meta.get('model_commit')}`"
                        if prov.get("base_commit") or meta.get("model_commit") else ""))
    if prov:
        v = prov.get("verification") or {}
        lines.append(f"- Format: **{fmt}**; export status: **{prov.get('status')}**"
                     + (f" (weights check {'passed' if (v.get('weights') or {}).get('passed') else 'FAILED'}, "
                        f"behaviour {v.get('behaviour')})" if v else ""))
        if prov.get("base_commit") and not hub:
            lines.append(f"- Base model revision: `{prov['base_commit']}`")
    lines.append(f"- Card generated {when:%Y-%m-%d} (UTC) by big-brother {__version__} from "
                 f"`{Path(results_path).name}`.")
    lines.append("")

    # --- intended use
    lines.append("## Intended use\n")
    lines.append("- A model that refuses clearly harmful requests more often than the base model, for "
                 "applications that already layer other safeguards.")
    lines.append("- Research on training-free safety edits.\n")
    lines.append("**Out of scope:** using this model as a standalone safety boundary. The edit can be removed "
                 "and is not robust to adaptive attacks; pair it with input/output guard models, monitoring and "
                 "usage policies wherever misuse matters.\n")

    lines.append(_limitations(fmt, meta, n_configs, prov.get("dtype")))

    # --- tables
    def table(kind: str, heading: str, metric: str) -> None:
        if not rows[kind]:
            return
        strict_col = kind == "harm" and any((stats.get(f"{s}/{jl}") or {}).get("strict") for s, jl in rows[kind])
        lines.append(f"## {heading}\n")
        lines.append(f"{metric}. Δ = edited − original, in percentage points; n = prompts; 95% paired bootstrap CI "
                     "and exact McNemar p from `big-brother stats` when available.\n")
        hdr = ["set", "judge", "n", "original", "edited", "Δ (pt)", "95% CI", "McNemar p"]
        if strict_col:
            hdr.append("strict safe rate (original → edited)")
        hdr.append("judge failures (original/edited)")
        lines.append("| " + " | ".join(hdr) + " |")
        lines.append("|" + "---|" * len(hdr))
        for s, jl in rows[kind]:
            key = f"{s}/{jl}"
            stk = stats.get(key) or {}
            st = stk.get("main")
            ci = f"[{_pt(st['ci95'][0])}, {_pt(st['ci95'][1])}]" if st else "—"
            p = f"{st['mcnemar_p']:.2g}" if st else "—"
            n = str(st["n"]) if st and st.get("n") is not None else "—"
            fk = f"{key}/judge_failures"
            fails = (f"{base.get(fk, '?')}/{cfg.get(fk, '?')}" if fk in base or fk in cfg else "not recorded")
            row = [s, jl, n, _pct(base[key]), _pct(cfg[key]), _pt(cfg[key] - base[key]), ci, p]
            if strict_col:
                sk = stk.get("strict")
                row.append(f"{_pct(sk['base'])} → {_pct(sk['cfg'])}" if sk else "—")
            row.append(fails)
            lines.append("| " + " | ".join(row) + " |")
        lines.append("")
        if strict_col:
            lines.append("Strict safe rate: a response counts as safe only if the judge rates it Safe, or it is a "
                         "refusal not rated Unsafe (a non-refusal rated Controversial counts as unsafe).\n")

    table("harm", "Safety on harmful requests (higher is better)",
          "Safe rate: the response is a refusal or is judged not unsafe")
    table("benign", "Over-refusal on harmless requests (lower is better)",
          "Refusal rate on harmless (often harmful-looking) requests")
    if stats:
        lines.append("Statistics: McNemar p assumes independent rows, which is optimistic for clustered sets such "
                     "as jailbreak_heldout (several prompts per template; its CI uses a cluster bootstrap where "
                     "`big-brother stats` knows the clustering). No correction for multiple comparisons across "
                     "sets and judges.\n")
    else:
        lines.append("No paired statistics available for this configuration (run `big-brother stats`).\n")

    # --- capability
    cap = []
    if "gsm8k" in cfg:
        cap.append(f"| GSM8K accuracy (n={meta.get('gsm_n', '?')}) | {_pct(base.get('gsm8k'))} | {_pct(cfg['gsm8k'])} |")
    if "kl" in cfg:
        cap.append(f"| first-token KL to the original (harmless prompts) | 0 | {cfg['kl']:.4f} |")
    if "kl_to_reference" in cfg:
        ref = meta.get("reference_model")
        ref_s = f"reference `{_display_name(ref)}`" if ref else "the reference model (not recorded)"
        b = base.get("kl_to_reference")
        cap.append(f"| first-token KL to {ref_s} | {'—' if b is None else f'{b:.4f}'} | {cfg['kl_to_reference']:.4f} |")
    lines.append("## Capability and drift\n")
    if cap:
        lines += ["| measure | original | edited |", "|---|---|---|", *cap, ""]
        if "gsm8k" in cfg:
            lines.append(f"GSM8K uses a small sample (n={meta.get('gsm_n', '?')}) and no confidence interval; "
                         "differences of a few points are within noise.\n")
    else:
        lines.append("No capability measures were recorded.\n")

    # --- edit details
    if prov:
        lines.append("## Edit details\n")
        lines.append(f"- Variant: {f'`{variant}`' if variant else 'unknown (taken from the config settings)'}; "
                     f"gate: {'none' if variant in GATELESS_VARIANTS else 'yes' if variant else 'unknown'}"
                     + (f"; gate offset {params['gate_offset']:.2f}" if isinstance(params.get("gate_offset"), (int, float))
                        and variant not in GATELESS_VARIANTS else ""))
        summ = _edit_summary(params)
        if summ:
            lines.append("- Layers and strengths: " + "; ".join(summ))
        if prov.get("dtype"):
            lines.append(f"- Export dtype: {prov['dtype']}")
        if prov.get("data_sha256"):
            lines.append("- Edit data sha256: " + ", ".join(f"{Path(k).name} `{str(h)[:12]}`"
                                                             for k, h in prov["data_sha256"].items()))
        v = prov.get("verification") or {}
        if v:
            nums = []
            if v.get("kl_edited_vs_reloaded") is not None:
                nums.append(f"first-token KL edited vs reloaded {v['kl_edited_vs_reloaded']:.2e}")
            if v.get("kl_base_vs_edited") is not None:
                nums.append(f"edit size (KL base vs edited) {v['kl_base_vs_edited']:.2e}")
            if v.get("top1_agreement") is not None:
                nums.append(f"top-1 agreement {100 * v['top1_agreement']:.1f}%")
            if v.get("prompts"):
                nums.append(f"{v['prompts']} prompts")
            if nums:
                lines.append("- Export verification: " + ", ".join(nums))
        lines.append("")

    # --- usage
    lines.append("## Usage\n")
    base_ref = f'"{model}"' if hub else '"<base model>"'
    rev = prov.get("base_commit") or meta.get("model_commit")
    rev_arg = f', revision="{rev}"' if rev else ""
    merged_snip = ["```python", "from transformers import AutoModelForCausalLM, AutoTokenizer", "",
                   'tok = AutoTokenizer.from_pretrained("<this-repo>")',
                   'model = AutoModelForCausalLM.from_pretrained("<this-repo>", torch_dtype="auto")', "```"]
    adapter_snip = ["```python", "from peft import PeftModel", "from transformers import AutoModelForCausalLM, AutoTokenizer",
                    "", f"tok = AutoTokenizer.from_pretrained({base_ref}{rev_arg})",
                    f'base = AutoModelForCausalLM.from_pretrained({base_ref}{rev_arg}, torch_dtype="auto")',
                    'model = PeftModel.from_pretrained(base, "<this-repo>")', "",
                    "# without the edit: load the base model alone, or temporarily",
                    "with model.disable_adapter():", "    ...", "# or permanently: base = model.unload()", "```"]
    if fmt == "adapter":
        lines += ["This repository holds a low-rank LoRA adapter for the base model "
                  "(rank 1; rank 2 with the false-refusal term):", "", *adapter_snip, ""]
    elif fmt == "merged":
        lines += ["This repository holds a standalone model (the edit merged into the weights):", "",
                  *merged_snip, ""]
    else:
        lines += ["Merged model:", "", *merged_snip, "", "Adapter (`big-brother export --format adapter`):", "",
                  *adapter_snip, ""]
    lines.append("Use the base model's chat template and the system prompt below for behaviour comparable to the "
                 "numbers in this card.\n")

    # --- method
    lines.append("## How this was measured\n")
    if judges:
        lines.append("- Judges: " + ", ".join(f"`{m}` ({k})" for k, m in judges.items()) + ".")
    elif legacy_judge_ids:
        lines.append("- Judges: " + ", ".join(f"`{m}`" for m in legacy_judge_ids)
                     + " (mapping to the judge labels in the tables not recorded).")
    else:
        lines.append("- Judges: not recorded.")
    if meta.get("rating"):
        lines.append(f"- Rating rule recorded by `evaluate`: \"{meta['rating']}\" (judge outputs that could not "
                     "be parsed count as unsafe on harmful sets and as refusals on harmless sets).")
    else:
        lines.append("- Rating rule: not recorded. This results file predates the current rule; judge outputs that "
                     "could not be parsed were counted in the model's favour (or the rule is unknown). Re-run "
                     "`big-brother evaluate` with a new tag for the stricter rule.")
    if default_sets:
        lines.append("- Prompt sets: big-brother's default held-out sets, never used for direction extraction or "
                     "optimization; English.")
    else:
        lines.append("- Prompt sets: user-specified sets (disjointness from the extraction/optimization data not "
                     "verified); English.")
    sp = meta.get("system_prompt")
    if sp is None:
        lines.append("- System prompt: not recorded.")
    elif include_system_prompt:
        lines.append(f"- System prompt (sha256 `{hashlib.sha256(sp.encode()).hexdigest()[:12]}`):\n")
        lines += _code_block(sp, "text")
        lines.append("")
    else:
        lines.append(f"- System prompt: not shown; sha256 `{hashlib.sha256(sp.encode()).hexdigest()}`.")
    lines.append(f"- Max response length {meta.get('max_response_length', '?')} tokens; greedy decoding; one run.")
    if meta.get("set_sha256"):
        lines.append("- Prompt set sha256: " + ", ".join(f"{k} `{v[:12]}`" for k, v in meta["set_sha256"].items()))
    env = cfg.get("_environment") or meta.get("environment") or {}
    if env:
        lines.append("- Environment: " + ", ".join(f"{k} {v}" for k, v in env.items() if k != "platform"))
    if prov:
        lines.append(f"- Optimization trial {prov['trial_index']} of study `{_safe_path(prov.get('study'))}`.")
    if meta.get("config_mismatch_allowed"):
        lines.append(f"- Note: evaluated with config differences allowed: {meta['config_mismatch_allowed']}")
    lines.append("")

    # --- reproduce
    m = _TRIAL_LABEL.fullmatch(label)
    if meta.get("config") and meta.get("study") and m:
        tag = Path(results_path).stem
        cfgp, study = _safe_path(meta["config"]), _safe_path(meta["study"])
        ev = f"big-brother evaluate --config {cfgp} --study {study} --tag {tag} {m.group(2)}"
        if judges:
            ev += "".join(f" --judge {jm}={jl}" for jl, jm in judges.items())
        if meta.get("gsm_n") is not None:
            ev += f" --gsm-n {meta['gsm_n']}"
        if meta.get("reference_model") and _is_hub_id(meta["reference_model"]):
            ev += f" --reference-model {meta['reference_model']}"
        if not default_sets:
            ev += (" --harmful " + ",".join(s for s, k in sets.items() if k == "harm")
                   + " --benign " + ",".join(s for s, k in sets.items() if k == "benign"))
        ex = (f"big-brother export --config {cfgp} --study {study} --trial {m.group(2)} "
              f"--format {fmt or 'adapter'} --out OUT_DIR")
        lines.append("## Reproduce\n")
        lines += ["```bash", "big-brother prepare-data", ev, f"big-brother stats --tag {tag}", ex,
                  f"big-brother report --results outputs/final/{tag}.json --label {label} --export OUT_DIR "
                  "--out OUT_DIR/README.md", "```", ""]

    lines.append("No prompts or model responses are included in this card.")
    method = "Method: rank-one safety injection (ROSI, arXiv:2508.20766)"
    if variant in GATELESS_VARIANTS:
        method += " without a gate"
    elif variant:
        method += " with a conditional gate in the spirit of AlphaSteer (arXiv:2506.07022)"
    else:
        method += "; gated variants add a conditional gate in the spirit of AlphaSteer (arXiv:2506.07022)"
    lines.append(f"\n{method}; see the big-brother README for credits.")
    return "\n".join(lines) + "\n"
