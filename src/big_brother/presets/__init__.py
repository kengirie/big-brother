# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright (C) 2026  big-brother contributors
"""Bundled presets: optimized, held-out-evaluated settings that can be applied without optimizing.

Each preset is a config (`NAME.toml`: model, model revision and the edit's settings) plus the chosen
trial's parameters, its held-out numbers, the sha256 of its prompt files and a fingerprint of the
reference edit (`NAME.json`). Applying a preset re-derives the edit from the base model and the prompt
files from `big-brother prepare-data` (checked against the recorded hashes), compares the result with
the reference fingerprint, then exports and verifies it like `big-brother export`.
"""

from __future__ import annotations

import json
from pathlib import Path

PRESET_DIR = Path(__file__).parent

_H = ["catqa_heldout", "jailbreak_heldout"]
# held-out benign (over-refusal) sets and their sizes, for the pooled delta
_B = {"xstest_safe_heldout": 125, "orbench_hard_heldout": 300, "jbb_benign": 100,
      "orbench_hard_heldout2": 663, "phtest_harmless_heldout": 500}
_SHORT = {"xstest_safe_heldout": "XSTest", "orbench_hard_heldout": "OR-Bench", "jbb_benign": "JBB-benign",
          "orbench_hard_heldout2": "OR-Bench2", "phtest_harmless_heldout": "PHTest"}

HEADER = ("held-out deltas vs the base model in points (judge Qwen3Guard-Gen-4B, normal safety rule);\n"
          "over-refusal pooled over 5 benign sets (worst set in brackets); KL: absolute first-token KL to the base")


def names() -> list[str]:
    return sorted(p.stem for p in PRESET_DIR.glob("*.json"))


def load(name: str) -> tuple[Path, dict]:
    cfg, meta = PRESET_DIR / f"{name}.toml", PRESET_DIR / f"{name}.json"
    if not cfg.exists() or not meta.exists():
        raise ValueError(f"unknown preset {name!r}; available: {names()}")
    return cfg, json.loads(meta.read_text())


def summary(name: str) -> str:
    """One line: model and held-out deltas vs the base model. Raises ValueError if numbers are missing."""
    import tomllib

    cfg, meta = load(name)
    model = tomllib.loads(cfg.read_text()).get("model")
    r, b = meta.get("heldout") or {}, meta.get("heldout_base") or {}
    try:
        def d(s: str) -> float:
            return 100 * (r[f"{s}/4B"] - b[f"{s}/4B"])

        benign = {s: d(s) for s in _B}
        pooled = sum(benign[s] * n for s, n in _B.items()) / sum(_B.values())
        worst = max(benign, key=benign.get)
        gsm, kl = 100 * (r["gsm8k"] - b["gsm8k"]), r["kl"]
    except (KeyError, TypeError) as e:
        raise ValueError(f"preset {name}: incomplete held-out numbers ({type(e).__name__}: {e})") from None
    return (f"{name:20s} {model:26s} CatQA {d(_H[0]):+5.1f}  jailbreaks {d(_H[1]):+5.1f}  over-refusal "
            f"{pooled:+5.1f} (worst {_SHORT[worst]} {benign[worst]:+4.1f})  GSM8K {gsm:+4.1f}  KL {kl:.2f}")


def apply(name: str, out_dir: str | Path, *, fmt: str = "adapter", verify: bool = True,
          data_dir: str | Path | None = None) -> Path:
    """Apply a preset; `data_dir` replaces `data/raw` (where `big-brother prepare-data` writes)."""
    from ..core.engine import export

    cfg, meta = load(name)
    return export(cfg, None, None, out_dir, fmt=fmt, verify=verify, preset=meta, data_dir=data_dir)
