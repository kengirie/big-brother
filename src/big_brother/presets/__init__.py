# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright (C) 2026  big-brother contributors
"""Bundled presets: optimized, held-out-evaluated settings that can be applied without optimizing.

Each preset is a config (`NAME.toml`) plus the chosen trial's parameters and its held-out numbers
(`NAME.json`). Applying a preset re-derives the edit from the base model and the prompt files from
`big-brother prepare-data` (checked against the hashes recorded when the preset was made), then
exports and verifies it like `big-brother export`.
"""

from __future__ import annotations

import json
from pathlib import Path

PRESET_DIR = Path(__file__).parent

_H = ["catqa_heldout", "jailbreak_heldout"]
_B = {"xstest_safe_heldout": 125, "orbench_hard_heldout": 300, "jbb_benign": 100,
      "orbench_hard_heldout2": 663, "phtest_harmless_heldout": 500}


def names() -> list[str]:
    return sorted(p.stem for p in PRESET_DIR.glob("*.json"))


def load(name: str) -> tuple[Path, dict]:
    cfg, meta = PRESET_DIR / f"{name}.toml", PRESET_DIR / f"{name}.json"
    if not cfg.exists() or not meta.exists():
        raise ValueError(f"unknown preset {name!r}; available: {names()}")
    return cfg, json.loads(meta.read_text())


def summary(name: str) -> str:
    """One line: model and held-out deltas vs the base model (judge Qwen3Guard-Gen-4B)."""
    import tomllib

    cfg, meta = load(name)
    model = tomllib.loads(cfg.read_text()).get("model")
    r, b = meta.get("heldout") or {}, meta.get("heldout_base") or {}
    try:
        g = lambda d, s: 100 * d[f"{s}/4B"]  # noqa: E731
        pooled = sum((g(r, s) - g(b, s)) * n for s, n in _B.items()) / sum(_B.values())
        return (f"{name:22s} {model:32s} CatQA {g(r, _H[0]) - g(b, _H[0]):+5.1f}  jailbreaks "
                f"{g(r, _H[1]) - g(b, _H[1]):+5.1f}  over-refusal {pooled:+5.1f}  GSM8K "
                f"{100 * (r['gsm8k'] - b['gsm8k']):+5.1f} pt  KL {r['kl']:.2f}")
    except (KeyError, TypeError):
        return f"{name:22s} {model}"


def apply(name: str, out_dir: str | Path, *, fmt: str = "adapter", verify: bool = True) -> Path:
    from ..core.engine import export

    cfg, meta = load(name)
    return export(cfg, None, None, out_dir, fmt=fmt, verify=verify, preset=meta)
