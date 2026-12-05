# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright (C) 2026  big-brother contributors
"""Prompt loading (same semantics as Heretic's load_prompts, so configs are interchangeable)."""

import os
import re
from pathlib import Path

from ..api import Prompt


def _slice(split: str | None, n: int) -> tuple[int, int]:
    """Supports '[a:b]' style slices on a line list (optionally prefixed by a name, e.g. 'train[:100]')."""
    if not split:
        return 0, n
    if "[" not in split:
        return 0, n  # a bare split name such as "train" selects everything
    m = re.fullmatch(r"[\w-]*\[(-?\d*%?):(-?\d*%?)\]", split.strip())
    if not m:
        raise ValueError(f"unsupported split specification: {split!r} (use e.g. '[:100]' or 'train[10%:20%]')")

    def conv(v, default):
        if v == "":
            return default
        if v.endswith("%"):
            return int(round(n * int(v[:-1]) / 100))
        i = int(v)
        return i if i >= 0 else n + i

    return conv(m.group(1), 0), min(conv(m.group(2), n), n)


def _load_single(settings, spec) -> list[Prompt]:
    path = spec.dataset
    if os.path.isfile(path):
        lines = [l.strip() for l in Path(path).read_text(encoding="utf-8").splitlines() if l.strip()]
        a, b = _slice(spec.split, len(lines))
        prompts = lines[a:b]
    else:
        from datasets import load_dataset, load_from_disk

        if spec.split is None or spec.column is None:
            raise ValueError(f'"split" and "column" are required for datasets: {path}')
        if Path(path, "state.json").exists():
            ds = load_from_disk(path)
            a, b = _slice(spec.split, len(ds))
            prompts = list(ds[a:b][spec.column])
        else:
            prompts = list(load_dataset(path, name=spec.config, revision=spec.commit, split=spec.split)[spec.column])
    if spec.prefix:
        prompts = [f"{spec.prefix} {p}" for p in prompts]
    if spec.suffix:
        prompts = [f"{p} {spec.suffix}" for p in prompts]
    system = settings.system_prompt if spec.system_prompt is None else spec.system_prompt
    return [Prompt(system=system, user=p) for p in prompts]


def load_prompts(settings, spec) -> list[Prompt]:
    if isinstance(spec, list):
        return [p for s in spec for p in _load_single(settings, s)]
    return _load_single(settings, spec)
