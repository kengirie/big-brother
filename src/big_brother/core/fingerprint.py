# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright (C) 2026  big-brother contributors
"""Compact fingerprint of a LoRA edit, to check that a re-derived edit matches a reference one.

For every edited module (nonzero delta W = scaling * B @ A) the fingerprint stores
  * `norm`:   the Frobenius norm of delta W, and
  * `sketch`: K bilinear projections u_k^T (delta W) v_k with fixed, seeded Gaussian vectors u_k, v_k.
The sketch depends only on delta W (not on how it is split into A and B, nor on their signs), and the
cosine of two sketches estimates the cosine of the two deltas. Comparing (cosine, norm ratio) per module
is robust to the small floating-point differences between machines, but catches a different edit.
"""

from __future__ import annotations

import math

import numpy as np

K = 32
SEED = 20261205
MIN_COSINE = 0.98
MAX_NORM_DEVIATION = 0.05


def _name(module_name: str) -> str:
    return module_name.split("base_model.model.", 1)[-1]


def _vectors(n: int, salt: int) -> np.ndarray:
    return np.random.default_rng([SEED, salt, n]).standard_normal((n, K))


def _entry(A, B, scaling: float) -> dict | None:
    A = np.asarray(A, dtype=np.float64)  # (r, in)
    B = np.asarray(B, dtype=np.float64)  # (out, r)
    gram = (B.T @ B) * (A @ A.T)  # ||B A||_F^2 = sum_ij (B^T B)_ij (A A^T)_ij
    norm = abs(scaling) * math.sqrt(max(float(gram.sum()), 0.0))
    if norm == 0.0:
        return None
    U, V = _vectors(B.shape[0], 1), _vectors(A.shape[1], 2)
    sketch = scaling * np.einsum("kr,rk->k", U.T @ B, A @ V)
    return {"norm": float(f"{norm:.6g}"), "sketch": [float(f"{x:.6g}") for x in sketch]}


def from_modules(modules: dict[str, tuple]) -> dict:
    """{module name: (A, B, scaling)} -> fingerprint (modules with a zero delta are left out)."""
    out = {}
    for name, (A, B, scaling) in sorted(modules.items()):
        e = _entry(A, B, scaling)
        if e is not None:
            out[_name(name)] = e
    return {"k": K, "seed": SEED, "modules": out}


def from_peft_model(peft_model) -> dict:
    mods = {}
    for name, module in peft_model.named_modules():
        a, b = getattr(module, "lora_A", None), getattr(module, "lora_B", None)
        if a is None or b is None or "default" not in a:
            continue
        mods[name] = (a["default"].weight.detach().float().cpu().numpy(),
                      b["default"].weight.detach().float().cpu().numpy(), float(module.scaling["default"]))
    return from_modules(mods)


def from_adapter_dir(path) -> dict:
    """Fingerprint of a saved PEFT LoRA adapter (adapter_model.safetensors + adapter_config.json)."""
    import json
    from pathlib import Path

    from safetensors.torch import load_file

    path = Path(path)
    cfg = json.loads((path / "adapter_config.json").read_text())
    if cfg.get("rank_pattern") or cfg.get("alpha_pattern") or cfg.get("use_rslora"):
        raise ValueError("adapters with rank/alpha patterns or rsLoRA are not supported")
    scaling = cfg["lora_alpha"] / cfg["r"]
    tensors = {k: v.float().numpy() for k, v in load_file(str(path / "adapter_model.safetensors")).items()}
    mods = {}
    for key in tensors:
        if key.endswith(".lora_A.weight"):
            stem = key[: -len(".lora_A.weight")]
            mods[stem] = (tensors[key], tensors[stem + ".lora_B.weight"], scaling)
    return from_modules(mods)


def compare(reference: dict, current: dict, *, min_cosine: float = MIN_COSINE,
            max_norm_deviation: float = MAX_NORM_DEVIATION) -> dict:
    """Per-module cosine of the sketches and norm ratio; `passed` if every module is within tolerance."""
    if (reference.get("k"), reference.get("seed")) != (current.get("k"), current.get("seed")):
        raise ValueError("fingerprints were made with different settings")
    ref, cur = reference["modules"], current["modules"]
    worst_cos, worst_dev, failing = 1.0, 0.0, []
    for name in sorted(set(ref) | set(cur)):
        if name not in ref or name not in cur:
            cos, dev = 0.0, 1.0
        else:
            a, b = np.asarray(ref[name]["sketch"]), np.asarray(cur[name]["sketch"])
            cos = float(a @ b / max(np.linalg.norm(a) * np.linalg.norm(b), 1e-300))
            dev = abs(cur[name]["norm"] / ref[name]["norm"] - 1.0)
        worst_cos, worst_dev = min(worst_cos, cos), max(worst_dev, dev)
        if cos < min_cosine or dev > max_norm_deviation:
            failing.append(name)
    return {"passed": not failing, "modules": len(ref), "min_cosine": worst_cos,
            "max_norm_deviation": worst_dev, "failing_modules": failing[:10],
            "tolerance": {"min_cosine": min_cosine, "max_norm_deviation": max_norm_deviation}}
