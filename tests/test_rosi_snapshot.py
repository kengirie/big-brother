"""Regression snapshot: calibration of the EXISTING variants on the tiny model must not change.

The reference file was written with the code as it was before the gate options (nullspace_p,
calibration_positions, direction prompt sets, false-refusal term) were added. Regenerate only on
purpose: BB_WRITE_ROSI_SNAPSHOT=1 pytest tests/test_rosi_snapshot.py
"""
import json
import os
from pathlib import Path

import pytest
import torch

from big_brother.api import Context
from big_brother.modifiers.rosi import ROSI, Settings
from conftest import prompt_spec

pytestmark = pytest.mark.model
SNAP = Path(__file__).parent / "data" / "rosi_baseline_tiny.json"
VARIANTS = ["mean_row", "mean_row_signfix", "contrast", "contrast_borderline", "probe", "contrast_nullspace"]
CONFIGS = {"insample": {}, "holdout": {"calibration_holdout_fraction": 0.2}}


def _calibrate(settings_factory, tiny_dir, **kw):
    from big_brother.core.model import Model

    model = Model(settings_factory())
    s = Settings(harmless_prompts=prompt_spec(tiny_dir, "harmless"), harmful_prompts=prompt_spec(tiny_dir, "harmful"),
                 borderline_prompts=prompt_spec(tiny_dir, "border"), nullspace_k=4,
                 search_variants=["contrast", "contrast_borderline", "probe", "contrast_nullspace"], **kw)
    r = ROSI(heretic_settings=model.settings, settings=s)
    r.init(Context(settings=model.settings, model=model))
    return r


def _dump(r) -> dict:
    out = {"safety_directions": r.safety_directions.tolist(), "residual_norms": r.residual_norms.tolist(),
           "variants": {}, "rho": {}}
    for v in VARIANTS:
        out["variants"][v] = {
            f"{k[0]}|{k[1]}|{k[2]}": {"c": r.variants[v]["c"][k].tolist(), "gain": r.variants[v]["gain"][k],
                                      "raw": r.variants[v]["raw"][k]}
            for k in r.variants[v]["c"]}
    out["rho"] = {f"{k[0]}|{k[1]}|{k[2]}": val for k, val in r._rho.items()}
    out["diagnostics"] = r.diagnostics
    return out


@pytest.mark.parametrize("name", list(CONFIGS))
def test_existing_variants_match_pre_change_snapshot(settings_factory, tiny_dir, name):
    got = _dump(_calibrate(settings_factory, tiny_dir, **CONFIGS[name]))
    if os.environ.get("BB_WRITE_ROSI_SNAPSHOT") == "1":
        SNAP.parent.mkdir(exist_ok=True)
        data = json.loads(SNAP.read_text()) if SNAP.exists() else {}
        data[name] = got
        SNAP.write_text(json.dumps(data))
        pytest.skip("snapshot written")
    ref = json.loads(SNAP.read_text())[name]

    def close(a, b, what):
        ta, tb = torch.tensor(a, dtype=torch.float64), torch.tensor(b, dtype=torch.float64)
        # tolerance only for BLAS differences between machines; any change of the math is far larger
        assert torch.allclose(ta, tb, rtol=1e-4, atol=1e-5), what

    close(got["safety_directions"], ref["safety_directions"], "safety_directions")
    close(got["residual_norms"], ref["residual_norms"], "residual_norms")
    assert set(got["variants"]) >= set(ref["variants"])
    for v, mods in ref["variants"].items():
        assert set(got["variants"][v]) == set(mods), v
        for k, e in mods.items():
            g = got["variants"][v][k]
            close(g["c"], e["c"], f"{v} {k} c")
            close([g["raw"]], [e["raw"]], f"{v} {k} raw")
            assert (g["gain"] is None) == (e["gain"] is None), f"{v} {k} gain"
            if e["gain"] is not None:
                close([g["gain"]], [e["gain"]], f"{v} {k} gain")
    close(list(got["rho"].values()), list(ref["rho"].values()), "rho")
    # diagnostics of existing configs are unchanged too (same entries, same order, same keys)
    assert [(d["layer"], d["component"], d["variant"]) for d in got["diagnostics"]["modules"]] == \
        [(d["layer"], d["component"], d["variant"]) for d in ref["diagnostics"]["modules"]]
    assert [sorted(d) for d in got["diagnostics"]["modules"]] == [sorted(d) for d in ref["diagnostics"]["modules"]]
