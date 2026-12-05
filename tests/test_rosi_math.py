"""Pure-math tests for ROSI helpers (no model)."""
import math

import pytest
import torch
import torch.nn.functional as F

from big_brother.modifiers.rosi import ROSI, Parameters, Settings, StrengthDistribution


def rosi(**kw):
    return ROSI(heretic_settings=None, settings=Settings(**kw))


def blobs(seed=0, d=40, n=60):
    g = torch.Generator().manual_seed(seed)
    mb = torch.randn(d, generator=g) * 3
    ml = mb + torch.randn(d, generator=g)
    mh = ml + torch.randn(d, generator=g)
    noise = lambda: torch.randn(n, d, generator=g) * 0.3
    return mb + noise(), mh + noise(), ml + noise()


# ---------------------------------------------------------------- gate vectors
def test_borderline_vectors_zero_on_benign_means_positive_on_harmful():
    xb, xh, xl = blobs()
    for name, c in ROSI._borderline_vectors(xb, xh, xl):
        c = c / c.norm()
        assert abs((xb.mean(0) @ c).item()) < 1e-3, name
        assert abs((xl.mean(0) @ c).item()) < 1e-3, name
        assert (xh.mean(0) @ c).item() > 0.5, name
    assert [n for n, _ in ROSI._borderline_vectors(xb, xh, xl)] == ["contrast_borderline", "probe"]


def test_borderline_vectors_handle_identical_benign_means():
    xb, xh, _ = blobs()
    out = dict(ROSI._borderline_vectors(xb, xh, xb.clone()))
    assert torch.isfinite(out["contrast_borderline"]).all() and torch.isfinite(out["probe"]).all()


def test_probe_matches_explicit_ridge_solution():
    xb, xh, xl = blobs(d=10, n=30)
    mb, mh, ml = xb.mean(0), xh.mean(0), xl.mean(0)
    X = torch.cat([xh - mh, xb - mb, xl - ml]); n, d = X.shape
    lam = (X.pow(2).sum() / (n * d)).item()
    w = torch.linalg.solve(X.T @ X / n + lam * torch.eye(d), mh - 0.5 * (mb + ml))
    q1 = F.normalize(mb, dim=0); u = ml - (ml @ q1) * q1; q2 = F.normalize(u, dim=0)
    for q in (q1, q2):
        w = w - (w @ q) * q
    got = dict(ROSI._borderline_vectors(xb, xh, xl))["probe"]
    assert torch.allclose(got, w, atol=1e-4, rtol=1e-3)


@pytest.mark.parametrize("k", [1, 4, 16, 1000])
def test_nullspace_vector_orthogonal_to_top_benign_directions(k):
    xb, xh, xl = blobs()
    c = ROSI._nullspace_vector(xb, xh, xl, k)
    neg = torch.cat([xb, xl])
    _, _, vh = torch.linalg.svd(neg, full_matrices=False)
    kk = max(1, min(k, neg.shape[0] - 1, neg.shape[1] - 1))
    assert torch.allclose(vh[:kk] @ c, torch.zeros(kk), atol=1e-4)
    # benign inputs barely move c.x relative to harmful ones
    cn = c / c.norm()
    spread_benign = (neg @ cn).std().item()
    gap = (xh @ cn).mean().item() - (neg @ cn).mean().item()
    if kk < neg.shape[1] - 1:
        assert gap > spread_benign


def test_nullspace_vector_removes_more_with_larger_k():
    xb, xh, xl = blobs()
    neg = torch.cat([xb, xl])
    spreads = [((neg @ (c := ROSI._nullspace_vector(xb, xh, xl, k)) / c.norm())).std().item() for k in (1, 8, 30)]
    assert spreads[0] >= spreads[1] >= spreads[2]


# ---------------------------------------------------------------- AUC
def test_auc_values():
    assert ROSI._auc(torch.tensor([2.0, 3.0]), torch.tensor([0.0, 1.0])) == 1.0
    assert ROSI._auc(torch.tensor([0.0]), torch.tensor([1.0])) == 0.0
    assert ROSI._auc(torch.tensor([1.0]), torch.tensor([1.0])) == 0.5
    assert ROSI._auc(torch.tensor([1.0, 3.0]), torch.tensor([2.0])) == 0.5
    assert math.isnan(ROSI._auc(torch.tensor([]), torch.tensor([1.0])))


# ---------------------------------------------------------------- strength profile
def dist(**kw):
    base = dict(log_max_strength=math.log10(0.1), max_strength_position=5.0, min_strength_fraction=0.5,
                window=4.0, enabled=True)
    base.update(kw)
    return StrengthDistribution(**base)


def test_strength_at_profile():
    r = rosi()
    d = dist()
    assert r.strength_at(d, 5) == pytest.approx(0.1)            # peak
    assert r.strength_at(d, 7) == pytest.approx(0.075)          # halfway: 0.1*(1+0.5*(0.5-1))
    assert r.strength_at(d, 9) == pytest.approx(0.05)           # edge of window: min fraction
    assert r.strength_at(d, 10) == 0.0                          # outside window
    assert r.strength_at(d, 1) == pytest.approx(0.05)           # symmetric
    assert r.strength_at(dist(enabled=False), 5) == 0.0
    assert r.strength_at(dist(min_strength_fraction=1.0), 8) == pytest.approx(0.1)


def test_direction_for_interpolates_and_clamps():
    r = rosi()
    dirs = F.normalize(torch.eye(4, 3)[:, :3] + 0.0, dim=1)  # 4 entries (emb + 3 layers)
    dirs = torch.tensor([[1.0, 0, 0], [0, 1.0, 0], [0, 0, 1.0], [1.0, 1.0, 0]])
    r.safety_directions = F.normalize(dirs, dim=1)
    assert torch.allclose(r.direction_for(0, None), r.safety_directions[1])       # per-layer, +1 shift
    assert torch.allclose(r.direction_for(2, None), r.safety_directions[3])
    mid = r.direction_for(0, 0.5)                                                  # between entries 1 and 2
    assert torch.allclose(mid, F.normalize(torch.tensor([0, 1.0, 1.0]), dim=0), atol=1e-6)
    assert torch.allclose(r.direction_for(0, 2.0), r.safety_directions[3])         # last entry, no overflow
    assert r.direction_for(0, 1.3).norm().item() == pytest.approx(1.0)


# ---------------------------------------------------------------- parameters
def test_parameters_roundtrip_and_defaults():
    p = Parameters(3.0, {"attn.o_proj": dist()}, variant="probe", gate_offset=0.25)
    q = Parameters.from_dict(p.to_dict())
    assert q == p
    legacy = p.to_dict(); legacy.pop("gate_offset"); legacy.pop("variant")
    r = Parameters.from_dict(legacy)
    assert r.gate_offset == 0.0 and r.variant is None
    pres = p.to_presentation_dict()
    assert pres["variant"] == "probe" and pres["gate_offset"] == "0.25" and pres["direction_index"] == "3.00"
    off = Parameters(None, {"attn.o_proj": dist(enabled=False)}).to_presentation_dict()
    assert off["direction_index"] == "per layer" and off["attn.o_proj"] == "off"


def test_variant_name_resolution():
    assert rosi()._variant_name() == "mean_row"
    assert rosi(sign_correction=True)._variant_name() == "mean_row_signfix"
    assert rosi(input_vector="contrast")._variant_name() == "contrast"
    assert rosi(input_vector="contrast", variant="probe")._variant_name() == "probe"


def test_with_system_prompt():
    from big_brother.api import Prompt
    from big_brother.modifiers.rosi import DEFAULT_SAFETY_SYSTEM_PROMPT
    ps = [Prompt("orig", "u")]
    assert rosi()._with_system_prompt(ps) is ps
    assert rosi(extraction_system_prompt="safety")._with_system_prompt(ps)[0].system == DEFAULT_SAFETY_SYSTEM_PROMPT
    assert rosi(extraction_system_prompt="X")._with_system_prompt(ps)[0] == Prompt("X", "u")
