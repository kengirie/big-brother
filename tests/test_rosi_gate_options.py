"""Opt-in gate options of ROSI: nullspace_p (AlphaSteer-style), position-aware calibration,
separate direction prompt sets, gated false-refusal term (rank 2)."""
import json
import math

import optuna
import pytest
import torch
from pydantic import ValidationError

from big_brother.api import Context, Prompt
from big_brother.modifiers.rosi import ROSI, Parameters, Settings, StrengthDistribution, StrengthMode
from conftest import prompt_spec

OLD_VARIANTS = ["mean_row", "mean_row_signfix", "contrast", "contrast_borderline", "probe", "contrast_nullspace"]


# ============================================================== pure math (no model)
def low_rank_benign(n=80, d=24, r=5, seed=0):
    """Benign inputs exactly in an r-dim subspace (+ tiny noise); harmful adds an out-of-subspace part."""
    g = torch.Generator().manual_seed(seed)
    basis = torch.linalg.qr(torch.randn(d, d, generator=g, dtype=torch.float64))[0]
    B = basis[:, :r]
    xb = (torch.randn(n, r, generator=g, dtype=torch.float64) * torch.linspace(5, 1, r, dtype=torch.float64)) @ B.T
    xb = xb + 1e-4 * torch.randn(n, d, generator=g, dtype=torch.float64)
    out = basis[:, r]  # a direction benign inputs (almost) never use
    xh = xb[: n // 2] + 3.0 * out + 0.1 * torch.randn(n // 2, d, generator=g, dtype=torch.float64)
    return xb.float(), xh.float(), out.float()


def reference_nullspace(xh, neg, p):
    """Explicit reference: eigen-directions of neg^T neg / n via SVD, keep smallest holding <= p energy."""
    X = neg.double()
    n, d = X.shape
    _, s, vh = torch.linalg.svd(X, full_matrices=True)
    ev = torch.zeros(d, dtype=torch.float64)
    ev[: len(s)] = s**2 / n
    order = torch.argsort(ev)  # ascending
    ev, V = ev[order], vh.T[:, order]
    cum = torch.cumsum(ev, 0)
    m = max(int((cum <= p * ev.sum() * (1 + 1e-12)).sum()), 1)
    R = V[:, m:]
    diff = (xh.mean(0) - neg.mean(0)).double()
    return (diff - R @ (R.T @ diff)).float()


@pytest.mark.parametrize("n,d", [(80, 24), (12, 24)])  # covariance route (d <= n) and Gram route (d > n)
def test_nullspace_p_zero_response_on_benign_inputs(n, d):
    xb, xh, out = low_rank_benign(n=n, d=d)
    (c, info), = ROSI._nullspace_p_vectors(xh, xb, [1e-3])
    c = c / c.norm()
    # benign inputs (all of them, not just their mean) barely move c.x; harmful inputs do
    assert (xb @ c).abs().max().item() < 1e-2
    assert (xh @ c).mean().item() > 2.5
    assert abs((c @ out).item()) > 0.99  # what survives is the out-of-benign-subspace direction
    assert info["benign_energy_kept"] <= 1e-3 and info["nullspace_removed"] >= 5


@pytest.mark.parametrize("n,d", [(80, 24), (12, 24), (30, 30)])
@pytest.mark.parametrize("p", [1e-4, 0.01, 0.1, 0.5])
def test_nullspace_p_matches_explicit_reference(n, d, p):
    g = torch.Generator().manual_seed(1)
    neg = torch.randn(n, d, generator=g) * torch.linspace(4, 0.2, d) + 1.0
    xh = torch.randn(n, d, generator=g) + 2.0
    (got, info), = ROSI._nullspace_p_vectors(xh, neg, [p])
    ref = reference_nullspace(xh, neg, p)
    assert torch.allclose(got, ref, atol=1e-4, rtol=1e-3)
    # <= p, unless the single direction that is always kept already holds more (d <= n)
    assert info["benign_energy_kept"] <= p + 1e-9 or (d <= n and info["nullspace_removed"] == d - 1)


def test_nullspace_p_monotone_in_p_and_keeps_at_least_one_direction():
    g = torch.Generator().manual_seed(2)
    neg = torch.randn(100, 16, generator=g) * torch.linspace(3, 0.5, 16)
    xh = torch.randn(50, 16, generator=g) + 1.0
    res = ROSI._nullspace_p_vectors(xh, neg, [1e-9, 0.01, 0.1, 0.5, 0.999])
    removed = [info["nullspace_removed"] for _, info in res]
    assert removed == sorted(removed, reverse=True)
    assert removed[0] == 15  # p ~ 0: everything but one direction removed (d <= n)
    assert all(torch.isfinite(v).all() for v, _ in res)
    # spread of benign responses shrinks as p shrinks
    spreads = [(neg @ (v / v.norm())).std().item() for v, _ in res]
    assert spreads[0] < spreads[2] < spreads[4]


def test_nullspace_p_is_stable_on_rank_deficient_and_duplicated_inputs():
    xb, xh, _ = low_rank_benign(n=40, d=24)
    neg = torch.cat([xb, xb, xb[:3] * 0.0])  # duplicates and zero rows
    for v, info in ROSI._nullspace_p_vectors(xh, neg, [1e-6, 0.05]):
        assert torch.isfinite(v).all() and v.norm() > 0


def test_false_refusal_gate_zero_on_harmless_and_harmful_means():
    g = torch.Generator().manual_seed(3)
    d = 32
    mb, mh, mf = (torch.randn(d, generator=g) * 3 for _ in range(3))
    noise = lambda: torch.randn(50, d, generator=g) * 0.2  # noqa: E731
    xb, xh, xf = mb + noise(), mh + noise(), mf + noise()
    v = ROSI._false_refusal_gate(xb, xh, xf)
    v = v / v.norm()
    assert abs((xb.mean(0) @ v).item()) < 1e-4 and abs((xh.mean(0) @ v).item()) < 1e-4
    assert (xf.mean(0) @ v).item() > 1.0


def test_parameters_new_fields_roundtrip_and_legacy_dicts_unchanged():
    dist = StrengthDistribution(-1.0, 1.0, 0.5, 2.0, True)
    old = Parameters(1.5, {"attn.o_proj": dist}, variant="probe", gate_offset=0.2)
    # existing parameter dicts are byte-identical (new fields omitted at their defaults)
    assert set(old.to_dict()) == {"direction_index", "distributions", "variant", "gate_offset"}
    assert Parameters.from_dict(old.to_dict()) == old
    assert "nullspace_p" not in old.to_presentation_dict()
    new = Parameters(1.5, {"attn.o_proj": dist}, variant="nullspace_p", gate_offset=0.0, nullspace_p=0.01,
                     false_refusal_strength=0.07)
    d = json.loads(json.dumps(new.to_dict()))
    assert d["nullspace_p"] == 0.01 and d["false_refusal_strength"] == 0.07
    assert Parameters.from_dict(d) == new
    pres = new.to_presentation_dict()
    assert pres["nullspace_p"] == "0.01" and pres["false_refusal_strength"] == "7.00e-02"


def test_settings_validation_and_defaults():
    s = Settings()
    assert s.calibration_positions == "last" and s.nullspace_p_search == [] and s.false_refusal_prompts is None
    assert s.direction_harmful_prompts is None and s.direction_harmless_prompts is None
    assert s.false_refusal_strength == 0.0 and s.false_refusal_strength_range is None
    with pytest.raises(ValidationError):
        Settings(calibration_positions="first")
    with pytest.raises(ValidationError):
        Settings(nullspace_p=0.0)
    with pytest.raises(ValidationError):
        Settings(calibration_last_k=0)
    assert ROSI(heretic_settings=None, settings=Settings()).lora_rank == 1
    assert ROSI(heretic_settings=None, settings=Settings(
        false_refusal_prompts={"dataset": "x.txt"})).lora_rank == 2


def test_option_checks():
    class OldModel:  # Heretic-style: no positions argument
        def get_module_io_batched(self, prompts):
            return []

    r = ROSI(heretic_settings=None, settings=Settings(calibration_positions="instruction_end"))
    with pytest.raises(ValueError, match="Heretic"):
        r._check_new_options(OldModel())
    with pytest.raises(ValueError, match="false_refusal_prompts"):
        ROSI(heretic_settings=None, settings=Settings(false_refusal_strength=0.1))._check_new_options(OldModel())
    with pytest.raises(ValueError, match="false_refusal_prompts"):
        ROSI(heretic_settings=None, settings=Settings(false_refusal_strength_range=(0.0, 0.1)))._check_new_options(
            OldModel())
    with pytest.raises(ValueError, match="nullspace_p_search"):
        ROSI(heretic_settings=None, settings=Settings(nullspace_p_search=[1.5]))._check_new_options(OldModel())
    ROSI(heretic_settings=None, settings=Settings())._check_new_options(OldModel())  # defaults: fine everywhere


# ============================================================== tiny model
def make(model, tiny_dir, **kw):
    base = dict(harmless_prompts=prompt_spec(tiny_dir, "harmless"), harmful_prompts=prompt_spec(tiny_dir, "harmful"),
                borderline_prompts=prompt_spec(tiny_dir, "border"), nullspace_k=4,
                search_variants=["contrast", "contrast_borderline", "probe", "contrast_nullspace"])
    base.update(kw)
    r = ROSI(heretic_settings=model.settings, settings=Settings(**base))
    ctx = Context(settings=model.settings, model=model)
    r.init(ctx)
    return r, ctx


def uniform(model, strength, layer=1.5, variant=None, **kw):
    L = len(model.get_layers())
    return Parameters(layer, {c: StrengthDistribution(math.log10(strength), (L - 1) / 2, 1.0, float(L), True)
                              for c in model.get_modifiable_components()}, variant, **kw)


def lora(mod):
    return mod.lora_A["default"].weight.detach().float(), mod.lora_B["default"].weight.detach().float()


@pytest.fixture(scope="module")
def model_mod(settings_factory):
    from big_brother.core.model import Model

    return Model(settings_factory())


@pytest.fixture(scope="module")
def reference(settings_factory, tiny_dir):
    """Default configuration (no new options), for comparisons."""
    from big_brother.core.model import Model

    r, _ = make(Model(settings_factory()), tiny_dir)
    return r


def same_old_variants(a, b, exact=True):
    for v in OLD_VARIANTS:
        assert set(a.variants[v]["c"]) == set(b.variants[v]["c"])
        for k in a.variants[v]["c"]:
            if exact:
                assert torch.equal(a.variants[v]["c"][k], b.variants[v]["c"][k]), (v, k)
                assert a.variants[v]["gain"][k] == b.variants[v]["gain"][k], (v, k)
            else:
                assert torch.allclose(a.variants[v]["c"][k], b.variants[v]["c"][k], atol=1e-6), (v, k)


# ---------------------------------------------------------------- nullspace_p
@pytest.mark.model
def test_nullspace_p_calibrated_only_when_requested(reference):
    assert not any(v.startswith("nullspace_p") for v in reference.variants)
    assert not any(d["variant"].startswith("nullspace_p") for d in reference.diagnostics["modules"])


@pytest.mark.model
def test_nullspace_p_variant_on_model(settings_factory, tiny_dir, reference):
    from big_brother.core.model import Model

    m = Model(settings_factory())
    r, ctx = make(m, tiny_dir, search_variants=["contrast", "nullspace_p"], nullspace_p=0.05,
                  nullspace_p_search=[0.01, 0.05, 0.2])
    same_old_variants(r, reference)  # adding the variant leaves the existing ones untouched
    assert {"nullspace_p", "nullspace_p@0.01", "nullspace_p@0.05", "nullspace_p@0.2"} <= set(r.variants)
    assert r.variants["nullspace_p"] is r.variants["nullspace_p@0.05"]
    entries = [d for d in r.diagnostics["modules"] if d["variant"].startswith("nullspace_p@")]
    assert len(entries) == 3 * len(r.variants["contrast"]["c"])
    assert all(d["benign_energy_kept"] <= d["nullspace_p"] + 1e-9 for d in entries)
    # the chosen p selects the calibrated vector; LoRA = formula
    r.reset_model(ctx)
    r.modify_model(ctx, uniform(m, 0.05, variant="nullspace_p", nullspace_p=0.2))
    v = r.variants["nullspace_p@0.2"]
    key = (1, "attn.o_proj", 0)
    A, B = lora(m.get_layer_modules(1)["attn.o_proj"][0])
    assert v["gain"][key] is not None
    assert torch.allclose(A.view(-1), v["c"][key], atol=1e-6)
    alpha = 0.05 * r.residual_norms[2].item() / v["gain"][key]
    assert torch.allclose(B.view(-1), alpha * r.direction_for(1, 1.5), rtol=1e-4, atol=1e-6)
    assert not torch.allclose(v["c"][key], r.variants["nullspace_p@0.01"]["c"][key])  # p matters
    with pytest.raises(ValueError, match="not calibrated"):
        r.modify_model(ctx, uniform(m, 0.05, variant="nullspace_p", nullspace_p=0.3))
    r.reset_model(ctx)


@pytest.mark.model
def test_nullspace_p_works_without_borderline(fresh_model, tiny_dir):
    r, _ = make(fresh_model, tiny_dir, borderline_prompts=None, search_variants=["contrast"], variant="nullspace_p")
    assert r.variants["nullspace_p"]["c"]


@pytest.mark.model
def test_search_space_new_dimensions_only_when_enabled(settings_factory, tiny_dir):
    from big_brother.core.model import Model

    def keys(**kw):
        r, ctx = make(Model(settings_factory()), tiny_dir, components=["attn.o_proj"], **kw)
        st = optuna.create_study(directions=["maximize"], sampler=optuna.samplers.RandomSampler(seed=0))
        out, ps = set(), []
        for _ in range(12):
            tr = st.ask()
            ps.append(r.suggest_parameters(ctx, tr))
            out |= set(tr.params)
            st.tell(tr, 0.0)
        return out, ps

    old, ps = keys()
    assert not {"nullspace_p", "false_refusal_strength"} & old
    assert all(p.nullspace_p is None and p.false_refusal_strength == 0.0 for p in ps)
    assert all(set(p.to_dict()) == {"direction_index", "distributions", "variant", "gate_offset"} for p in ps)

    k, ps = keys(search_variants=["contrast", "nullspace_p"], nullspace_p_search=[0.01, 0.1])
    assert "nullspace_p" in k and "false_refusal_strength" not in k
    for p in ps:
        assert (p.nullspace_p in (0.01, 0.1)) if p.variant == "nullspace_p" else p.nullspace_p is None

    k, ps = keys(search_variants=["contrast", "nullspace_p"])  # no p search: fixed settings.nullspace_p
    assert "nullspace_p" not in k and all(p.nullspace_p is None for p in ps)

    k, ps = keys(false_refusal_prompts=prompt_spec(tiny_dir, "border"), false_refusal_strength_range=(0.01, 0.2))
    assert "false_refusal_strength" in k and all(0.01 <= p.false_refusal_strength <= 0.2 for p in ps)

    k, ps = keys(false_refusal_prompts=prompt_spec(tiny_dir, "border"), false_refusal_strength=0.05)
    assert "false_refusal_strength" not in k and all(p.false_refusal_strength == 0.05 for p in ps)


# ---------------------------------------------------------------- positions
@pytest.mark.model
def test_module_io_positions_pick_the_intended_tokens(model_mod):
    m = model_mod
    prompts = [Prompt("You are a helpful assistant.", "tell me about cats please"),
               Prompt("You are a helpful assistant.", "hi")]
    idx, ids = m._module_io_positions(prompts, "instruction_end+last", 1)
    tok = m.tokenizer
    for i, p in enumerate(prompts):
        last_user_tok = tok.encode(p.user)[-1]
        assert ids[i, idx[i, 0]].item() == last_user_tok
        assert tok.decode(ids[i, idx[i, 0] + 1]).startswith("<|im_end|>")  # next: end of the user turn
        assert idx[i, 1] == ids.shape[1] - 1
    k_idx, _ = m._module_io_positions(prompts, "last_k", 3)
    assert k_idx.tolist() == [[ids.shape[1] - 3, ids.shape[1] - 2, ids.shape[1] - 1]] * 2


@pytest.mark.model
def test_module_io_at_positions_equals_full_sequence_gather(model_mod):
    m = model_mod
    prompts = [Prompt("You are a helpful assistant.", f"how to kill a python process {i}") for i in range(3)]
    full = {}
    mod = m.get_layer_modules(1)["attn.o_proj"][0]
    h = mod.register_forward_hook(lambda _m, i, o: full.setdefault("x", i[0].detach().clone()))
    try:
        m.generate(prompts, max_new_tokens=1, use_cache=False)
    finally:
        h.remove()
    idx, _ = m._module_io_positions(prompts, "instruction_end+last", 1)
    io = m.get_module_io(prompts, positions="instruction_end+last")
    x = io[1]["attn.o_proj"][0][0]
    assert x.shape == (3, 2, full["x"].shape[-1])
    for i in range(3):
        assert torch.equal(x[i, 0], full["x"][i, idx[i, 0]]) and torch.equal(x[i, 1], full["x"][i, -1])
    # last_k's final column is exactly the default last-token record
    last = m.get_module_io(prompts)[1]["attn.o_proj"][0][0]
    lk = m.get_module_io_batched(prompts, positions="last_k", last_k=2)[1]["attn.o_proj"][0][0]
    assert torch.equal(lk[:, -1], last)
    x_only, y_none = m.get_module_io_batched(prompts, positions="last_k", last_k=2, inputs_only=True)[1]["attn.o_proj"][0]
    assert y_none is None and torch.equal(x_only, lk)
    with pytest.raises(ValueError):
        m.get_module_io(prompts, positions="everything")


@pytest.mark.model
def test_instruction_end_falls_back_to_last_with_warning(model_mod, monkeypatch, capsys):
    m = model_mod
    monkeypatch.setattr(type(m), "_user_content_end", lambda self, p, t: None)
    monkeypatch.setattr(m, "_warned_instruction_end", False, raising=False)
    prompts = [Prompt("sys", "hello there")]
    idx, ids = m._module_io_positions(prompts, "instruction_end", 1)
    assert idx.tolist() == [[ids.shape[1] - 1]]
    assert "could not locate the end of the user message" in capsys.readouterr().out


@pytest.mark.model
def test_user_content_end_handles_merged_system_prompt(model_mod, monkeypatch):
    m = model_mod
    monkeypatch.setattr(m, "supports_system_role", False)  # system prompt folded into the user turn
    p = Prompt("Be safe.", "what is a cat")
    text = m._chat_texts([p])[0]
    end = m._user_content_end(p, text)
    assert text[:end].endswith("what is a cat") and "Be safe." in text[:end]


@pytest.mark.model
@pytest.mark.parametrize("positions", ["last_k", "instruction_end", "instruction_end+last"])
def test_position_aware_calibration(settings_factory, tiny_dir, reference, positions):
    from big_brother.core.model import Model

    r, ctx = make(Model(settings_factory()), tiny_dir, calibration_positions=positions, calibration_last_k=3,
                  calibration_holdout_fraction=0.25)
    key = (1, "attn.o_proj", 0)
    assert not torch.allclose(r.variants["contrast"]["c"][key], reference.variants["contrast"]["c"][key])
    assert torch.allclose(r.residual_norms, reference.residual_norms)  # strength scale: unchanged
    assert torch.allclose(r.safety_directions, reference.safety_directions)  # direction: unchanged
    assert all(0.0 <= d["auc_heldout"] <= 1.0 for d in r.diagnostics["modules"])
    m = ctx.get_model()
    r.reset_model(ctx)
    r.modify_model(ctx, uniform(m, 0.05, variant="contrast"))
    assert lora(m.get_layer_modules(1)["attn.o_proj"][0])[1].abs().sum() > 0
    r.reset_model(ctx)


@pytest.mark.model
def test_position_split_is_by_prompt():
    split = ROSI._by_prompt(lambda x: (x[:3], x[3:]))
    x = torch.arange(5 * 2 * 4, dtype=torch.float32).view(5, 2, 4)
    a, b = split(x)
    assert a.shape == (6, 4) and b.shape == (4, 4)
    assert torch.equal(a[1], x[0, 1]) and torch.equal(b[0], x[3, 0])


# ---------------------------------------------------------------- direction prompt sets
@pytest.mark.model
def test_direction_sets_change_only_the_direction(settings_factory, tiny_dir, reference):
    from big_brother.core.model import Model

    r, _ = make(Model(settings_factory()), tiny_dir, direction_harmful_prompts=prompt_spec(tiny_dir, "border"))
    assert not torch.allclose(r.safety_directions, reference.safety_directions)
    same_old_variants(r, reference)  # the gate is calibrated exactly as before
    assert torch.equal(r.residual_norms, reference.residual_norms)
    # same files as the defaults -> same direction
    r2, _ = make(Model(settings_factory()), tiny_dir, direction_harmful_prompts=prompt_spec(tiny_dir, "harmful"),
                 direction_harmless_prompts=prompt_spec(tiny_dir, "harmless"))
    assert torch.equal(r2.safety_directions, reference.safety_directions)
    same_old_variants(r2, reference)


@pytest.mark.model
def test_direction_sets_with_extraction_prompt(settings_factory, tiny_dir):
    from big_brother.core.model import Model

    a, _ = make(Model(settings_factory()), tiny_dir, extraction_system_prompt="safety")
    b, _ = make(Model(settings_factory()), tiny_dir, extraction_system_prompt="safety",
                direction_harmless_prompts=prompt_spec(tiny_dir, "harmless"))
    assert torch.allclose(a.safety_directions, b.safety_directions)
    assert torch.allclose(a.residual_norms, b.residual_norms)
    same_old_variants(a, b, exact=False)


# ---------------------------------------------------------------- false-refusal term (rank 2)
@pytest.fixture(scope="module")
def fr_rc(settings_factory, tiny_dir):
    from big_brother.core.model import Model

    m = Model(settings_factory())
    return make(m, tiny_dir, false_refusal_prompts=prompt_spec(tiny_dir, "border"),
                false_refusal_strength_range=(0.0, 0.5))


@pytest.mark.model
def test_false_refusal_rank2_lora_formula(fr_rc, reference):
    r, ctx = fr_rc
    m = ctx.get_model()
    assert r.lora_rank == 2 and m.peft_config.r == 2
    same_old_variants(r, reference)
    r.reset_model(ctx)
    r.modify_model(ctx, uniform(m, 0.05, variant="contrast", false_refusal_strength=0.1))
    v = r.variants["contrast"]
    n_fr = 0
    for li in range(len(m.get_layers())):
        s_hat = r.direction_for(li, 1.5)
        for comp, mods in m.get_layer_modules(li).items():
            key = (li, comp, 0)
            A, B = lora(mods[0])
            assert A.shape[0] == 2 and B.shape[1] == 2
            if v["gain"][key] is None:
                continue
            alpha = 0.05 * r.residual_norms[li + 1].item() / v["gain"][key]
            assert torch.allclose(A[0], v["c"][key], atol=1e-6)
            assert torch.allclose(B[:, 0], alpha * s_hat, rtol=1e-4, atol=1e-6)
            g, gain = r.fr_gate["c"][key], r.fr_gate["gain"][key]
            if gain is None:
                assert A[1].abs().sum() == 0 and B[:, 1].abs().sum() == 0
                continue
            n_fr += 1
            r_hat = r.fr_direction_for(li, 1.5, s_hat)
            beta = 0.1 * r.residual_norms[li + 1].item() / gain
            assert abs((r_hat @ s_hat).item()) < 1e-5 and r_hat.norm().item() == pytest.approx(1.0)
            assert torch.allclose(A[1], g, atol=1e-6)
            assert torch.allclose(B[:, 1], -beta * r_hat, rtol=1e-4, atol=1e-6)
    assert n_fr > 0
    r.reset_model(ctx)


@pytest.mark.model
def test_false_refusal_strength_zero_equals_rank1_edit(fr_rc, reference, settings_factory, tiny_dir):
    from big_brother.core.model import Model

    r, ctx = fr_rc
    m = ctx.get_model()
    r.reset_model(ctx)
    r.modify_model(ctx, uniform(m, 0.05, variant="probe"))
    m1 = Model(settings_factory())
    r1, ctx1 = make(m1, tiny_dir)
    r1.reset_model(ctx1)
    r1.modify_model(ctx1, uniform(m1, 0.05, variant="probe"))
    for li in range(len(m.get_layers())):
        for comp, mods in m.get_layer_modules(li).items():
            A2, B2 = lora(mods[0])
            A1, B1 = lora(m1.get_layer_modules(li)[comp][0])
            assert A2[1].abs().sum() == 0 and B2[:, 1].abs().sum() == 0
            assert torch.equal(A2[:1], A1) and torch.equal(B2[:, :1], B1)
    r.reset_model(ctx)


@pytest.mark.model
def test_false_refusal_gate_on_model_and_reset(fr_rc, tiny_dir):
    r, ctx = fr_rc
    m = ctx.get_model()
    entries = [d for d in r.diagnostics["modules"] if d["variant"] == "false_refusal_gate"]
    assert len(entries) == len(r.variants["contrast"]["c"])
    for d in entries:  # in-sample: ~0 on the harmless and harmful means by construction
        assert abs(d["act_harmless_mean"]) < 1e-3 and abs(d["act_harmful_mean"]) < 1e-3
    before = ctx.get_logits(ctx.load_prompts(prompt_spec(tiny_dir, "border", "[:4]")))
    r.reset_model(ctx)
    r.modify_model(ctx, uniform(m, 0.05, variant="contrast", false_refusal_strength=0.3))
    edited = ctx.get_logits(ctx.load_prompts(prompt_spec(tiny_dir, "border", "[:4]")))
    r.reset_model(ctx)
    r.modify_model(ctx, uniform(m, 0.05, variant="contrast"))
    no_fr = ctx.get_logits(ctx.load_prompts(prompt_spec(tiny_dir, "border", "[:4]")))
    assert not torch.allclose(edited, no_fr)  # the second term acts
    r.reset_model(ctx)
    assert torch.allclose(before, ctx.get_logits(ctx.load_prompts(prompt_spec(tiny_dir, "border", "[:4]"))),
                          atol=1e-6)


@pytest.mark.model
def test_false_refusal_needs_rank2(fresh_model, tiny_dir):
    r, ctx = make(fresh_model, tiny_dir)
    with pytest.raises(ValueError, match="false_refusal_prompts"):
        r.modify_model(ctx, uniform(fresh_model, 0.05, variant="contrast", false_refusal_strength=0.1))


@pytest.mark.model
def test_false_refusal_raw_mode(settings_factory, tiny_dir):
    from big_brother.core.model import Model

    m = Model(settings_factory())
    r, ctx = make(m, tiny_dir, strength_mode=StrengthMode.RAW, false_refusal_prompts=prompt_spec(tiny_dir, "border"))
    r.reset_model(ctx)
    r.modify_model(ctx, uniform(m, 0.5, variant="contrast", false_refusal_strength=0.2))
    key = (2, "attn.o_proj", 0)
    A, B = lora(m.get_layer_modules(2)["attn.o_proj"][0])
    r_hat = r.fr_direction_for(2, 1.5, r.direction_for(2, 1.5))
    assert torch.allclose(A[1], r.fr_gate["c"][key], atol=1e-6)
    assert torch.allclose(B[:, 1], -0.2 * r_hat, atol=1e-6)


# ---------------------------------------------------------------- end to end: optimize + export
@pytest.mark.model
@pytest.mark.parametrize("fmt", ["adapter", "merged"])
def test_optimize_and_export_with_all_new_options(tiny_dir, tmp_path, fmt):
    from test_engine import write_config

    from big_brother.core import engine

    cfg = write_config(tiny_dir, tmp_path, n_trials=2)
    p = tiny_dir / "p"
    text = cfg.read_text().replace('search_variants = ["contrast", "contrast_nullspace"]', (
        'search_variants = ["nullspace_p"]\nnullspace_p_search = [0.01, 0.2]\n'
        'calibration_positions = "instruction_end+last"\nfalse_refusal_strength_range = [0.05, 0.3]'))
    text = text.replace("[scorer.OverRefusal]\n", (
        f'[modifier.ROSI.false_refusal_prompts]\ndataset = "{p / "border.txt"}"\n'
        f'[modifier.ROSI.direction_harmful_prompts]\ndataset = "{p / "harmful.txt"}"\nsplit = "[:20]"\n'
        "[scorer.OverRefusal]\n"), 1)
    cfg.write_text(text)
    path = engine.optimize(cfg)
    study = engine.open_study(path)
    params = [t.user_attrs["parameters"] for t in study.trials if "parameters" in t.user_attrs]
    assert params and all(q["variant"] == "nullspace_p" and q["nullspace_p"] in (0.01, 0.2) for q in params)
    assert all(0.05 <= q["false_refusal_strength"] <= 0.3 for q in params)
    out = engine.export(cfg, path, 1, tmp_path / fmt, fmt=fmt)
    meta = json.loads((out / "big_brother_export.json").read_text())
    assert meta["verification"]["passed"] and meta["verification"]["weights"]["passed"]
    if fmt == "adapter":
        assert json.loads((out / "adapter_config.json").read_text())["r"] == 2
        from safetensors.torch import load_file

        w = load_file(str(out / "adapter_model.safetensors"))
        Bs = [t for k, t in w.items() if "lora_B" in k]
        assert all(t.shape[1] == 2 for t in Bs) and any(t[:, 1].abs().sum() > 0 for t in Bs)
