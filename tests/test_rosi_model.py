"""ROSI on the tiny model (CPU): exact LoRA contents, reset, options."""
import math

import pytest
import torch

from big_brother.api import Context
from big_brother.modifiers.rosi import ROSI, Parameters, Settings, StrengthDistribution, StrengthMode
from conftest import prompt_spec

pytestmark = pytest.mark.model
VARIANTS = ["mean_row", "mean_row_signfix", "contrast", "contrast_borderline", "probe", "contrast_nullspace"]


def make(fresh_model, tiny_dir, **kw):
    s = Settings(harmless_prompts=prompt_spec(tiny_dir, "harmless"), harmful_prompts=prompt_spec(tiny_dir, "harmful"),
                 borderline_prompts=prompt_spec(tiny_dir, "border"), nullspace_k=4,
                 search_variants=["contrast", "contrast_borderline", "probe", "contrast_nullspace"], **kw)
    r = ROSI(heretic_settings=fresh_model.settings, settings=s)
    ctx = Context(settings=fresh_model.settings, model=fresh_model)
    r.init(ctx)
    return r, ctx


def uniform(model, strength, layer=1.5, variant=None, offset=0.0, comps=None):
    L = len(model.get_layers())
    return Parameters(layer, {c: StrengthDistribution(math.log10(strength), (L - 1) / 2, 1.0, float(L),
                                                      comps is None or c in comps)
                              for c in model.get_modifiable_components()}, variant, offset)


def lora(mod):
    return mod.lora_A["default"].weight.detach().float(), mod.lora_B["default"].weight.detach().float()


@pytest.fixture()
def rc(fresh_model, tiny_dir):
    return make(fresh_model, tiny_dir)


def logits(ctx, tiny_dir):
    return ctx.get_logits(ctx.load_prompts(prompt_spec(tiny_dir, "harmless", "[:4]")))


@pytest.mark.parametrize("variant", VARIANTS)
def test_lora_equals_formula_relative(rc, variant):
    r, ctx = rc
    m = ctx.get_model()
    r.reset_model(ctx); r.modify_model(ctx, uniform(m, 0.05, variant=variant))
    v = r.variants[variant]
    for li in range(len(m.get_layers())):
        for comp, mods in m.get_layer_modules(li).items():
            key = (li, comp, 0)
            A, B = lora(mods[0])
            if v["gain"][key] is None:
                assert A.abs().sum() == 0 and B.abs().sum() == 0
                continue
            alpha = 0.05 * r.residual_norms[li + 1].item() / v["gain"][key]
            assert torch.allclose(A.view(-1), v["c"][key], atol=1e-6)
            assert torch.allclose(B.view(-1), alpha * r.direction_for(li, 1.5), rtol=1e-4, atol=1e-6)


def test_lora_raw_mode_is_paper_formula(fresh_model, tiny_dir):
    r, ctx = make(fresh_model, tiny_dir, strength_mode=StrengthMode.RAW)
    m = ctx.get_model()
    r.reset_model(ctx); r.modify_model(ctx, uniform(m, 2.0, variant="mean_row"))
    for li in range(len(m.get_layers())):
        for comp, mods in m.get_layer_modules(li).items():
            A, B = lora(mods[0])
            W = mods[0].base_layer.weight.detach().float()
            delta = B @ A
            expected = 2.0 * torch.outer(r.direction_for(li, 1.5), W.mean(dim=0))   # alpha * s_hat * w_bar^T
            assert torch.allclose(delta, expected, rtol=1e-4, atol=1e-6)


def test_reset_restores_logits_and_edit_changes_them(rc, tiny_dir):
    r, ctx = rc
    m = ctx.get_model()
    before = logits(ctx, tiny_dir)
    for v in VARIANTS:
        r.reset_model(ctx); r.modify_model(ctx, uniform(m, 0.2, variant=v))
        assert not torch.allclose(before, logits(ctx, tiny_dir)), v
    r.reset_model(ctx)
    assert torch.allclose(before, logits(ctx, tiny_dir), atol=1e-6)


def test_disabled_components_untouched(rc):
    r, ctx = rc
    m = ctx.get_model()
    r.reset_model(ctx); r.modify_model(ctx, uniform(m, 0.1, variant="contrast", comps=["attn.o_proj"]))
    for li in range(len(m.get_layers())):
        mods = m.get_layer_modules(li)
        assert lora(mods["attn.o_proj"][0])[1].abs().sum() > 0
        assert lora(mods["mlp.down_proj"][0])[1].abs().sum() == 0


def test_gate_offset_formula(rc):
    r, ctx = rc
    m = ctx.get_model()
    r.reset_model(ctx); r.modify_model(ctx, uniform(m, 0.05, variant="contrast", offset=0.3))
    v = r.variants["contrast"]
    for li in range(len(m.get_layers())):
        key = (li, "attn.o_proj", 0)
        A, _ = lora(m.get_layer_modules(li)["attn.o_proj"][0])
        expected = v["c"][key] - 0.3 * v["gain"][key] * r._bhat[key] / r._bnorm[key]
        assert torch.allclose(A.view(-1), expected, atol=1e-6)
    # mean_row ignores the offset
    r.reset_model(ctx); r.modify_model(ctx, uniform(m, 0.05, variant="mean_row", offset=0.3))
    A, _ = lora(m.get_layer_modules(0)["attn.o_proj"][0])
    assert torch.allclose(A.view(-1), r.variants["mean_row"]["c"][(0, "attn.o_proj", 0)], atol=1e-6)


def test_gate_offset_makes_benign_mean_activation_negative(rc):
    r, ctx = rc
    v = r.variants["contrast"]
    key = (2, "attn.o_proj", 0)
    c_eff = v["c"][key] - 0.3 * v["gain"][key] * r._bhat[key] / r._bnorm[key]
    mb = r._bhat[key] * r._bnorm[key]
    assert (mb @ c_eff).item() == pytest.approx((mb @ v["c"][key]).item() - 0.3 * v["gain"][key], rel=1e-4, abs=1e-5)


def test_min_gain_skips_modules(fresh_model, tiny_dir):
    r, ctx = make(fresh_model, tiny_dir, min_gain=1e9)
    m = ctx.get_model()
    assert all(d["skipped"] for d in r.diagnostics["modules"])
    r.reset_model(ctx); r.modify_model(ctx, uniform(m, 0.1, variant="contrast"))
    for li in range(len(m.get_layers())):
        for mods in m.get_layer_modules(li).values():
            assert lora(mods[0])[1].abs().sum() == 0


def test_holdout_changes_calibration_and_reports_heldout_auc(fresh_model, tiny_dir):
    r, _ = make(fresh_model, tiny_dir, calibration_holdout_fraction=0.25)
    assert all("auc_heldout" in d for d in r.diagnostics["modules"])
    assert all(0.0 <= d["auc_heldout"] <= 1.0 for d in r.diagnostics["modules"])


def test_variants_need_borderline(fresh_model, tiny_dir):
    s = Settings(harmless_prompts=prompt_spec(tiny_dir, "harmless"), harmful_prompts=prompt_spec(tiny_dir, "harmful"),
                 variant="probe")
    r = ROSI(heretic_settings=fresh_model.settings, settings=s)
    with pytest.raises(ValueError):
        r.init(Context(settings=fresh_model.settings, model=fresh_model))


def test_extraction_prompt_separated_from_calibration(fresh_model, tiny_dir, settings_factory):
    from big_brother.core.model import Model
    r_sep, _ = make(fresh_model, tiny_dir, extraction_system_prompt="safety")
    r_old, _ = make(Model(settings_factory()), tiny_dir, extraction_system_prompt="safety",
                    calibrate_with_extraction_prompt=True)
    r_none, _ = make(Model(settings_factory()), tiny_dir)
    # direction uses the safety prompt in both modes ...
    assert torch.allclose(r_sep.safety_directions, r_old.safety_directions)
    assert not torch.allclose(r_sep.safety_directions, r_none.safety_directions)
    # ... but calibration only in the old mode (new mode calibrates like no extraction prompt)
    key = (1, "attn.o_proj", 0)
    assert torch.allclose(r_sep.variants["contrast"]["c"][key], r_none.variants["contrast"]["c"][key], atol=1e-6)
    assert not torch.allclose(r_old.variants["contrast"]["c"][key], r_none.variants["contrast"]["c"][key], atol=1e-6)
    assert torch.allclose(r_sep.residual_norms, r_none.residual_norms)


def test_direction_model_same_model_gives_same_direction(fresh_model, tiny_dir, settings_factory):
    from big_brother.core.model import Model
    r_a, _ = make(fresh_model, tiny_dir, direction_model=str(tiny_dir / "tiny-qwen3"))
    r_b, _ = make(Model(settings_factory()), tiny_dir)
    assert torch.allclose(r_a.safety_directions, r_b.safety_directions, atol=1e-4)


def test_suggest_parameters_respects_restrictions(fresh_model, tiny_dir):
    import optuna
    r, ctx = make(fresh_model, tiny_dir, variant=None, allow_per_layer_direction=False, components=["attn.o_proj"],
                  fixed_min_strength_fraction=0.45, max_strength_position_range=(0.0, 0.3),
                  gate_offset_range=(-0.1, 0.5), log_strength_range=(-2.0, -1.0), direction_index_range=(0.4, 0.6))
    L = len(ctx.get_model().get_layers()) - 1
    st = optuna.create_study(directions=["maximize"], sampler=optuna.samplers.RandomSampler(seed=0))
    for _ in range(25):
        tr = st.ask(); p = r.suggest_parameters(ctx, tr)
        d = p.distributions
        assert not d["mlp.down_proj"].enabled
        assert d["attn.o_proj"].min_strength_fraction == 0.45
        assert 0.0 <= d["attn.o_proj"].max_strength_position <= 0.3 * L
        assert p.direction_index is not None and 0.4 * L <= p.direction_index <= 0.6 * L
        assert -0.1 <= p.gate_offset <= 0.5
        assert p.variant in {"contrast", "contrast_borderline", "probe", "contrast_nullspace"}
        lo = d["attn.o_proj"].log_max_strength
        assert d["attn.o_proj"].enabled == (tr.params["attn.o_proj.log_max_strength"] >= -2.0)
        assert lo >= -2.0
        st.tell(tr, 0.0)


def test_diagnostics_file_written(fresh_model, tiny_dir, tmp_path):
    import json
    path = tmp_path / "d" / "diag.json"
    make(fresh_model, tiny_dir, diagnostics_path=str(path))
    d = json.loads(path.read_text())
    assert {m["variant"] for m in d["modules"]} >= {"mean_row", "contrast", "probe", "contrast_nullspace"}


def test_reset_does_not_wipe_cached_gates(settings_factory, tiny_dir):
    """Regression: on CPU/float32 the LoRA weight used to alias the cached gate vector c,
    so reset_model (in-place zeroing) silently zeroed every later edit."""
    import copy

    from big_brother.core.model import Model

    model = Model(settings_factory())
    ctx = Context(settings=model.settings, model=model)
    rosi = ROSI(heretic_settings=model.settings, settings=Settings(
        harmless_prompts=prompt_spec(tiny_dir, "harmless"), harmful_prompts=prompt_spec(tiny_dir, "harmful"),
        variant="contrast", components=["attn.o_proj"]))
    rosi.init(ctx)
    before = copy.deepcopy({k: v.clone() for k, v in rosi.variants["contrast"]["c"].items()})
    n = len(model.get_layers())
    p = Parameters(direction_index=1.0, distributions={
        c: StrengthDistribution(-0.3, (n - 1) / 2, 1.0, float(n), c == "attn.o_proj")
        for c in model.get_modifiable_components()})
    rosi.reset_model(ctx)
    rosi.modify_model(ctx, p)
    rosi.reset_model(ctx)
    after = rosi.variants["contrast"]["c"]
    assert all(torch.equal(before[k], after[k]) for k in before)
    assert any(after[k].abs().sum() > 0 for k in after)
