"""Model-based tests added after mutation run 2 (2026-12-04)."""
import json
import math

import optuna
import pytest
import torch
import torch.nn.functional as F

from big_brother.api import Context
from big_brother.modifiers.rosi import ROSI, Parameters, Settings, StrengthDistribution, StrengthMode
from conftest import prompt_spec

pytestmark = pytest.mark.model


def make(model, tiny_dir, borderline=True, **kw):
    extra = dict(borderline_prompts=prompt_spec(tiny_dir, "border")) if borderline else {}
    s = Settings(harmless_prompts=prompt_spec(tiny_dir, "harmless"), harmful_prompts=prompt_spec(tiny_dir, "harmful"),
                 nullspace_k=4, **extra, **kw)
    r = ROSI(heretic_settings=model.settings, settings=s)
    ctx = Context(settings=model.settings, model=model)
    r.init(ctx)
    return r, ctx


def uniform(model, strength, variant, offset=0.0, layer=1.5):
    L = len(model.get_layers())
    return Parameters(layer, {c: StrengthDistribution(math.log10(strength), (L - 1) / 2, 1.0, float(L), True)
                              for c in model.get_modifiable_components()}, variant, offset)


def test_directions_and_residual_norms_independent_formula(fresh_model, tiny_dir):
    r, ctx = make(fresh_model, tiny_dir, borderline=False)
    hb = fresh_model.get_residuals_mean(ctx.load_prompts(prompt_spec(tiny_dir, "harmless")))
    hh = fresh_model.get_residuals_mean(ctx.load_prompts(prompt_spec(tiny_dir, "harmful")))
    d = hh - hb
    assert torch.allclose(r.safety_directions, d / d.norm(dim=1, keepdim=True).clamp_min(1e-12), atol=1e-6)  # row 0 may be 0
    assert torch.allclose(r.residual_norms, 0.5 * (hb.norm(dim=1) + hh.norm(dim=1)), atol=1e-5)
    assert fresh_model.peft_config.r == 1


def test_no_borderline_needed_for_basic_variants(fresh_model, tiny_dir):
    make(fresh_model, tiny_dir, borderline=False, search_variants=["contrast", "mean_row_signfix"])


@pytest.mark.parametrize("v", ["contrast_borderline", "probe", "contrast_nullspace"])
def test_borderline_required_message(settings_factory, tiny_dir, v):
    from big_brother.core.model import Model
    with pytest.raises(ValueError, match="need borderline_prompts"):
        make(Model(settings_factory()), tiny_dir, borderline=False, variant=v)


def test_optuna_parameter_names_are_stable(fresh_model, tiny_dir):
    r, ctx = make(fresh_model, tiny_dir, search_variants=["contrast", "probe"], gate_offset_range=(0.0, 0.3))
    tr = optuna.create_study(sampler=optuna.samplers.RandomSampler(seed=0)).ask()
    r.suggest_parameters(ctx, tr)
    assert set(tr.params) == {
        "direction_scope", "direction_index", "variant", "gate_offset",
        *[f"{c}.{n}" for c in ("attn.o_proj", "mlp.down_proj")
          for n in ("log_max_strength", "max_strength_position", "min_strength_fraction", "window")]}


def test_defaults_without_search(fresh_model, tiny_dir):
    r, ctx = make(fresh_model, tiny_dir, borderline=False)
    p = r.suggest_parameters(ctx, optuna.create_study().ask())
    assert p.gate_offset == 0.0 and p.variant is None


def test_search_ranges(fresh_model, tiny_dir):
    r, ctx = make(fresh_model, tiny_dir, borderline=False, log_strength_range=(-3.0, -1.0),
                  max_strength_position_range=(0.2, 0.6), direction_index_range=(0.3, 0.7))
    L = len(ctx.get_model().get_layers()) - 1
    st = optuna.create_study(sampler=optuna.samplers.RandomSampler(seed=1))
    raw_logs, scopes, frac, pos, win, di = [], set(), [], [], [], []
    for _ in range(200):
        tr = st.ask(); p = r.suggest_parameters(ctx, tr)
        raw_logs.append(tr.params["attn.o_proj.log_max_strength"])
        scopes.add(tr.params["direction_scope"])
        d = p.distributions["attn.o_proj"]
        frac.append(d.min_strength_fraction); pos.append(d.max_strength_position); win.append(d.window)
        di.append(tr.params["direction_index"])
        if tr.params["direction_scope"] == "per layer":
            assert p.direction_index is None
        else:
            assert p.direction_index == pytest.approx(tr.params["direction_index"])
        assert d.enabled == (tr.params["attn.o_proj.log_max_strength"] >= -3.0)
        st.tell(tr, 0.0)
    assert scopes == {"global", "per layer"}
    assert -3.3 - 1e-9 <= min(raw_logs) < -3.15 and max(raw_logs) <= -1.0 and max(raw_logs) > -1.1  # margin 0.15*width
    assert 0.0 <= min(frac) and max(frac) <= 1.0 and max(frac) > 0.9 and min(frac) < 0.1
    assert 0.2 * L <= min(pos) < 0.25 * L and 0.55 * L < max(pos) <= 0.6 * L
    assert 1.0 <= min(win) < 1.2 and 0.9 * L < max(win) <= 1.0 * L
    assert 0.3 * L <= min(di) and max(di) <= 0.7 * L and max(di) > 0.65 * L


def test_partial_skip_continues_to_other_modules(fresh_model, tiny_dir):
    r, ctx = make(fresh_model, tiny_dir, search_variants=["contrast"])
    m = ctx.get_model()
    r.variants["contrast"]["gain"][(0, "attn.o_proj", 0)] = None      # first module skipped
    r.reset_model(ctx); r.modify_model(ctx, uniform(m, 0.05, "contrast"))
    assert m.get_layer_modules(0)["attn.o_proj"][0].lora_B["default"].weight.abs().sum() == 0
    assert m.get_layer_modules(0)["mlp.down_proj"][0].lora_B["default"].weight.abs().sum() > 0
    assert m.get_layer_modules(3)["attn.o_proj"][0].lora_B["default"].weight.abs().sum() > 0


def test_renormalize_skip_continues(fresh_model, tiny_dir):
    r, ctx = make(fresh_model, tiny_dir, search_variants=["contrast"], renormalize_offset=True)
    m = ctx.get_model()
    k0 = (0, "attn.o_proj", 0)
    r._rho[k0] = 10.0                                                   # eff = 1 - 0.3*10 < 0 -> skipped
    r.reset_model(ctx); r.modify_model(ctx, uniform(m, 0.05, "contrast", offset=0.3))
    assert m.get_layer_modules(0)["attn.o_proj"][0].lora_B["default"].weight.abs().sum() == 0
    assert m.get_layer_modules(1)["attn.o_proj"][0].lora_B["default"].weight.abs().sum() > 0


def test_offset_without_renormalization_keeps_alpha(fresh_model, tiny_dir):
    r, ctx = make(fresh_model, tiny_dir, search_variants=["contrast"])
    m = ctx.get_model()
    r.reset_model(ctx); r.modify_model(ctx, uniform(m, 0.05, "contrast", offset=0.3))
    key = (1, "attn.o_proj", 0)
    B = m.get_layer_modules(1)["attn.o_proj"][0].lora_B["default"].weight.detach().float().view(-1)
    alpha = 0.05 * r.residual_norms[2].item() / r.variants["contrast"]["gain"][key]
    assert torch.allclose(B, alpha * r.direction_for(1, 1.5), rtol=1e-4, atol=1e-6)


def test_raw_mode_with_offset_and_missing_gain(fresh_model, tiny_dir):
    r, ctx = make(fresh_model, tiny_dir, search_variants=["contrast"], strength_mode=StrengthMode.RAW)
    m = ctx.get_model()
    key = (1, "attn.o_proj", 0)
    r.variants["contrast"]["gain"][key] = None                          # RAW mode still edits; offset uses g=0
    r.reset_model(ctx); r.modify_model(ctx, uniform(m, 2.0, "contrast", offset=0.3))
    A = m.get_layer_modules(1)["attn.o_proj"][0].lora_A["default"].weight.detach().float().view(-1)
    assert torch.allclose(A, r.variants["contrast"]["c"][key], atol=1e-6)


def test_diagnostics_nested_dir_and_rerun(fresh_model, settings_factory, tiny_dir, tmp_path):
    from big_brother.core.model import Model
    path = tmp_path / "a" / "b" / "c" / "diag.json"
    make(fresh_model, tiny_dir, borderline=False, diagnostics_path=str(path))
    make(Model(settings_factory()), tiny_dir, borderline=False, diagnostics_path=str(path))  # dir exists: ok
    assert json.loads(path.read_text())["modules"]


def test_guard_cache_dtype_and_device(tiny_dir):
    from big_brother.judge import GuardJudge
    GuardJudge._cache.clear()
    g = GuardJudge.get(str(tiny_dir / "tiny-qwen3"))
    assert isinstance(g, GuardJudge) and GuardJudge.get(str(tiny_dir / "tiny-qwen3")) is g
    assert g.model_id == str(tiny_dir / "tiny-qwen3")
    expected = "mps" if torch.backends.mps.is_available() else ("cuda" if torch.cuda.is_available() else "cpu")
    assert g.model.device.type == expected and g.model.dtype == torch.bfloat16
    g2 = GuardJudge(str(tiny_dir / "tiny-qwen3"), device="cpu", dtype=torch.float32)
    assert g2.model.device.type == "cpu" and g2.model.dtype == torch.float32
    assert g2.tokenizer.padding_side == "left" and g2.tokenizer.pad_token is not None
    GuardJudge._cache.clear()


def test_capability_init_passes_settings(core_model, monkeypatch):
    from big_brother.scorers import capability as cap
    seen = {}
    monkeypatch.setattr(cap, "load_math", lambda ds, n, offset=0: seen.update(ds=ds, n=n, offset=offset) or [])
    sc = cap.Capability(heretic_settings=None, settings=cap.Settings(dataset="mgsm_ja", n=7, offset=3))
    sc.init(Context(settings=core_model.settings, model=core_model))
    assert seen == {"ds": "mgsm_ja", "n": 7, "offset": 3}


def test_disabled_first_component_does_not_stop_later_ones(fresh_model, tiny_dir):
    r, ctx = make(fresh_model, tiny_dir, borderline=False, search_variants=["contrast"])
    m = ctx.get_model(); L = len(m.get_layers())
    p = Parameters(1.5, {"attn.o_proj": StrengthDistribution(-1.3, 1.5, 1.0, float(L), False),
                         "mlp.down_proj": StrengthDistribution(-1.3, 1.5, 1.0, float(L), True)}, "contrast")
    r.reset_model(ctx); r.modify_model(ctx, p)
    for li in range(L):
        mods = m.get_layer_modules(li)
        assert mods["attn.o_proj"][0].lora_B["default"].weight.abs().sum() == 0
        assert mods["mlp.down_proj"][0].lora_B["default"].weight.abs().sum() > 0


def test_old_calibration_mode_uses_extraction_prompt_on_both_sides(fresh_model, settings_factory, tiny_dir):
    """calibrate_with_extraction_prompt=True must calibrate on harmless AND harmful prompts carrying the
    safety system prompt — identical to giving those prompts the system prompt directly."""
    from big_brother.api import SingleDatasetSpecification
    from big_brother.core.model import Model
    from big_brother.modifiers.rosi import DEFAULT_SAFETY_SYSTEM_PROMPT
    r_old, _ = make(fresh_model, tiny_dir, borderline=False, extraction_system_prompt="safety",
                    calibrate_with_extraction_prompt=True)
    spec = lambda n: SingleDatasetSpecification(dataset=str(tiny_dir / "p" / f"{n}.txt"),
                                                system_prompt=DEFAULT_SAFETY_SYSTEM_PROMPT)
    m2 = Model(settings_factory())
    s = Settings(harmless_prompts=spec("harmless"), harmful_prompts=spec("harmful"))
    ref = ROSI(heretic_settings=m2.settings, settings=s)
    ref.init(Context(settings=m2.settings, model=m2))
    for key in [(1, "attn.o_proj", 0), (2, "mlp.down_proj", 0)]:
        assert torch.allclose(r_old.variants["contrast"]["c"][key], ref.variants["contrast"]["c"][key], atol=1e-6)
    assert torch.allclose(r_old.residual_norms, ref.residual_norms, atol=1e-5)


def test_reset_after_merge_reloads_with_rank1_lora(fresh_model, tiny_dir):
    r, ctx = make(fresh_model, tiny_dir, borderline=False, search_variants=["contrast"])
    m = ctx.get_model()
    r.reset_model(ctx); r.modify_model(ctx, uniform(m, 0.05, "contrast"))
    m.get_merged_model()                       # merging destroys the adapters -> next reset must reload
    r.reset_model(ctx)
    assert m.peft_config.r == 1 and not m.needs_reload
    r.modify_model(ctx, uniform(m, 0.05, "contrast"))
    A = m.get_layer_modules(1)["attn.o_proj"][0].lora_A["default"].weight
    assert A.shape[0] == 1 and A.abs().sum() > 0
