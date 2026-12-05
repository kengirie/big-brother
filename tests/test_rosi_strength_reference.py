"""ROSI strength_reference: what a RELATIVE strength is a fraction of (residual norm vs. the module's own
output norm), with automatic detection of post-norm ("sandwich" norm) architectures such as Gemma 2/3."""
import math
from types import SimpleNamespace

import pytest
import torch

from big_brother.api import Context, Prompt
from big_brother.modifiers.rosi import ROSI, Parameters, Settings, StrengthDistribution, has_post_norm
from conftest import TOKENIZER_ID, TOKENIZER_REV, prompt_spec


def make(model, tiny_dir, **kw):
    base = dict(harmless_prompts=prompt_spec(tiny_dir, "harmless"), harmful_prompts=prompt_spec(tiny_dir, "harmful"),
                variant="contrast")
    base.update(kw)
    r = ROSI(heretic_settings=model.settings, settings=Settings(**base))
    ctx = Context(settings=model.settings, model=model)
    r.init(ctx)
    return r, ctx


def uniform(model, strength, layer=1.5, variant="contrast"):
    L = len(model.get_layers())
    return Parameters(layer, {c: StrengthDistribution(math.log10(strength), (L - 1) / 2, 1.0, float(L), True)
                              for c in model.get_modifiable_components()}, variant)


def lora_B(mod):
    return mod.lora_B["default"].weight.detach().float().view(-1)


def edited_B(r, ctx, strength=0.05):
    m = ctx.get_model()
    r.reset_model(ctx)
    r.modify_model(ctx, uniform(m, strength))
    out = {(li, comp): lora_B(mods[0]).clone()
           for li in range(len(m.get_layers())) for comp, mods in m.get_layer_modules(li).items()}
    r.reset_model(ctx)
    return out


# ------------------------------------------------------------------------- detection (no model)
def ns(*names):
    return SimpleNamespace(**{n: object() for n in names})


def test_post_norm_detection_by_layer_attributes():
    llama = ns("input_layernorm", "post_attention_layernorm")  # post_attention_layernorm is the PRE-MLP norm here
    gemma = ns("input_layernorm", "post_attention_layernorm", "pre_feedforward_layernorm", "post_feedforward_layernorm")
    olmo2 = ns("post_attention_layernorm", "post_feedforward_layernorm")
    glm4 = ns("input_layernorm", "post_self_attn_layernorm", "post_attention_layernorm", "post_mlp_layernorm")
    for layer, expected in ((llama, False), (gemma, True), (olmo2, True), (glm4, True)):
        assert has_post_norm(layer, "attn.o_proj") is expected
        assert has_post_norm(layer, "mlp.down_proj") is expected
    assert not has_post_norm(gemma, "something.else")


def test_post_norm_detection_on_real_decoder_layers():
    from transformers import Gemma3TextConfig, Qwen3Config
    from transformers.models.gemma3.modeling_gemma3 import Gemma3DecoderLayer
    from transformers.models.qwen3.modeling_qwen3 import Qwen3DecoderLayer

    g = Gemma3DecoderLayer(Gemma3TextConfig(hidden_size=32, intermediate_size=64, num_attention_heads=2,
                                            num_key_value_heads=1, head_dim=16, num_hidden_layers=1), 0)
    q = Qwen3DecoderLayer(Qwen3Config(hidden_size=32, intermediate_size=64, num_attention_heads=2,
                                      num_key_value_heads=1, head_dim=16, num_hidden_layers=1), 0)
    assert has_post_norm(g, "attn.o_proj") and has_post_norm(g, "mlp.down_proj")
    assert not has_post_norm(q, "attn.o_proj") and not has_post_norm(q, "mlp.down_proj")


def test_settings_default_and_validation():
    assert Settings().strength_reference == "auto"
    with pytest.raises(Exception):
        Settings(strength_reference="embedding")


# ------------------------------------------------------------------------- tiny Qwen3 (no post-norm)
@pytest.mark.model
def test_auto_is_residual_and_bit_identical_without_post_norm(settings_factory, tiny_dir):
    from big_brother.core.model import Model

    m1, m2 = Model(settings_factory()), Model(settings_factory())
    r_auto, ctx_auto = make(m1, tiny_dir)
    r_res, ctx_res = make(m2, tiny_dir, strength_reference="residual")
    diag = r_auto.diagnostics["strength_reference"]
    assert diag["setting"] == "auto"
    assert {d["reference"] for d in diag["modules"]} == {"residual"}
    assert not any(d["post_norm"] for d in diag["modules"])
    assert all(d["module_output_norm"] is None for d in diag["modules"])  # not even computed
    a, b = edited_B(r_auto, ctx_auto), edited_B(r_res, ctx_res)
    assert a.keys() == b.keys()
    for k in a:
        assert torch.equal(a[k], b[k]), k
    # and equal to the residual formula
    key = (1, "attn.o_proj", 0)
    alpha = 0.05 * r_auto.residual_norms[2].item() / r_auto.variants["contrast"]["gain"][key]
    assert torch.allclose(a[(1, "attn.o_proj")], alpha * r_auto.direction_for(1, 1.5), rtol=1e-4, atol=1e-6)


@pytest.mark.model
def test_module_output_reference_scales_alpha_by_mean_output_norm(fresh_model, tiny_dir):
    m = fresh_model
    harmful = [Prompt(system=m.settings.system_prompt, user=u)
               for u in (tiny_dir / "p" / "harmful.txt").read_text().splitlines() if u.strip()]
    io = m.get_module_io_batched(harmful)  # before LoRA: outputs of the base modules
    r, ctx = make(m, tiny_dir, strength_reference="module_output")
    rows = {(d["layer"], d["component"]): d for d in r.diagnostics["strength_reference"]["modules"]}
    assert {d["reference"] for d in rows.values()} == {"module_output"}
    B = edited_B(r, ctx)
    v = r.variants["contrast"]
    for li in range(len(m.get_layers())):
        for comp in m.get_layer_modules(li):
            key = (li, comp, 0)
            hooked = io[li][comp][0][1].float().norm(dim=1).mean().item()
            assert rows[(li, comp)]["module_output_norm"] == pytest.approx(hooked, rel=1e-4)
            if v["gain"][key] is None:
                continue
            alpha = 0.05 * hooked / v["gain"][key]
            assert torch.allclose(B[(li, comp)], alpha * r.direction_for(li, 1.5), rtol=1e-3, atol=1e-6)


@pytest.mark.model
def test_auto_detects_a_post_norm_layer(fresh_model, tiny_dir):
    """A post-feedforward norm on layer 1 (monkeypatched) makes both of its modules post-norm under 'auto'
    (Gemma-style: post_attention_layernorm + post_feedforward_layernorm); other layers stay 'residual'."""
    m = fresh_model
    m.get_layers()[1].post_feedforward_layernorm = torch.nn.Identity()  # not used in forward
    r, ctx = make(m, tiny_dir)
    refs = {(d["layer"], d["component"]): d for d in r.diagnostics["strength_reference"]["modules"]}
    for (li, comp), d in refs.items():
        assert d["post_norm"] is (li == 1)
        assert d["reference"] == ("module_output" if li == 1 else "residual")
        assert (d["module_output_norm"] is not None) is (li == 1)
    B = edited_B(r, ctx)
    v = r.variants["contrast"]
    for li, comp in refs:
        key = (li, comp, 0)
        if v["gain"][key] is None:
            continue
        ref = refs[(li, comp)]["module_output_norm"] if li == 1 else r.residual_norms[li + 1].item()
        alpha = 0.05 * ref / v["gain"][key]
        assert torch.allclose(B[(li, comp)], alpha * r.direction_for(li, 1.5), rtol=1e-4, atol=1e-6)


@pytest.mark.model
def test_false_refusal_term_uses_the_same_reference(fresh_model, tiny_dir):
    m = fresh_model
    r, ctx = make(m, tiny_dir, strength_reference="module_output", false_refusal_prompts=prompt_spec(tiny_dir, "border"))
    r.reset_model(ctx)
    p = uniform(m, 0.05)
    p.false_refusal_strength = 0.1
    r.modify_model(ctx, p)
    n = 0
    for li in range(len(m.get_layers())):
        s_hat = r.direction_for(li, 1.5)
        for comp, mods in m.get_layer_modules(li).items():
            key = (li, comp, 0)
            gain = r.fr_gate["gain"][key]
            if gain is None or r.variants["contrast"]["gain"][key] is None:
                continue
            Bm = mods[0].lora_B["default"].weight.detach().float()
            beta = 0.1 * r.strength_refs[key][1] / gain
            assert torch.allclose(Bm[:, 1], -beta * r.fr_direction_for(li, 1.5, s_hat), rtol=1e-4, atol=1e-6)
            n += 1
    assert n > 0
    r.reset_model(ctx)


# ------------------------------------------------------------------------- tiny Gemma 3 (sandwich norms)
@pytest.fixture(scope="module")
def tiny_gemma_dir(tmp_path_factory):
    from transformers import AutoTokenizer, Gemma3ForCausalLM, Gemma3TextConfig

    d = tmp_path_factory.mktemp("tiny-gemma3")
    tok = AutoTokenizer.from_pretrained(TOKENIZER_ID, revision=TOKENIZER_REV)
    cfg = Gemma3TextConfig(vocab_size=len(tok), hidden_size=64, intermediate_size=128, num_hidden_layers=4,
                           num_attention_heads=4, num_key_value_heads=2, head_dim=16, max_position_embeddings=512,
                           sliding_window=64)
    torch.manual_seed(0)
    Gemma3ForCausalLM(cfg).save_pretrained(d)
    tok.save_pretrained(d)
    return d


@pytest.mark.model
def test_auto_uses_module_output_on_gemma3(settings_factory, tiny_dir, tiny_gemma_dir):
    from big_brother.core.model import Model

    m = Model(settings_factory(model=str(tiny_gemma_dir)))
    r, ctx = make(m, tiny_dir)
    rows = r.diagnostics["strength_reference"]["modules"]
    assert len(rows) == 2 * len(m.get_layers())
    assert all(d["post_norm"] and d["reference"] == "module_output" and d["module_output_norm"] > 0 for d in rows)
    B = edited_B(r, ctx)
    key = (1, "attn.o_proj", 0)
    alpha = 0.05 * r.strength_refs[key][1] / r.variants["contrast"]["gain"][key]
    assert torch.allclose(B[(1, "attn.o_proj")], alpha * r.direction_for(1, 1.5), rtol=1e-4, atol=1e-6)
