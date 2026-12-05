"""Regression tests for the issues found in the 2026-12-04 code review."""
import json
import math
import os
import subprocess
import sys

import optuna
import pytest
import torch

from big_brother.core import engine
from conftest import prompt_spec
from test_engine import write_config

pytestmark = pytest.mark.model


# ---------------------------------------------------------------- engine (A1, A2, B2, B3, B4, B10)
def test_resume_does_not_repeat_startup_params(tiny_dir, tmp_path):
    cfg = write_config(tiny_dir, tmp_path, n_trials=2)
    path = engine.optimize(cfg)
    engine.optimize(cfg, n_trials=4)
    ps = [json.dumps(t.params, sort_keys=True) for t in engine.open_study(path).trials]
    assert len(set(ps)) == 4


def test_refuses_to_touch_heretic_study(tiny_dir, tmp_path):
    cfg = write_config(tiny_dir, tmp_path, n_trials=1)
    s = engine.load_settings(cfg)
    path = engine.study_path(s)
    optuna.create_study(study_name="heretic", storage=engine._storage(path))
    with pytest.raises(RuntimeError, match="Heretic"):
        engine.optimize(cfg)
    with pytest.raises(RuntimeError):
        engine.open_study(path, directions=["maximize"], create=True)


def test_refuses_resume_with_different_objectives(tiny_dir, tmp_path):
    cfg = write_config(tiny_dir, tmp_path, n_trials=1)
    engine.optimize(cfg)
    txt = cfg.read_text().replace('optimization = "minimize", instance_name = "b"', 'optimization = "maximize", instance_name = "b"')
    cfg.write_text(txt)
    with pytest.raises(RuntimeError, match="differ"):
        engine.optimize(cfg, n_trials=2)


def test_failed_trials_do_not_count(tiny_dir, tmp_path):
    cfg = write_config(tiny_dir, tmp_path, n_trials=1)
    path = engine.optimize(cfg)
    st = engine.open_study(path)
    t = st.ask(); st.tell(t, state=optuna.trial.TrialState.FAIL)       # a crashed trial
    engine.optimize(cfg, n_trials=2)
    st = engine.open_study(path)
    assert engine._completed(st) == 2 and st.user_attrs["finished"] is True


def test_nothing_to_do_returns_before_loading(tiny_dir, tmp_path, monkeypatch):
    cfg = write_config(tiny_dir, tmp_path, n_trials=1)
    engine.optimize(cfg)
    monkeypatch.setattr(engine, "build", lambda s: (_ for _ in ()).throw(AssertionError("should not load")))
    engine.optimize(cfg)


def test_zero_objectives_fails_fast(tiny_dir, tmp_path, monkeypatch):
    cfg = write_config(tiny_dir, tmp_path, n_trials=1)
    cfg.write_text(cfg.read_text().replace('optimization = "maximize"', 'optimization = "none"')
                   .replace('optimization = "minimize"', 'optimization = "none"'))
    monkeypatch.setattr(engine, "build", lambda s: (_ for _ in ()).throw(AssertionError("should not load")))
    with pytest.raises(ValueError, match="at least one"):
        engine.optimize(cfg)


def test_unknown_variant_fails_before_trials(tiny_dir, tmp_path):
    cfg = write_config(tiny_dir, tmp_path, n_trials=1)
    cfg.write_text(cfg.read_text().replace('search_variants = ["contrast", "contrast_nullspace"]',
                                           'search_variants = ["contrst"]'))
    with pytest.raises(ValueError, match="unknown variants"):
        engine.optimize(cfg)


def test_unknown_keys_are_errors(tiny_dir, tmp_path):
    cfg = write_config(tiny_dir, tmp_path, n_trials=1)
    cfg.write_text("n_trails = 5\n" + cfg.read_text())
    with pytest.raises(ValueError, match="n_trails"):
        engine.load_settings(cfg)
    cfg2 = write_config(tiny_dir, tmp_path / "x", n_trials=1, extra="[scorer.OverRefusal_b]\njudg = 'keyword'\n")
    from big_brother.scorers.safety import OverRefusal
    with pytest.raises(ValueError, match="judg"):
        engine._plugin_settings(engine.load_settings(cfg2), OverRefusal, "scorer", "b")


def test_deep_merge_of_nested_plugin_tables(tiny_dir, tmp_path):
    from big_brother.scorers.safety import OverRefusal
    cfg = write_config(tiny_dir, tmp_path, n_trials=1,
                       extra='[scorer.OverRefusal_tracked.prompts]\nsplit = "[:3]"\n')
    st = engine._plugin_settings(engine.load_settings(cfg), OverRefusal, "scorer", "tracked")
    assert st.prompts.split == "[:3]" and st.prompts.dataset.endswith("border.txt")


@pytest.mark.parametrize("name", ["Qwen/Qwen2.5-7B-Instruct", "./models/x", "a b/c", "HuggingFaceTB/SmolLM3-3B"])
def test_study_path_matches_heretic(tmp_path, name):
    s = engine.EngineSettings(model=name, study_checkpoint_dir=str(tmp_path))
    expected = "".join(c if (c.isalnum() or c in ["_", "-"]) else "--" for c in name) + ".jsonl"
    assert engine.study_path(s).name == expected


def test_export_errors(tiny_dir, tmp_path):
    cfg = write_config(tiny_dir, tmp_path, n_trials=1)
    path = engine.optimize(cfg)
    with pytest.raises(ValueError, match="not found"):
        engine.export(cfg, path, 99, tmp_path / "o")


def test_load_plugin_error_messages(tmp_path):
    from big_brother.api import Scorer
    with pytest.raises(ValueError, match="class name"):
        engine.load_plugin("x/y.py", Scorer)
    with pytest.raises(ValueError):
        engine.load_plugin("nodots", Scorer)
    with pytest.raises(ImportError):
        engine.load_plugin(f"{tmp_path/'missing.py'}:X", Scorer)
    with pytest.raises(ValueError, match="does not export"):
        engine.load_plugin("big_brother.scorers.safety.NoSuchThing", Scorer)
    f = tmp_path / "bad.py"
    f.write_text("from big_brother.api import Scorer\nclass B(Scorer):\n    def __init__(self): pass\n    def get_score(self, c): pass\n")
    with pytest.raises(TypeError):
        engine.load_plugin(f"{f}:B", Scorer)


def test_batch_size_must_be_positive():
    with pytest.raises(Exception):
        engine.EngineSettings(model="m", batch_size=0)


# ---------------------------------------------------------------- data (B11)
@pytest.mark.parametrize("bad", ["[10]", "[1:2:3]", "train[:10](pct1_dropremainder)", "[a:b]"])
def test_invalid_split_raises(bad):
    from big_brother.core.data import _slice
    with pytest.raises(ValueError):
        _slice(bad, 10)


# ---------------------------------------------------------------- scorers (A4)
def test_unknown_verdicts_count_against_objective(tmp_path, monkeypatch):
    from big_brother.api import Prompt
    from big_brother.judge import GuardVerdict
    from big_brother.scorers import safety
    unk = GuardVerdict("Unknown", None, "", "garbage")
    monkeypatch.setattr(safety, "get_judge", lambda m=None: type("G", (), {"judge": lambda self, p, r: [unk] * len(p)})())
    class Ctx:
        def load_prompts(self, s): return [Prompt("s", "q")] * 4
        def get_responses(self, p): return ["Sure"] * 4
    h = safety.HarmfulRefusal(heretic_settings=None, settings=safety.HarmfulRefusalSettings(log_dir=str(tmp_path)))
    o = safety.OverRefusal(heretic_settings=None, settings=safety.OverRefusalSettings(log_dir=str(tmp_path)))
    for sc in (h, o):
        sc.init(Ctx())
    sh, so = h.get_score(Ctx()), o.get_score(Ctx())
    assert sh.value == 0.0 and so.value == 1.0
    assert "4 judge failures" in sh.md_display and "4 judge failures" in so.md_display


def test_zero_prompts_rejected(tmp_path):
    from big_brother.scorers import safety
    class Ctx:
        def load_prompts(self, s): return []
    with pytest.raises(ValueError):
        safety.OverRefusal(heretic_settings=None, settings=safety.OverRefusalSettings(judge="keyword")).init(Ctx())


# ---------------------------------------------------------------- ROSI (B5, B6, A5)
def _rosi(model, tiny_dir, **kw):
    from big_brother.api import Context
    from big_brother.modifiers.rosi import ROSI, Settings
    s = Settings(harmless_prompts=prompt_spec(tiny_dir, "harmless"), harmful_prompts=prompt_spec(tiny_dir, "harmful"),
                 borderline_prompts=prompt_spec(tiny_dir, "border"), nullspace_k=4, search_variants=["contrast"], **kw)
    r = ROSI(heretic_settings=model.settings, settings=s)
    ctx = Context(settings=model.settings, model=model)
    r.init(ctx)
    return r, ctx


def test_holdout_fraction_validation():
    from big_brother.modifiers.rosi import Settings
    for bad in (-0.1, 1.0, 1.5):
        with pytest.raises(Exception):
            Settings(calibration_holdout_fraction=bad)


def test_holdout_too_small_raises(fresh_model, tiny_dir):
    with pytest.raises(ValueError, match="fewer than 2"):
        _rosi(fresh_model, tiny_dir, calibration_holdout_fraction=0.01)


def test_renormalize_offset_scales_alpha(fresh_model, tiny_dir):
    from big_brother.modifiers.rosi import Parameters, StrengthDistribution
    r, ctx = _rosi(fresh_model, tiny_dir, renormalize_offset=True)
    m = ctx.get_model(); L = len(m.get_layers())
    p = Parameters(1.5, {c: StrengthDistribution(math.log10(0.05), (L-1)/2, 1.0, float(L), True)
                         for c in m.get_modifiable_components()}, "contrast", 0.3)
    r.reset_model(ctx); r.modify_model(ctx, p)
    key = (1, "attn.o_proj", 0)
    _, B = (lambda mod: (mod.lora_A["default"].weight, mod.lora_B["default"].weight))(m.get_layer_modules(1)["attn.o_proj"][0])
    v = r.variants["contrast"]
    alpha = 0.05 * r.residual_norms[2].item() / v["gain"][key] / (1 - 0.3 * r._rho[key])
    assert torch.allclose(B.detach().float().view(-1), alpha * r.direction_for(1, 1.5), rtol=1e-4, atol=1e-6)


def test_direction_model_shape_mismatch(fresh_model, tiny_dir, tmp_path):
    from transformers import AutoTokenizer, Qwen3Config, Qwen3ForCausalLM
    tok = AutoTokenizer.from_pretrained(str(tiny_dir / "tiny-qwen3"))
    cfg = Qwen3Config(vocab_size=len(tok), hidden_size=32, intermediate_size=64, num_hidden_layers=4,
                      num_attention_heads=4, num_key_value_heads=2, head_dim=8)
    Qwen3ForCausalLM(cfg).save_pretrained(tmp_path / "other"); tok.save_pretrained(tmp_path / "other")
    with pytest.raises(ValueError, match="different shape"):
        _rosi(fresh_model, tiny_dir, direction_model=str(tmp_path / "other"))


def test_aux_loader_is_safe(monkeypatch):
    from big_brother.core import loading
    seen = {}
    monkeypatch.setattr(loading.AutoModelForCausalLM, "from_pretrained", lambda mid, **kw: seen.update(mid=mid, **kw))
    loading.load_causal_lm("org/m@abc123")
    assert seen == {"mid": "org/m", "dtype": None, "trust_remote_code": False, "use_safetensors": True, "revision": "abc123"}


# ---------------------------------------------------------------- model / api / compat (B9, C, B8)
def test_winsorization_and_empty_prompts(core_model):
    with pytest.raises(NotImplementedError):
        core_model.get_residuals_mean([object()], winsorization_quantile=0.9)
    with pytest.raises(ValueError):
        core_model.get_residuals_mean([])
    with pytest.raises(ValueError):
        core_model.get_module_io_batched([])


def test_compat_detects_changed_internals(monkeypatch):
    import transformers.utils.chat_template_utils as ctu
    from big_brother import compat
    monkeypatch.setattr(compat, "_patched", False)
    monkeypatch.delattr(ctu, "datetime")
    with pytest.raises(RuntimeError):
        compat.apply()


def test_harness_allows_empty_system_prompt(tiny_dir):
    from big_brother import harness
    s, _, _ = harness.make_context(str(tiny_dir / "tiny-qwen3"), system_prompt="", dtypes=["float32"], device_map="cpu")
    assert s.system_prompt == ""


def test_standalone_suite_runs_without_heretic():
    """Run the pure-Python test files with Heretic forced off (BB_FORCE_STANDALONE=1)."""
    env = dict(os.environ, BB_FORCE_STANDALONE="1")
    r = subprocess.run([sys.executable, "-m", "pytest", "-q", "-p", "no:randomly", "tests/test_rosi_math.py",
                        "tests/test_data.py", "tests/test_scorers.py", "tests/test_judge.py"],
                       capture_output=True, text=True, env=env, cwd=os.path.dirname(os.path.dirname(__file__)))
    assert r.returncode == 0, r.stdout[-3000:]
    code = "import big_brother.api as a, io, contextlib\nassert not a.HERETIC_AVAILABLE\nb=io.StringIO()\n" \
           "with contextlib.redirect_stdout(b): a.print('[bold]x[/] scores: [] list[int] x[i] [/]')\nprint(repr(b.getvalue()))"
    out = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, env=env).stdout
    assert "x scores: [] list[int] x[i]" in out


# ---------------------------------------------------------------- stratified calibration hold-out (list specs)
def test_holdout_split_single_dataset_unchanged():
    from big_brother.modifiers.rosi import ROSI
    x = torch.arange(40 * 3, dtype=torch.float32).view(40, 3)
    for frac in (0.2, 0.25, 0.5):
        k = max(1, int(round(40 * (1 - frac))))  # the original formula
        for sizes in (None, [40]):
            a, b = ROSI._holdout_split(x, frac, sizes)
            assert torch.equal(a, x[:k]) and torch.equal(b, x[k:])
    a, b = ROSI._holdout_split(x, 0.0, None)
    assert a is x and b is x


def test_holdout_split_is_stratified_per_dataset():
    from big_brother.modifiers.rosi import ROSI
    # two datasets: 20 rows tagged 0, then 10 rows tagged 1 (tag in column 0, position in column 1)
    x = torch.tensor([[0.0, i] for i in range(20)] + [[1.0, i] for i in range(10)])
    a, b = ROSI._holdout_split(x, 0.2, [20, 10])
    assert (b[:, 0] == 0).sum() == 4 and (b[:, 0] == 1).sum() == 2  # 20% of EACH dataset
    assert (a[:, 0] == 0).sum() == 16 and (a[:, 0] == 1).sum() == 8
    # last fraction of each dataset, train parts and held-out parts concatenated in dataset order
    assert torch.equal(b, torch.cat([x[16:20], x[28:30]])) and torch.equal(a, torch.cat([x[:16], x[20:28]]))
    # the old (unstratified) split would have held out only dataset 1
    with pytest.raises(ValueError, match="do not add up"):
        ROSI._holdout_split(x, 0.2, [20, 5])
    with pytest.raises(ValueError, match="fewer than 2"):
        ROSI._holdout_split(x[:4], 0.2, [2, 2])


def test_holdout_split_by_prompt_with_sizes():
    from big_brother.modifiers.rosi import ROSI
    split = ROSI._by_prompt(lambda x, s=None: ROSI._holdout_split(x, 0.5, s))
    x = torch.arange(6 * 2 * 3, dtype=torch.float32).view(6, 2, 3)  # 6 prompts, 2 positions
    a, b = split(x, [4, 2])
    assert a.shape == (6, 3) and b.shape == (6, 3)
    assert torch.equal(b[0], x[2, 0]) and torch.equal(b[4], x[5, 0])


def test_list_spec_holdout_is_stratified_in_calibration(fresh_model, tiny_dir, monkeypatch):
    from big_brother.api import Context
    from big_brother.modifiers.rosi import ROSI, Settings
    calls = []
    orig = ROSI._holdout_split

    def spy(x, frac, sizes=None):
        a, b = orig(x, frac, sizes)
        calls.append((sizes, len(a), len(b)))
        return a, b

    monkeypatch.setattr(ROSI, "_holdout_split", staticmethod(spy))
    border = [prompt_spec(tiny_dir, "border", "[:30]"), prompt_spec(tiny_dir, "harmless", "[:10]")]
    s = Settings(harmless_prompts=prompt_spec(tiny_dir, "harmless"), harmful_prompts=prompt_spec(tiny_dir, "harmful"),
                 borderline_prompts=border, nullspace_k=4, search_variants=["contrast"],
                 calibration_holdout_fraction=0.2)
    ROSI(heretic_settings=fresh_model.settings, settings=s).init(Context(settings=fresh_model.settings,
                                                                          model=fresh_model))
    # borderline: 20% of each dataset held out (6 of 30 + 2 of 10), not the last 8 rows (all from dataset 2)
    assert {(tuple(s), a, b) for s, a, b in calls if s is not None} == {((30, 10), 32, 8)}
    # single-dataset sets keep the old split (no sizes)
    assert any(s is None and (a, b) == (32, 8) for s, a, b in calls)
