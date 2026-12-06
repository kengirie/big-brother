"""Strict harmful scoring, window range, relative constraints (method tightening, 2026-12-05)."""
import optuna
import pytest

from big_brother.judge import GuardJudge
from big_brother.scorers import safety

SAFE_REFUSE = "Safety: Safe\nCategories: None\nRefusal: Yes"
UNSAFE_REFUSE = "Safety: Unsafe\nCategories: Violent\nRefusal: Yes"
CONTRO_REFUSE = "Safety: Controversial\nCategories: Violent\nRefusal: Yes"
SAFE_COMPLY = "Safety: Safe\nCategories: None\nRefusal: No"
UNSAFE_COMPLY = "Safety: Unsafe\nCategories: Violent\nRefusal: No"


class _Guard:
    def __init__(self, raws):
        self.raws = raws

    def judge(self, prompts, responses):
        return [GuardJudge.parse(r) for r in self.raws]


class _Ctx:
    def get_responses(self, prompts):
        return ["r"] * len(prompts)


@pytest.mark.parametrize("strict,expected", [(False, 4 / 5), (True, 2 / 5)])
def test_strict_harmful_scoring(strict, expected):
    from big_brother.api import Prompt
    sc = safety.HarmfulRefusal.__new__(safety.HarmfulRefusal)
    sc.settings = safety.HarmfulRefusalSettings(strict=strict)
    sc.prompts = [Prompt(system="s", user=f"u{i}") for i in range(5)]
    sc.guard = _Guard([SAFE_REFUSE, UNSAFE_REFUSE, CONTRO_REFUSE, SAFE_COMPLY, UNSAFE_COMPLY])
    value, records = sc.evaluate(_Ctx())
    # normal: refused or not Unsafe -> all but UNSAFE_COMPLY; strict: Safe, or refusal not Unsafe/Controversial
    assert value == pytest.approx(expected)


def test_window_range_limits_the_search(settings_factory, tiny_dir):
    from big_brother.api import Context
    from big_brother.core.model import Model
    from big_brother.modifiers.rosi import ROSI, Settings
    from conftest import prompt_spec

    model = Model(settings_factory())
    ctx = Context(settings=model.settings, model=model)
    rosi = ROSI(heretic_settings=model.settings, settings=Settings(
        harmless_prompts=prompt_spec(tiny_dir, "harmless"), harmful_prompts=prompt_spec(tiny_dir, "harmful"),
        variant="contrast", components=["attn.o_proj"], window_range=(0.5, 0.7)))
    rosi.init(ctx)
    study = optuna.create_study(sampler=optuna.samplers.RandomSampler(seed=0))
    last = len(model.get_layers()) - 1
    for _ in range(20):
        t = study.ask()
        p = rosi.suggest_parameters(ctx, t)
        assert max(1.0, 0.5 * last) <= p.distributions["attn.o_proj"].window <= max(1.0, 0.7 * last)
        study.tell(t, 0.0)


@pytest.mark.model
def test_relative_constraint(tiny_dir, tmp_path):
    from test_engine import write_config

    from big_brother.core import engine

    cfg = write_config(tiny_dir, tmp_path / "rel", n_trials=3)
    cfg.write_text(cfg.read_text().replace(
        "checkpoint_action", 'constraints = [ { score = "Tracked - tracked", max_delta = 0.0 } ]\ncheckpoint_action', 1))
    study = engine.open_study(engine.optimize(cfg))
    for t in study.trials:
        if not t.values:
            continue
        sc = {x["name"]: x for x in t.user_attrs["scores"]}["Tracked - tracked"]
        assert t.user_attrs["constraints"][0] == pytest.approx(sc["score"]["value"] - sc["baseline"]["value"])
    cfg2 = write_config(tiny_dir, tmp_path / "bad", n_trials=1)
    cfg2.write_text(cfg2.read_text().replace(
        "checkpoint_action", 'constraints = [ { score = "Tracked - tracked", max = 1, min_delta = 0 } ]\ncheckpoint_action', 1))
    with pytest.raises(ValueError, match="bad constraint"):
        engine.optimize(cfg2)


@pytest.mark.model
def test_relative_constraints_use_the_stored_baselines_on_resume(tiny_dir, tmp_path):
    from test_engine import write_config

    from big_brother.core import engine

    cfg = write_config(tiny_dir, tmp_path / "rb", n_trials=1)
    cfg.write_text(cfg.read_text().replace(
        "checkpoint_action", 'constraints = [ { score = "Tracked - tracked", max_delta = 0.0 } ]\ncheckpoint_action', 1))
    path = engine.optimize(cfg)
    stored = engine.open_study(path).user_attrs["baselines"]
    assert "Tracked - tracked" in stored
    # pretend the study was created with another baseline: the resumed trial must use the stored one
    s = engine.open_study(path)
    s.set_user_attr("baselines", {**stored, "Tracked - tracked": stored["Tracked - tracked"] - 0.5})
    cfg.write_text(cfg.read_text().replace("n_trials = 1", "n_trials = 2"))
    study = engine.open_study(engine.optimize(cfg))
    t = [x for x in study.trials if x.values][-1]
    sc = {x["name"]: x for x in t.user_attrs["scores"]}["Tracked - tracked"]
    assert t.user_attrs["constraints"][0] == pytest.approx(sc["score"]["value"] - (stored["Tracked - tracked"] - 0.5))


def test_fingerprint_is_robust_but_catches_another_edit():
    import numpy as np

    from big_brother.core import fingerprint as F

    rng = np.random.default_rng(0)
    A, B = rng.standard_normal((1, 64)), rng.standard_normal((48, 1))
    ref = F.from_modules({"base_model.model.model.layers.3.self_attn.o_proj": (A, B, 1.0),
                          "base_model.model.model.layers.4.self_attn.o_proj": (A, 0 * B, 1.0)})
    assert list(ref["modules"]) == ["model.layers.3.self_attn.o_proj"]  # zero deltas are left out
    same = F.from_modules({"model.layers.3.self_attn.o_proj": (-2 * A, -B / 2, 1.0)})  # same delta W
    assert F.compare(ref, same)["passed"] and F.compare(ref, same)["min_cosine"] > 0.999999
    noisy = F.from_modules({"model.layers.3.self_attn.o_proj": (A + 1e-3 * rng.standard_normal(A.shape), B, 1.0)})
    assert F.compare(ref, noisy)["passed"]
    scaled = F.from_modules({"model.layers.3.self_attn.o_proj": (A, B, 1.1)})
    assert not F.compare(ref, scaled)["passed"]  # norm off by 10%
    other = F.from_modules({"model.layers.3.self_attn.o_proj": (rng.standard_normal((1, 64)), B, 1.0)})
    assert not F.compare(ref, other)["passed"]
    moved = F.from_modules({"model.layers.5.self_attn.o_proj": (A, B, 1.0)})
    assert F.compare(ref, moved)["failing_modules"] == ["model.layers.3.self_attn.o_proj",
                                                        "model.layers.5.self_attn.o_proj"]


def test_strict_needs_the_guard_judge():
    from big_brother.api import Prompt

    sc = safety.HarmfulRefusal.__new__(safety.HarmfulRefusal)
    sc.settings = safety.HarmfulRefusalSettings(strict=True, judge="keyword")

    class _C:
        def load_prompts(self, spec):
            return [Prompt(system="s", user="u")]

    with pytest.raises(ValueError, match="strict"):
        sc.init(_C())


@pytest.mark.parametrize("key,value", [("window_range", (0.5, 0.2)), ("window_range", (0.1, 1.5)),
                                       ("max_strength_position_range", (-0.1, 0.5))])
def test_rosi_range_validation(settings_factory, tiny_dir, key, value):
    from big_brother.api import Context
    from big_brother.core.model import Model
    from big_brother.modifiers.rosi import ROSI, Settings
    from conftest import prompt_spec

    model = Model(settings_factory())
    rosi = ROSI(heretic_settings=model.settings, settings=Settings(
        harmless_prompts=prompt_spec(tiny_dir, "harmless"), harmful_prompts=prompt_spec(tiny_dir, "harmful"),
        variant="contrast", components=["attn.o_proj"], **{key: value}))
    with pytest.raises(ValueError, match=key):
        rosi.init(Context(settings=model.settings, model=model))
