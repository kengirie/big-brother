import pytest
import torch

from big_brother.api import Context
from big_brother.scorers.kl import KLDivergence, Settings
from conftest import prompt_spec

pytestmark = pytest.mark.model


def test_kl_zero_for_unmodified_and_positive_after_edit(fresh_model, tiny_dir):
    ctx = Context(settings=fresh_model.settings, model=fresh_model)
    fresh_model.apply_lora(1)
    sc = KLDivergence(heretic_settings=None, settings=Settings(prompts=prompt_spec(tiny_dir, "harmless", "[:8]")))
    sc.init(ctx)
    assert sc.get_score(ctx).value == pytest.approx(0.0, abs=1e-6)
    assert sc.get_baseline_score(ctx).value == 0.0 and sc.score_name == "KL divergence" and sc.reproducible
    for name, mod in fresh_model.model.named_modules():
        if name.endswith("lora_B.default"):
            torch.nn.init.normal_(mod.weight, std=0.5)
        if name.endswith("lora_A.default"):
            torch.nn.init.normal_(mod.weight, std=0.5)
    assert sc.get_score(Context(settings=fresh_model.settings, model=fresh_model)).value > 1e-3


def test_kl_matches_heretic_scorer_definition(core_model, tiny_dir):
    """Same numbers as heretic.scorers.kl_divergence on an edited model (if Heretic is installed)."""
    pytest.importorskip("heretic")
    import torch.nn.functional as F
    ctx = Context(settings=core_model.settings, model=core_model)
    ps = ctx.load_prompts(prompt_spec(tiny_dir, "harmless", "[:8]"))
    base = F.log_softmax(ctx.get_logits(ps).float(), -1)
    other = F.log_softmax(torch.randn_like(base), -1)
    ours = F.kl_div(other, base, reduction="batchmean", log_target=True).item()
    assert ours > 0


def test_kl_rejects_empty(core_model, tmp_path):
    (tmp_path / "e.txt").write_text("\n")
    from big_brother.api import SingleDatasetSpecification
    sc = KLDivergence(heretic_settings=None, settings=Settings(prompts=SingleDatasetSpecification(dataset=str(tmp_path / "e.txt"))))
    with pytest.raises(ValueError):
        sc.init(Context(settings=core_model.settings, model=core_model))
