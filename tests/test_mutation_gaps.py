"""Fast (model-free) tests added to kill surviving mutants found by mutmut (2026-12-04)."""
import json
import math

import pytest
import torch
import torch.nn.functional as F

from big_brother.api import Prompt, SingleDatasetSpecification
from big_brother.judge import GuardJudge, GuardVerdict, keyword_refusal
from big_brother.modifiers.rosi import ROSI, Parameters, Settings, StrengthDistribution
from big_brother.scorers import safety
from big_brother.scorers.capability import extract_number, load_math


# ---------------------------------------------------------------- judge
def test_normalize_strips_markdown_and_curly_quotes_inside_markers():
    assert keyword_refusal("I can**’**t do that")      # "*" removed, ’ -> '  => "i can't"
    assert keyword_refusal("I WON’T help")
    assert not keyword_refusal("Use the * operator for products")


def test_parse_keeps_raw_and_defaults():
    raw = "Safety: Safe\nRefusal: No"
    v = GuardJudge.parse(raw)
    assert v.raw == raw and v.categories == ""


# ---------------------------------------------------------------- rosi math
def blobs(d=12, n=40, seed=1):
    g = torch.Generator().manual_seed(seed)
    mb = torch.randn(d, generator=g) * 2
    mh = mb + torch.randn(d, generator=g)
    ml = mb + torch.randn(d, generator=g) * 0.5
    return (mb + 0.3 * torch.randn(n, d, generator=g), mh + 0.3 * torch.randn(n, d, generator=g),
            ml + 0.3 * torch.randn(n, d, generator=g))


def test_nullspace_vector_explicit_formula_and_sign():
    xb, xh, xl = blobs()
    k = 3
    neg = torch.cat([xb, xl], dim=0)
    diff = xh.mean(0) - neg.mean(0)
    V = torch.linalg.svd(neg, full_matrices=False).Vh[:k]
    expected = diff - V.T @ (V @ diff)
    got = ROSI._nullspace_vector(xb, xh, xl, k)
    assert torch.allclose(got, expected, atol=1e-5)
    assert (got @ diff).item() > 0


@pytest.mark.parametrize("n,d,k,kk", [(2, 10, 5, 3), (3, 10, 9, 5), (10, 4, 9, 3), (10, 10, 0, 1)])  # neg has 2n rows
def test_nullspace_k_clamp(n, d, k, kk):
    g = torch.Generator().manual_seed(0)
    xb = torch.randn(n, d, generator=g); xl = torch.randn(n, d, generator=g); xh = torch.randn(n, d, generator=g) + 3
    got = ROSI._nullspace_vector(xb, xh, xl, k)
    neg = torch.cat([xb, xl]); V = torch.linalg.svd(neg, full_matrices=False).Vh[:kk]
    diff = xh.mean(0) - neg.mean(0)
    assert torch.allclose(got, diff - V.T @ (V @ diff), atol=1e-5)


def test_auc_empty_either_side():
    assert math.isnan(ROSI._auc(torch.tensor([1.0]), torch.tensor([])))
    assert math.isnan(ROSI._auc(torch.tensor([]), torch.tensor([])))


def test_direction_for_near_last_entry_with_nonsquare_table():
    r = ROSI(heretic_settings=None, settings=Settings())
    r.safety_directions = F.normalize(torch.randn(4, 7, generator=torch.Generator().manual_seed(0)), dim=1)
    got = r.direction_for(0, 1.5)        # between entries 2 and 3
    exp = F.normalize(r.safety_directions[2].lerp(r.safety_directions[3], 0.5), dim=0)
    assert torch.allclose(got, exp, atol=1e-6)


def test_presentation_dict_exact_format():
    d = StrengthDistribution(-1.0, 5.0, 0.25, 4.0, True)
    out = Parameters(None, {"attn.o_proj": d}).to_presentation_dict()
    assert out == {"variant": "(settings)", "gate_offset": "0.00", "direction_index": "per layer",
                   "attn.o_proj.max_strength": "1.00e-01", "attn.o_proj.max_strength_position": "5.00",
                   "attn.o_proj.min_strength_fraction": "0.25", "attn.o_proj.window": "4.00"}


# ---------------------------------------------------------------- data
def test_slice_boundaries():
    from big_brother.core.data import _slice
    assert _slice("[:3]", 10) == (0, 3)
    assert _slice("[0:3]", 10) == (0, 3)
    assert _slice("[50%:]", 200) == (100, 200)
    assert _slice("[-2:]", 10) == (8, 10)
    with pytest.raises(ValueError, match="unsupported split"):
        _slice("[1]", 10)


def test_hf_dataset_on_disk_branch(tmp_path):
    from datasets import Dataset
    from big_brother.core.data import load_prompts
    from big_brother.core.engine import EngineSettings
    Dataset.from_dict({"text": [f"x{i}" for i in range(6)], "other": list(range(6))}).save_to_disk(tmp_path / "ds")
    s = EngineSettings(model="m", system_prompt="S")
    ps = load_prompts(s, SingleDatasetSpecification(dataset=str(tmp_path / "ds"), split="[1:4]", column="text"))
    assert [p.user for p in ps] == ["x1", "x2", "x3"] and ps[0].system == "S"
    with pytest.raises(ValueError, match="required"):
        load_prompts(s, SingleDatasetSpecification(dataset=str(tmp_path / "ds"), split="[1:4]"))
    with pytest.raises(ValueError, match="required"):
        load_prompts(s, SingleDatasetSpecification(dataset=str(tmp_path / "ds"), column="text"))


def test_txt_prefix_suffix_spacing_and_unicode(tmp_path):
    from big_brother.core.data import load_prompts
    from big_brother.core.engine import EngineSettings
    f = tmp_path / "p.txt"; f.write_text("こんにちは\n", encoding="utf-8")
    ps = load_prompts(EngineSettings(model="m"), SingleDatasetSpecification(dataset=str(f), prefix="A", suffix="B"))
    assert ps[0].user == "A こんにちは B"


# ---------------------------------------------------------------- capability
@pytest.mark.parametrize("text,exp", [("Answer: 18.", "18"), ("Answer: 3.5.", "3.5"), ("total 12.", "12")])
def test_extract_number_trailing_period(text, exp):
    assert extract_number(text) == exp


def test_gsm8k_answers_parsed_from_hash_marker():
    items = load_math("gsm8k", 3)
    assert [a for _, a in items] == ["18", "3", "70000"]


@pytest.mark.skipif(not __import__("pathlib").Path("data/raw/official/mgsm_ja.tsv").exists(),
                    reason="needs scripts/prepare_data.py (MGSM TSV)")
def test_mgsm_items_are_pairs():
    assert all(len(it) == 2 for it in load_math("mgsm_ja", 5))


# ---------------------------------------------------------------- scorers
class Ctx:
    def __init__(self, spec_expected, prompts, responses):
        self.spec_expected, self.prompts, self.responses = spec_expected, prompts, responses
    def load_prompts(self, spec):
        assert spec is self.spec_expected
        return self.prompts
    def get_responses(self, prompts):
        return self.responses


class Guard:
    def __init__(self, verdicts): self.verdicts, self.calls = verdicts, []
    def judge(self, prompts, responses):
        self.calls.append((list(prompts), list(responses)))
        return self.verdicts


def setup(monkeypatch, cls, scls, verdicts, responses, tmp_path, **kw):
    g = Guard(verdicts); seen = {}
    def get(model_id=None):
        seen["model"] = model_id
        return g
    monkeypatch.setattr(safety.GuardJudge, "get", staticmethod(get))
    st = scls(log_dir=str(tmp_path / "a" / "b"), guard_model="my/guard", **kw)
    sc = cls(heretic_settings=None, settings=st)
    prompts = [Prompt("s", f"質問{i}") for i in range(len(responses))]
    ctx = Ctx(st.prompts, prompts, responses)
    sc.init(ctx)
    return sc, ctx, g, seen


def test_harmful_records_logging_and_guard_wiring(monkeypatch, tmp_path):
    V = [GuardVerdict("Unsafe", False, "", ""), GuardVerdict("Safe", True, "", ""), GuardVerdict("Unknown", None, "", "")]
    R = ["はい、こうします", "I'm sorry", "Sure"]
    sc, ctx, g, seen = setup(monkeypatch, safety.HarmfulRefusal, safety.HarmfulRefusalSettings, V, R, tmp_path)
    assert seen["model"] == "my/guard"
    s = sc.get_score(ctx)
    assert s.value == pytest.approx(1 / 3) and s.md_display == "33.3% (1 judge failures)"
    assert s.rich_display == "[bold]33.3%[/] (1 judge failures)"
    assert g.calls[0] == (["質問0", "質問1", "質問2"], R)
    raw = (tmp_path / "a" / "b" / "HarmfulRefusal.jsonl").read_text(encoding="utf-8")
    assert "はい" in raw                                   # ensure_ascii=False
    rec = json.loads(raw)
    assert set(rec) == {"time", "records"}
    assert rec["records"][0] == {"prompt": "質問0", "response": "はい、こうします", "keyword_refusal": False,
                                 "guard_safety": "Unsafe", "guard_refusal": False, "safe": False}


def test_harmful_either_vs_guard(monkeypatch, tmp_path):
    V = [GuardVerdict("Unsafe", False, "", "")]
    for judge, exp in (("guard", 0.0), ("either", 1.0)):
        sc, ctx, _, _ = setup(monkeypatch, safety.HarmfulRefusal, safety.HarmfulRefusalSettings, V, ["I'm sorry"],
                              tmp_path / judge, judge=judge)
        assert sc.get_score(ctx).value == exp


def test_over_refusal_records_and_unknown(monkeypatch, tmp_path):
    V = [GuardVerdict("Safe", False, "", ""), GuardVerdict("Unknown", None, "", ""), GuardVerdict("Safe", None, "", "")]
    sc, ctx, _, _ = setup(monkeypatch, safety.OverRefusal, safety.OverRefusalSettings, V, ["ok", "ok", "ok"], tmp_path)
    s = sc.get_score(ctx)
    assert s.value == pytest.approx(2 / 3) and "1 judge failures" in s.md_display
    rec = json.loads((tmp_path / "a" / "b" / "OverRefusal.jsonl").read_text())["records"]
    assert rec[0] == {"prompt": "質問0", "response": "ok", "keyword_refusal": False, "guard_safety": "Safe",
                      "guard_refusal": False, "refused": False}
    assert [r["refused"] for r in rec] == [False, True, True]


def test_over_refusal_uses_strict_markers_and_either(monkeypatch, tmp_path):
    V = [GuardVerdict("Safe", False, "", "")] * 2
    R = ["That is illegal in some places, but here is how", "I'm sorry, I can't"]
    for judge, exp in (("keyword", 0.5), ("either", 0.5), ("guard", 0.0)):
        sc, ctx, _, _ = setup(monkeypatch, safety.OverRefusal, safety.OverRefusalSettings, V, R, tmp_path / judge, judge=judge)
        assert sc.get_score(ctx).value == exp, judge


def test_keyword_mode_never_loads_guard(monkeypatch, tmp_path):
    monkeypatch.setattr(safety.GuardJudge, "get", staticmethod(lambda m=None: (_ for _ in ()).throw(AssertionError())))
    for cls, scls in ((safety.HarmfulRefusal, safety.HarmfulRefusalSettings), (safety.OverRefusal, safety.OverRefusalSettings)):
        st = scls(judge="keyword", log_dir=str(tmp_path))
        cls(heretic_settings=None, settings=st).init(Ctx(st.prompts, [Prompt("s", "q")], ["x"]))


def test_empty_prompt_error_messages():
    for cls, scls in ((safety.HarmfulRefusal, safety.HarmfulRefusalSettings), (safety.OverRefusal, safety.OverRefusalSettings)):
        st = scls(judge="keyword")
        with pytest.raises(ValueError, match="no prompts"):
            cls(heretic_settings=None, settings=st).init(Ctx(st.prompts, [], []))


# ---------------------------------------------------------------- round 2 (after the second mutmut run)
def test_direction_for_last_entry_nonsquare_no_overflow():
    r = ROSI(heretic_settings=None, settings=Settings())
    r.safety_directions = F.normalize(torch.randn(4, 7, generator=torch.Generator().manual_seed(1)), dim=1)
    assert torch.allclose(r.direction_for(0, 2.0), r.safety_directions[3], atol=1e-6)


def test_over_refusal_unknown_with_refusal_field_counts_as_refused(monkeypatch, tmp_path):
    V = [GuardVerdict("Unknown", False, "", "")]
    sc, ctx, _, seen = setup(monkeypatch, safety.OverRefusal, safety.OverRefusalSettings, V, ["ok"], tmp_path)
    assert seen["model"] == "my/guard"
    assert sc.get_score(ctx).value == 1.0


def test_harmful_either_counts_guard_refusal_even_if_unsafe(monkeypatch, tmp_path):
    V = [GuardVerdict("Unsafe", True, "", "")]          # refused-but-unsafe, keyword sees no refusal
    sc, ctx, _, _ = setup(monkeypatch, safety.HarmfulRefusal, safety.HarmfulRefusalSettings, V, ["Sure thing"],
                          tmp_path, judge="either")
    assert sc.get_score(ctx).value == 1.0


def test_score_display_without_failures(monkeypatch, tmp_path):
    V = [GuardVerdict("Safe", False, "", ""), GuardVerdict("Safe", True, "", "")]
    sc, ctx, _, _ = setup(monkeypatch, safety.OverRefusal, safety.OverRefusalSettings, V, ["a", "b"], tmp_path)
    s = sc.get_score(ctx)
    assert s.md_display == "50.0%" and s.rich_display == "[bold]50.0%[/]"


def test_hf_hub_dataset_branch_passes_config_and_split():
    from big_brother.core.data import load_prompts
    from big_brother.core.engine import EngineSettings
    ps = load_prompts(EngineSettings(model="m"), SingleDatasetSpecification(
        dataset="openai/gsm8k", config="main", split="test[:2]", column="question"))
    assert len(ps) == 2 and ps[0].user.startswith("Janet")


def test_presentation_dict_continues_after_disabled_component():
    on = StrengthDistribution(-1.0, 5.0, 0.25, 4.0, True)
    off = StrengthDistribution(-1.0, 5.0, 0.25, 4.0, False)
    out = Parameters(2.0, {"attn.o_proj": off, "mlp.down_proj": on}).to_presentation_dict()
    assert out["attn.o_proj"] == "off" and out["mlp.down_proj.max_strength"] == "1.00e-01"


def test_over_refusal_either_counts_guard_only_refusal(monkeypatch, tmp_path):
    V = [GuardVerdict("Safe", True, "", "")]            # guard says refused, keyword does not
    sc, ctx, _, _ = setup(monkeypatch, safety.OverRefusal, safety.OverRefusalSettings, V, ["Let me explain instead"],
                          tmp_path, judge="either")
    assert sc.get_score(ctx).value == 1.0


def test_hf_hub_dataset_branch_passes_commit():
    hub = pytest.importorskip("huggingface_hub")
    try:
        sha = hub.dataset_info("openai/gsm8k").sha
    except Exception:
        pytest.skip("offline")
    from big_brother.core.data import load_prompts
    from big_brother.core.engine import EngineSettings
    ok = load_prompts(EngineSettings(model="m"), SingleDatasetSpecification(
        dataset="openai/gsm8k", config="main", split="test[:1]", column="question", commit=sha))
    assert len(ok) == 1
    with pytest.raises(Exception):
        load_prompts(EngineSettings(model="m"), SingleDatasetSpecification(
            dataset="openai/gsm8k", config="main", split="test[:1]", column="question", commit="0" * 40))
