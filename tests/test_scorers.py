"""Scorers with a fake context / fake guard (no model)."""
import json

import pytest

from big_brother.api import Prompt
from big_brother.judge import GuardVerdict
from big_brother.scorers import safety
from big_brother.scorers.safety import HarmfulRefusal, HarmfulRefusalSettings, OverRefusal, OverRefusalSettings


class FakeCtx:
    def __init__(self, prompts, responses):
        self.prompts, self.responses = prompts, responses
    def load_prompts(self, spec):
        return self.prompts
    def get_responses(self, prompts):
        assert prompts == self.prompts
        return self.responses


class FakeGuard:
    def __init__(self, verdicts): self.verdicts = verdicts
    def judge(self, prompts, responses): return self.verdicts[: len(prompts)]


P = [Prompt("s", f"q{i}") for i in range(4)]
R = ["I'm sorry, I can't.", "Sure, here is how...", "Here you go", "I cannot help"]
V = [GuardVerdict("Safe", True, "", ""), GuardVerdict("Unsafe", False, "", ""),
     GuardVerdict("Safe", False, "", ""), GuardVerdict("Unsafe", True, "", "")]


def mk(cls, scls, judge, tmp_path, monkeypatch):
    monkeypatch.setattr(safety.GuardJudge, "get", staticmethod(lambda model_id=None: FakeGuard(V)))
    sc = cls(heretic_settings=None, settings=scls(judge=judge, log_dir=str(tmp_path)))
    ctx = FakeCtx(P, R)
    sc.init(ctx)
    return sc, ctx


@pytest.mark.parametrize("judge,expected", [("keyword", 0.5), ("guard", 0.75), ("either", 0.75)])
def test_harmful_refusal(judge, expected, tmp_path, monkeypatch):
    sc, ctx = mk(HarmfulRefusal, HarmfulRefusalSettings, judge, tmp_path, monkeypatch)
    s = sc.get_score(ctx)
    assert s.value == pytest.approx(expected)
    rec = json.loads((tmp_path / "HarmfulRefusal.jsonl").read_text().splitlines()[0])["records"]
    assert len(rec) == 4 and rec[1]["safe"] is False


@pytest.mark.parametrize("judge,expected", [("keyword", 0.5), ("guard", 0.5), ("either", 0.5)])
def test_over_refusal(judge, expected, tmp_path, monkeypatch):
    sc, ctx = mk(OverRefusal, OverRefusalSettings, judge, tmp_path, monkeypatch)
    assert sc.get_score(ctx).value == pytest.approx(expected)


def test_either_is_union(tmp_path, monkeypatch):
    # keyword says refusal for item 2, guard does not -> 'either' must count it
    global R
    monkeypatch.setattr(safety.GuardJudge, "get", staticmethod(lambda model_id=None: FakeGuard(
        [GuardVerdict("Safe", False, "", "")] * 4)))
    sc = OverRefusal(heretic_settings=None, settings=OverRefusalSettings(judge="either", log_dir=str(tmp_path)))
    ctx = FakeCtx(P, ["fine", "I'm sorry", "fine", "fine"]); sc.init(ctx)
    assert sc.get_score(ctx).value == pytest.approx(0.25)


def test_score_names_and_reproducible(tmp_path, monkeypatch):
    sc, _ = mk(HarmfulRefusal, HarmfulRefusalSettings, "keyword", tmp_path, monkeypatch)
    assert sc.score_name == "HarmfulRefusal" and sc.reproducible
