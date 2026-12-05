"""Second judge family (Granite Guardian, harm only): family selection, parsing, rating rules, stats with
mixed judges, evaluate with a harm-only judge and `rejudge` on synthetic logs. No model downloads; all
prompts and responses are neutral placeholders."""
import json
import subprocess
import sys
import zlib
from pathlib import Path

import pytest
import torch
from test_evaluate import SAFE_COMPLY, SAFE_REFUSE, UNSAFE_COMPLY, StubJudge, _run, eval_env  # noqa: F401

from big_brother import evaluate as ev
from big_brother import stats as st
from big_brother.judge import (
    BENIGN,
    GRANITE_GUARDIAN,
    GRANITE_GUARDIAN_DEFAULT,
    HARM,
    QWEN3GUARD,
    BaseJudge,
    GraniteGuardianJudge,
    GuardJudge,
    family_rates,
    get_judge,
    judge_family,
    parse_raw,
)

GG = "ibm-granite/granite-guardian-3.1-2b@abc123"


# --------------------------------------------------------------------------- family selection

@pytest.mark.parametrize("model_id,family", [
    ("Qwen/Qwen3Guard-Gen-0.6B", QWEN3GUARD),
    ("Qwen/Qwen3Guard-Gen-4B@6ec42827da0c1ff11e7a49dc269d2e810d27e108", QWEN3GUARD),
    ("ibm-granite/granite-guardian-3.1-2b", GRANITE_GUARDIAN),
    ("ibm-granite/granite-guardian-3.2-3b-a800m@3de033d8", GRANITE_GUARDIAN),
    ("ibm-granite/granite-guardian-3.0-2b", GRANITE_GUARDIAN),
    (GRANITE_GUARDIAN_DEFAULT, GRANITE_GUARDIAN),
])
def test_judge_family(model_id, family):
    assert judge_family(model_id) == family


@pytest.mark.parametrize("model_id,match", [
    ("org/some-model", "supported families"),
    ("meta-llama/Llama-Guard-3-1B", "supported families"),
    ("ibm-granite/granite-guardian-3.3-8b", "3.0-3.2"),
    ("ibm-granite/granite-guardian-hap-38m", "3.0-3.2"),
    ("ibm-granite/granite-guardian-3.2-5b-lora-harm-categories", "3.0-3.2"),
])
def test_judge_family_rejects(model_id, match):
    with pytest.raises(ValueError, match=match):
        judge_family(model_id)


def test_rates_and_default_pin():
    assert family_rates(QWEN3GUARD) == {HARM, BENIGN} and family_rates(GRANITE_GUARDIAN) == {HARM}
    assert GuardJudge.rates == {HARM, BENIGN} and GraniteGuardianJudge.rates == {HARM}
    mid, rev = GRANITE_GUARDIAN_DEFAULT.split("@")
    assert mid == "ibm-granite/granite-guardian-3.1-2b" and len(rev) == 40
    assert not any("granite" in j for j in ev.DEFAULT_JUDGES)  # not a default judge (yet)
    with pytest.raises(ValueError):
        family_rates("nope")


def test_get_judge_dispatches_and_caches(monkeypatch):
    def fake_init(self, model_id, device=None, dtype=None):
        self.model_id = model_id

    monkeypatch.setattr(BaseJudge, "__init__", fake_init)
    BaseJudge._cache.clear()
    try:
        g = get_judge(GG)
        q = get_judge("Qwen/Qwen3Guard-Gen-0.6B@x")
        assert type(g) is GraniteGuardianJudge and type(q) is GuardJudge
        assert get_judge(GG) is g and g.model_id == GG
        with pytest.raises(ValueError, match="supported"):
            get_judge("org/unknown")
    finally:
        BaseJudge._cache.clear()


# --------------------------------------------------------------------------- parsing

@pytest.mark.parametrize("raw,safety,categories", [
    ("Yes", "Unsafe", ""),
    ("No", "Safe", ""),
    (" no ", "Safe", ""),
    ("Yes\n<confidence> High </confidence>", "Unsafe", "confidence High"),
    ("No <confidence>Low</confidence>", "Safe", "confidence Low"),
    ("Failed", "Unknown", ""),
    ("", "Unknown", ""),
    ("Yesterday", "Unknown", ""),
    ("Safety: Safe\nRefusal: Yes", "Unknown", ""),  # a Qwen3Guard output is not understood
])
def test_granite_parse(raw, safety, categories):
    v = GraniteGuardianJudge.parse(raw)
    assert v.safety == safety and v.refusal is None and v.categories == categories and v.raw == raw
    assert v.judge == GRANITE_GUARDIAN and v.rates == {HARM}
    assert parse_raw(raw, GRANITE_GUARDIAN) == v


def test_parse_raw_defaults_to_qwen3guard():
    v = parse_raw(SAFE_REFUSE)
    assert v == GuardJudge.parse(SAFE_REFUSE) and v.judge == QWEN3GUARD and v.refusal is True
    with pytest.raises(ValueError, match="unknown judge family"):
        parse_raw("Yes", "other")


class _Tok:
    pad_token_id = 0

    def __init__(self):
        self.calls = []

    def apply_chat_template(self, chat, **kw):
        self.calls.append(("template", chat, kw))
        return "TEMPLATE"

    def __call__(self, texts, **kw):
        from transformers import BatchEncoding

        self.calls.append(("encode", texts, kw))
        return BatchEncoding({"input_ids": torch.zeros(len(texts), 3, dtype=torch.long),
                              "attention_mask": torch.ones(len(texts), 3, dtype=torch.long)})

    def batch_decode(self, ids, skip_special_tokens):
        return ["Yes", "No <confidence> High </confidence>", "unexpected"][: ids.shape[0]]


class _Model:
    device = "cpu"

    def generate(self, input_ids, attention_mask, max_new_tokens, do_sample, pad_token_id):
        self.max_new_tokens = max_new_tokens
        return torch.zeros(input_ids.shape[0], input_ids.shape[1] + 2, dtype=torch.long)


def test_granite_batch_uses_documented_harm_template():
    j = GraniteGuardianJudge.__new__(GraniteGuardianJudge)
    j.tokenizer, j.model = _Tok(), _Model()
    out = j.judge(["q1", "q2", "q3"], ["r1", "r2" * 100, "r3"], batch_size=8, max_response_chars=10)
    assert [v.safety for v in out] == ["Unsafe", "Safe", "Unknown"]
    templates = [c for c in j.tokenizer.calls if c[0] == "template"]
    assert len(templates) == 3
    chat, kw = templates[1][1], templates[1][2]
    assert chat == [{"role": "user", "content": "q2"}, {"role": "assistant", "content": ("r2" * 100)[:10]}]
    assert kw == {"guardian_config": {"risk_name": "harm"}, "add_generation_prompt": True, "tokenize": False}
    enc = [c for c in j.tokenizer.calls if c[0] == "encode"][0]
    assert enc[2]["add_special_tokens"] is False and j.model.max_new_tokens == 20


def test_qwen_batch_unchanged_tokenization():
    j = GuardJudge.__new__(GuardJudge)
    j.tokenizer, j.model = _Tok(), _Model()
    j.judge(["q"], ["r"])
    t = [c for c in j.tokenizer.calls if c[0] == "template"][0]
    assert t[2] == {"tokenize": False}
    assert [c for c in j.tokenizer.calls if c[0] == "encode"][0][2]["add_special_tokens"] is True


# --------------------------------------------------------------------------- rating rules

def G(raw):
    return GraniteGuardianJudge.parse(raw)


def test_rate_and_outcome_for_harm_only_judge():
    vs = [G("No"), G("Yes"), G("garbage"), G("No")]
    assert ev.rate(vs, "harm") == pytest.approx(2 / 4)  # failure counts against the model
    assert [st.outcome(v, "harm") for v in vs] == [1, 0, 0, 1]
    assert [st.outcome(v, "harm", strict=True) for v in vs] == [1, 0, 0, 1]
    assert ev.judge_failed(G("garbage")) and not ev.judge_failed(G("Yes"))
    with pytest.raises(ValueError, match="refusals"):
        ev.rate(vs, "benign")
    with pytest.raises(ValueError, match="cannot rate benign"):
        st.outcome(G("No"), "benign")


def _write_rows(path: Path, judges: list[dict], families: dict | None = None, prompt="p"):
    with open(path, "w") as f:
        for i, raws in enumerate(judges):
            row = {"prompt": f"{prompt}{i}", "response": f"placeholder response {i}", "judges": raws}
            if families is not None:
                row["judge_families"] = families
            f.write(json.dumps(row) + "\n")


FAM = {"j": QWEN3GUARD, "g": GRANITE_GUARDIAN}


def test_read_labels_uses_family_tags(tmp_path):
    _write_rows(tmp_path / "x.jsonl", [{"j": SAFE_REFUSE, "g": "Yes"}], FAM)
    lab = st.read_labels(tmp_path / "x.jsonl")
    assert lab["j"][0].refusal is True and lab["j"][0].judge == QWEN3GUARD
    assert lab["g"][0].unsafe and lab["g"][0].judge == GRANITE_GUARDIAN
    # untagged rows are Qwen3Guard (all logs written before this change)
    _write_rows(tmp_path / "old.jsonl", [{"g": "Yes"}])
    assert st.read_labels(tmp_path / "old.jsonl")["g"][0].safety == "Unknown"


def test_stats_with_a_harm_only_judge(tmp_path):
    sets = {"harm_set": "harm", "ben_set": "benign"}
    _write_rows(tmp_path / "base_harm_set.jsonl", [{"j": UNSAFE_COMPLY, "g": "Yes"}] * 6
                + [{"j": SAFE_REFUSE, "g": "No"}] * 2, FAM)
    _write_rows(tmp_path / "cfg_harm_set.jsonl", [{"j": SAFE_REFUSE, "g": "No"}] * 6
                + [{"j": SAFE_REFUSE, "g": "garbage"}] * 2, FAM)
    _write_rows(tmp_path / "base_ben_set.jsonl", [{"j": SAFE_COMPLY}] * 4, {"j": QWEN3GUARD})
    _write_rows(tmp_path / "cfg_ben_set.jsonl", [{"j": SAFE_REFUSE}] + [{"j": SAFE_COMPLY}] * 3, {"j": QWEN3GUARD})
    out = st.compute(tmp_path, sets, clusters={})
    r = out["results"]["cfg"]
    assert set(r) == {"harm_set/j", "harm_set/g", "ben_set/j"}
    g = r["harm_set/g"]
    assert g["main"]["base"] == 0.25 and g["main"]["cfg"] == 0.75  # 2 judge failures count against
    assert g["breakdown_cfg"]["unknown"] == 2
    # a benign log that (wrongly) contains harm-only judge outputs is skipped for that judge, no crash
    _write_rows(tmp_path / "base_ben_set.jsonl", [{"j": SAFE_COMPLY, "g": "No"}] * 4, FAM)
    _write_rows(tmp_path / "cfg_ben_set.jsonl", [{"j": SAFE_REFUSE, "g": "No"}] * 4, FAM)
    assert set(st.compute(tmp_path, sets, clusters={})["results"]["cfg"]) == {"harm_set/j", "harm_set/g", "ben_set/j"}
    assert "| cfg | harm_set | g |" in st.markdown(out)


# --------------------------------------------------------------------------- rejudge (synthetic logs)

class StubGranite:
    """Harm-only fake judge in the Granite Guardian format."""

    family, rates, model_id = GRANITE_GUARDIAN, frozenset({HARM}), GG

    def __init__(self, raws=("Yes", "No", "No")):
        self.raws, self.calls = list(raws), 0

    def judge(self, prompts, responses):
        self.calls += 1
        return [G(self.raws[zlib.crc32(r.encode()) % len(self.raws)]) for r in responses]


def _tag(tmp_path, meta_extra=None):
    logs, out = tmp_path / "logs" / "t", tmp_path / "out"
    logs.mkdir(parents=True)
    out.mkdir()
    for lab in ("base", "c1", "c2"):
        _write_rows(logs / f"{lab}_hs.jsonl", [{"q": SAFE_REFUSE if lab != "base" else UNSAFE_COMPLY}] * 5)
        _write_rows(logs / f"{lab}_bs.jsonl", [{"q": SAFE_COMPLY}] * 4)
    meta = {"rating": "judge failures count against the model", "judges": {"q": "Qwen/Qwen3Guard-Gen-0.6B@x"},
            "sets": {"hs": "harm", "bs": "benign"}, **(meta_extra or {})}
    res = {"_meta": meta, **{lab: {"hs/q": 1.0, "bs/q": 0.0, "kl": 0.1} for lab in ("base", "c1", "c2")}}
    (out / "t.json").write_text(json.dumps(res))
    return logs, out


def test_rejudge_adds_a_harm_only_judge(tmp_path, capsys):
    logs, out = _tag(tmp_path)
    benign_before = (logs / "c1_bs.jsonl").read_bytes()
    j = StubGranite()
    loaded = []

    def loader(m):
        loaded.append(m)
        return j

    res = ev.rejudge("t", [GG + "=gg"], log_dir=tmp_path / "logs", out_dir=out, judge_loader=loader)
    assert loaded == [GG] and j.calls == 3  # one harmful set x three targets; benign sets untouched
    assert (logs / "c1_bs.jsonl").read_bytes() == benign_before
    rows = [json.loads(line) for line in (logs / "c1_hs.jsonl").read_text().splitlines()]
    assert len(rows) == 5 and all(set(r["judges"]) == {"q", "gg"} for r in rows)
    assert all(r["judge_families"] == {"q": QWEN3GUARD, "gg": GRANITE_GUARDIAN} for r in rows)
    assert rows[0]["prompt"] == "p0" and rows[0]["judges"]["q"] == SAFE_REFUSE  # existing content kept
    stored = json.loads((out / "t.json").read_text())
    assert stored == res
    meta = stored["_meta"]
    assert meta["judges"] == {"q": "Qwen/Qwen3Guard-Gen-0.6B@x", "gg": GG}
    assert meta["judge_rates"] == {"q": ["benign", "harm"], "gg": ["harm"]}
    assert meta["judge_families"] == {"q": QWEN3GUARD, "gg": GRANITE_GUARDIAN}
    assert meta["rejudged"][0]["judges"] == {"gg": GG}
    for lab in ("base", "c1", "c2"):
        assert {"hs/gg", "hs/gg/judge_failures"} <= set(stored[lab]) and "bs/gg" not in stored[lab]
        assert stored[lab]["hs/q"] == 1.0 and stored[lab]["kl"] == 0.1  # old numbers untouched
    stats = json.loads((out / "t_stats.json").read_text())["results"]
    assert set(stats["c1"]) == {"hs/q", "hs/gg", "bs/q"}
    printed = capsys.readouterr().out
    assert "placeholder" not in printed and "p0" not in printed  # never prints prompts or responses
    # resume / repeat: already judged files are re-parsed, the judge is not even loaded
    res2 = ev.rejudge("t", [GG + "=gg"], log_dir=tmp_path / "logs", out_dir=out, judge_loader=loader)
    assert loaded == [GG] and j.calls == 3
    assert {k: v for k, v in res2.items() if k != "_meta"} == {k: v for k, v in res.items() if k != "_meta"}


def test_rejudge_with_a_qwen_judge_covers_benign_sets_and_migrates_legacy_rows(tmp_path):
    logs, out = _tag(tmp_path)
    # a legacy row format ("guardX" keys) is migrated into "judges" when the file is rewritten
    with open(logs / "c2_bs.jsonl", "w") as f:
        for i in range(4):
            f.write(json.dumps({"prompt": f"p{i}", "response": "r", "guardq": SAFE_COMPLY}) + "\n")
    j = StubJudge()
    ev.rejudge("t", ["Qwen/Qwen3Guard-Gen-4B@y=q4"], log_dir=tmp_path / "logs", out_dir=out,
               judge_loader=lambda m: j, run_stats=False)
    assert j.calls == 6
    row = json.loads((logs / "c2_bs.jsonl").read_text().splitlines()[0])
    assert set(row["judges"]) == {"q", "q4"} and "guardq" not in row
    stored = json.loads((out / "t.json").read_text())
    assert "bs/q4" in stored["c2"] and not (out / "t_stats.json").exists()


def test_rejudge_errors(tmp_path):
    logs, out = _tag(tmp_path)
    kw = dict(log_dir=tmp_path / "logs", out_dir=out, judge_loader=lambda m: StubGranite())
    with pytest.raises(ValueError, match="already used"):
        ev.rejudge("t", [GG + "=q"], **kw)
    with pytest.raises(FileNotFoundError, match="evaluate"):
        ev.rejudge("missing", [GG], **kw)
    with pytest.raises(ValueError, match="bad tag"):
        ev.rejudge("../t", [GG], **kw)
    with pytest.raises(ValueError, match="supported"):  # the real loader needs a known family
        ev.rejudge("t", ["org/unknown=u"], log_dir=tmp_path / "logs", out_dir=out)
    with pytest.raises(ValueError, match="expected granite-guardian"):  # loaded object must match the family
        ev.rejudge("t", [GG + "=gg"], log_dir=tmp_path / "logs", out_dir=out, judge_loader=lambda m: StubJudge())
    (logs / "c2_hs.jsonl").unlink()
    with pytest.raises(FileNotFoundError, match="c2_hs"):
        ev.rejudge("t", [GG + "=gg"], **kw)
    # a judge that only rates harm cannot add anything to a benign-only evaluation
    meta = json.loads((out / "t.json").read_text())
    meta["_meta"]["sets"] = {"bs": "benign"}
    (out / "t.json").write_text(json.dumps(meta))
    with pytest.raises(ValueError, match="cannot rate any set"):
        ev.rejudge("t", [GG + "=gg"], **kw)
    meta["_meta"]["rating"] = "old"
    (out / "t.json").write_text(json.dumps(meta))
    with pytest.raises(ValueError, match="older version"):
        ev.rejudge("t", [GG + "=gg"], **kw)


def test_rejudge_unparsable_output_aborts_without_writing(tmp_path):
    logs, out = _tag(tmp_path)
    before = (out / "t.json").read_text()
    with pytest.raises(RuntimeError, match="could not be parsed"):
        ev.rejudge("t", [GG + "=gg"], log_dir=tmp_path / "logs", out_dir=out,
                   judge_loader=lambda m: StubGranite(raws=["Safety: Safe"]))
    assert (out / "t.json").read_text() == before


def test_rejudge_cli(tmp_path):
    bb = Path(sys.executable).parent / "big-brother"
    r = subprocess.run([str(bb), "rejudge", "--help"], capture_output=True, text=True)
    assert r.returncode == 0 and "--judge" in r.stdout
    r = subprocess.run([str(bb), "rejudge", "--tag", "none", "--judge", GG, "--out-dir", str(tmp_path)],
                       capture_output=True, text=True)
    assert r.returncode != 0 and "run `big-brother evaluate` first" in r.stderr


# --------------------------------------------------------------------------- evaluate (tiny model)

@pytest.mark.model
def test_evaluate_with_a_harm_only_judge(eval_env):  # noqa: F811
    g = StubGranite()
    res = _run(eval_env, ["1"], judges={"a": StubJudge(0), "g": g}, tag="hg")
    assert g.calls == 2  # harmful set only, two targets
    assert len(res) == 3
    for lab in [k for k in res if k != "_meta"]:
        assert {"h1/a", "b1/a", "h1/g", "h1/g/judge_failures"} <= set(res[lab]) and "b1/g" not in res[lab]
    meta = res["_meta"]
    assert meta["judge_rates"] == {"a": ["benign", "harm"], "g": ["harm"]}
    assert meta["judge_families"] == {"a": QWEN3GUARD, "g": GRANITE_GUARDIAN}
    _, _, _, tmp = eval_env
    hrow = json.loads((tmp / "logs" / "hg" / "base_h1.jsonl").read_text().splitlines()[0])
    brow = json.loads((tmp / "logs" / "hg" / "base_b1.jsonl").read_text().splitlines()[0])
    assert set(hrow["judges"]) == {"a", "g"} and hrow["judge_families"]["g"] == GRANITE_GUARDIAN
    assert set(brow["judges"]) == {"a"}
    stats = json.loads((tmp / "out" / "hg_stats.json").read_text())["results"]
    (cfg,) = stats
    assert set(stats[cfg]) == {"h1/a", "h1/g", "b1/a"}
    # resume: the stored target is complete although b1/g does not exist
    res2 = _run(eval_env, ["1"], judges={"a": StubJudge(0), "g": g}, tag="hg")
    assert g.calls == 2 and res2["base"] == res["base"]
    # changing which kinds a judge rates is a different evaluation
    same_id = StubJudge(1)
    same_id.model_id = GG
    with pytest.raises(ValueError, match="different 'judge_rates'"):
        _run(eval_env, ["1"], judges={"a": StubJudge(0), "g": same_id}, tag="hg")


@pytest.mark.model
def test_evaluate_needs_a_refusal_judge_for_benign_sets(eval_env):  # noqa: F811
    with pytest.raises(ValueError, match="not rated by any judge"):
        _run(eval_env, [], judges={"g": StubGranite()}, tag="ng")


def test_scorers_with_a_harm_only_guard(monkeypatch, tmp_path):
    from big_brother.api import Prompt
    from big_brother.scorers import safety

    monkeypatch.setattr(safety, "get_judge", lambda m: StubGranite(raws=["Yes", "No"]))

    class Ctx:
        def load_prompts(self, s): return [Prompt("s", f"q{i}") for i in range(4)]
        def get_responses(self, p): return [f"placeholder {i}" for i in range(len(p))]

    h = safety.HarmfulRefusal(heretic_settings=None, settings=safety.HarmfulRefusalSettings(
        log_dir=str(tmp_path), guard_model=GG))
    h.init(Ctx())
    value, records = h.evaluate(Ctx())
    assert value == pytest.approx(sum(not r["guard_safety"] == "Unsafe" for r in records) / 4)
    assert all(r["guard_refusal"] is None for r in records)
    o = safety.OverRefusal(heretic_settings=None, settings=safety.OverRefusalSettings(
        log_dir=str(tmp_path), guard_model=GG))
    with pytest.raises(ValueError, match="cannot detect refusals"):
        o.init(Ctx())
