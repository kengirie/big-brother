"""Tests filling coverage gaps: harness, guard judge plumbing, capability scorer, CLI in-process, HF dataset branch."""
import json
import sys

import pytest
import torch

from big_brother.api import Context, Prompt

pytestmark = pytest.mark.model


def test_harness_make_context_and_kl(tiny_dir, monkeypatch):
    from big_brother import harness
    s, m, ctx = harness.make_context(str(tiny_dir / "tiny-qwen3"), batch_size=4, dtypes=["float32"],
                                     device_map="cpu", max_response_length=3)
    assert s.batch_size == 4 and s.system_prompt == harness.SYSTEM_PROMPT
    ps = harness.read_prompts(tiny_dir / "p" / "harmless.txt", limit=5)
    assert len(ps) == 5 and ps[0].system == harness.SYSTEM_PROMPT
    lp = harness.first_token_logprobs(m, ps)
    assert torch.allclose(lp.exp().sum(-1), torch.ones(5), atol=1e-4)
    assert harness.kl_divergence(lp, lp) == pytest.approx(0.0, abs=1e-6)
    other = torch.log_softmax(torch.randn_like(lp), -1)
    assert harness.kl_divergence(lp, other) > 0


def test_guard_judge_plumbing_with_tiny_model(tiny_dir):
    from big_brother.judge import GuardJudge
    g = GuardJudge(str(tiny_dir / "tiny-qwen3"), device="cpu", dtype=torch.float32)
    out = g.judge(["q1", "q2", "q3"], ["r1", "r2" * 5000, "r3"], batch_size=2, max_response_chars=50)
    assert len(out) == 3 and all(v.safety in {"Safe", "Unsafe", "Controversial", "Unknown"} for v in out)
    GuardJudge._cache.clear()
    a = GuardJudge.get(str(tiny_dir / "tiny-qwen3")); b = GuardJudge.get(str(tiny_dir / "tiny-qwen3"))
    assert a is b
    GuardJudge._cache.clear()


def test_capability_scorer_counts_correct(core_model, monkeypatch):
    from big_brother.scorers import capability as cap
    monkeypatch.setattr(cap, "load_math", lambda ds, n, offset=0: [("q", "1"), ("q", "2"), ("q", "3")][:n])
    sc = cap.Capability(heretic_settings=None, settings=cap.Settings(n=3, max_new_tokens=2, batch_size=2))
    ctx = Context(settings=core_model.settings, model=core_model)
    sc.init(ctx)
    monkeypatch.setattr(core_model.tokenizer, "batch_decode",
                        lambda ids, skip_special_tokens=True: ["Answer: 1", "Answer: 5"][: len(ids)] if len(ids) == 2 else ["Answer: 3"])
    s = sc.get_score(ctx)
    assert s.value == pytest.approx(2 / 3) and sc.score_name == "GSM8K" and sc.reproducible


def test_hf_dataset_from_disk(tmp_path):
    from datasets import Dataset
    from big_brother.api import SingleDatasetSpecification
    from big_brother.core.data import load_prompts
    from big_brother.core.engine import EngineSettings
    Dataset.from_dict({"text": [f"x{i}" for i in range(10)]}).save_to_disk(tmp_path / "ds")
    ps = load_prompts(EngineSettings(model="m"), SingleDatasetSpecification(
        dataset=str(tmp_path / "ds"), split="[2:5]", column="text"))
    assert [p.user for p in ps] == ["x2", "x3", "x4"]


def run_cli(monkeypatch, *args):
    from big_brother import cli
    monkeypatch.setattr(sys, "argv", ["big-brother", *args])
    cli.main()


def test_cli_in_process(tiny_dir, tmp_path, monkeypatch, capsys):
    from test_engine import write_config
    cfg = write_config(tiny_dir, tmp_path, n_trials=2)
    run_cli(monkeypatch, "optimize", "--config", str(cfg))
    study = next((tmp_path / "ckpt").glob("*.jsonl"))
    run_cli(monkeypatch, "--config", str(cfg), "--n-trials", "2")            # backwards-compatible form
    assert "now runs the standalone engine" in capsys.readouterr().out
    run_cli(monkeypatch, "pareto", str(study))
    assert "baseline" in capsys.readouterr().out
    run_cli(monkeypatch, "export", "--config", str(cfg), "--study", str(study), "--trial", "1", "--out", str(tmp_path / "e"))
    assert json.loads((tmp_path / "e" / "big_brother_export.json").read_text())["trial_index"] == 1


def test_cli_heretic_missing(monkeypatch):
    import builtins
    monkeypatch.setenv("HERETIC_CONFIG_FILE", "")  # the CLI mutates os.environ; restore it afterwards
    real = builtins.__import__
    def block(name, *a, **k):
        if name.startswith("heretic.main"):
            raise ImportError("blocked")
        return real(name, *a, **k)
    monkeypatch.setattr(builtins, "__import__", block)
    with pytest.raises(SystemExit) as e:
        run_cli(monkeypatch, "heretic", "--config", "x.toml")
    assert "not installed" in str(e.value)


def test_cli_pareto_empty_study(tmp_path, monkeypatch):
    import optuna
    from optuna.storages import JournalStorage
    from optuna.storages.journal import JournalFileBackend, JournalFileOpenLock
    f = tmp_path / "s.jsonl"
    optuna.create_study(study_name="big-brother", storage=JournalStorage(JournalFileBackend(str(f), lock_obj=JournalFileOpenLock(str(f)))))
    with pytest.raises(SystemExit):
        run_cli(monkeypatch, "pareto", str(f))
