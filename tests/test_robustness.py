"""Out-of-memory fallbacks and failed-trial tolerance (U6)."""
import pytest
import torch

from big_brother.core import model as core_model
from big_brother.judge import GuardJudge, GuardVerdict


class _Settings:
    batch_size = 8


class _FakeModel:
    _run_batches = core_model.Model._run_batches

    def __init__(self):
        self.settings = _Settings()


def test_run_batches_halves_batch_size_on_oom_and_keeps_order():
    m = _FakeModel()
    seen = []

    def fn(batch):
        seen.append(len(batch))
        if len(batch) > 2:
            raise torch.OutOfMemoryError("CUDA out of memory")
        return [x * 10 for x in batch]

    out = m._run_batches(fn, list(range(7)))
    assert [x for b in out for x in b] == [x * 10 for x in range(7)]
    assert m.settings.batch_size == 2 and seen[:3] == [7, 4, 2]


def test_run_batches_reraises_other_errors_and_oom_at_batch_one():
    m = _FakeModel()
    with pytest.raises(ValueError):
        m._run_batches(lambda b: (_ for _ in ()).throw(ValueError("bug")), [1, 2])
    m.settings.batch_size = 1
    with pytest.raises(RuntimeError, match="out of memory"):
        m._run_batches(lambda b: (_ for _ in ()).throw(RuntimeError("MPS backend out of memory")), [1])


def test_is_oom():
    assert core_model._is_oom(torch.OutOfMemoryError("x"))
    assert core_model._is_oom(RuntimeError("CUDA out of memory. Tried to allocate"))
    assert not core_model._is_oom(RuntimeError("shape mismatch"))
    assert not core_model._is_oom(ValueError("out of memory"))


def test_guard_judge_halves_batch_on_oom():
    j = GuardJudge.__new__(GuardJudge)
    sizes = []

    def batch(prompts, responses, max_chars):
        sizes.append(len(prompts))
        if len(prompts) > 3:
            raise torch.OutOfMemoryError("oom")
        return [GuardVerdict("Safe", False, "", p) for p in prompts]

    j._judge_batch = batch
    out = j.judge([f"p{i}" for i in range(10)], ["r"] * 10, batch_size=8)
    assert [v.raw for v in out] == [f"p{i}" for i in range(10)] and max(sizes[1:]) <= 4


@pytest.mark.model
def test_optimize_continues_after_a_failed_trial(tiny_dir, tmp_path, monkeypatch):
    from test_engine import write_config

    from big_brother.core import engine
    from big_brother.modifiers.rosi import ROSI

    real = ROSI.modify_model
    calls = {"n": 0}

    def flaky(self, ctx, params):
        calls["n"] += 1
        if calls["n"] == 2:
            raise RuntimeError("transient failure")
        return real(self, ctx, params)

    monkeypatch.setattr(ROSI, "modify_model", flaky)
    path = engine.optimize(write_config(tiny_dir, tmp_path / "a", n_trials=3))
    study = engine.open_study(path)
    assert engine._completed(study) == 2  # one trial failed and was recorded, the study went on
    failed = [t for t in study.trials if "error" in t.user_attrs]
    assert len(failed) == 1 and "transient failure" in failed[0].user_attrs["error"]

    def broken(self, ctx, params):
        raise RuntimeError("deterministic bug")

    monkeypatch.setattr(ROSI, "modify_model", broken)
    with pytest.raises(RuntimeError, match="deterministic bug"):
        engine.optimize(write_config(tiny_dir, tmp_path / "b", n_trials=5))
