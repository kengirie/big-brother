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


def test_run_batches_without_oom_matches_batchify():
    m = _FakeModel()
    out = m._run_batches(lambda b: list(b), list(range(19)))
    assert out == core_model._batchify(list(range(19)), 8) and m.settings.batch_size == 8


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
    assert core_model._is_oom(RuntimeError("MPS backend out of memory (MPS allocated: 20 GB)"))
    assert core_model._is_oom(RuntimeError("Invalid buffer size: 37.25 GiB"))
    assert core_model._is_oom(RuntimeError("CUDA error: CUBLAS_STATUS_ALLOC_FAILED when calling cublasCreate"))
    assert core_model._is_oom(RuntimeError("cuDNN error: CUDNN_STATUS_ALLOC_FAILED"))
    assert core_model._is_oom(RuntimeError("DefaultCPUAllocator: can't allocate memory: you tried to allocate"))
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
    sizes.clear()  # the reduced size is kept for the next call (no repeated OOM)
    j.judge(["a"] * 5, ["r"] * 5, batch_size=8)
    assert max(sizes) <= 2
    j._judge_batch = lambda *a: (_ for _ in ()).throw(ValueError("not an OOM"))
    with pytest.raises(ValueError):
        j.judge(["a"], ["r"])


def _flaky_modify(monkeypatch, fail_on, exc=RuntimeError("transient failure")):
    from big_brother.modifiers.rosi import ROSI

    real = ROSI.modify_model
    calls = {"n": 0}

    def flaky(self, ctx, params):
        calls["n"] += 1
        if calls["n"] in fail_on:
            raise exc
        return real(self, ctx, params)

    monkeypatch.setattr(ROSI, "modify_model", flaky)


@pytest.mark.model
def test_optimize_records_failures_as_fail_and_still_completes_n_trials(tiny_dir, tmp_path, monkeypatch):
    import optuna
    from test_engine import write_config

    from big_brother.core import engine

    _flaky_modify(monkeypatch, fail_on={2, 4, 5})  # fail, ok, fail, fail, ok...: counter resets on success
    path = engine.optimize(write_config(tiny_dir, tmp_path / "a", n_trials=4))
    study = engine.open_study(path)
    assert engine._completed(study) == 4 and study.user_attrs["finished"] is True
    failed = [t for t in study.trials if t.state == optuna.trial.TrialState.FAIL]
    assert len(failed) == 3 and all("transient failure" in t.user_attrs["error"] for t in failed)
    assert not any(t.state == optuna.trial.TrialState.PRUNED for t in study.trials)  # TPE ignores FAIL
    assert all(t.user_attrs["batch_size"] == 8 for t in study.trials)


@pytest.mark.model
def test_optimize_stops_on_repeated_or_fatal_errors(tiny_dir, tmp_path, monkeypatch):
    from test_engine import write_config

    from big_brother.core import engine

    _flaky_modify(monkeypatch, fail_on=set(range(100)), exc=RuntimeError("deterministic bug"))
    with pytest.raises(RuntimeError, match="deterministic bug"):
        engine.optimize(write_config(tiny_dir, tmp_path / "b", n_trials=5))
    monkeypatch.undo()
    _flaky_modify(monkeypatch, fail_on={1}, exc=TypeError("bad call"))
    with pytest.raises(TypeError):
        engine.optimize(write_config(tiny_dir, tmp_path / "c", n_trials=5))


@pytest.mark.model
def test_optimize_records_and_resumes_reduced_batch_size(tiny_dir, tmp_path, monkeypatch):
    from test_engine import write_config

    from big_brother.core import engine
    from big_brother.core.model import Model

    real = Model.get_responses
    state = {"oom": True}

    def oom_once(self, prompts, skip_special_tokens=False):
        if state["oom"] and len(prompts) > 4:
            state["oom"] = False
            raise torch.OutOfMemoryError("CUDA out of memory")
        return real(self, prompts, skip_special_tokens=skip_special_tokens)

    monkeypatch.setattr(Model, "get_responses", oom_once)
    cfg = write_config(tiny_dir, tmp_path / "d", n_trials=2)
    path = engine.optimize(cfg)
    study = engine.open_study(path)
    assert study.user_attrs["effective_batch_size"] == 4
    assert engine._completed(study) == 2


@pytest.mark.model
def test_resume_after_failures_proposes_new_parameters(tiny_dir, tmp_path, monkeypatch):
    import optuna
    from test_engine import write_config

    from big_brother.core import engine

    cfg = write_config(tiny_dir, tmp_path / "r", n_trials=2)
    _flaky_modify(monkeypatch, fail_on=set(range(100)), exc=RuntimeError("param-dependent failure"))
    with pytest.raises(RuntimeError):
        engine.optimize(cfg)
    monkeypatch.undo()
    path = engine.optimize(cfg)
    study = engine.open_study(path)
    failed = [t.params for t in study.trials if t.state == optuna.trial.TrialState.FAIL]
    done = [t.params for t in study.trials if t.state == optuna.trial.TrialState.COMPLETE]
    assert len(failed) == 3 and len(done) == 2
    assert all(d != f for d in done for f in failed)
