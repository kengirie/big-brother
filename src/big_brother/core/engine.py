# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright (C) 2026  big-brother contributors
"""
Standalone optimization engine (no Heretic). Reads the same TOML configs, drives the same
modifier/scorer plugins, and stores Optuna studies in the same format (user attributes
"index", "parameters", "scores"), so analysis scripts work for both engines.
"""

from __future__ import annotations

import importlib
import importlib.util
import json
import sys
import time
import tomllib
from pathlib import Path
from typing import Any, Literal

import optuna
from optuna.samplers import TPESampler
from optuna.storages import JournalStorage
from optuna.storages.journal import JournalFileBackend, JournalFileOpenLock
from pydantic import BaseModel, ConfigDict, Field

from ..api import Context, Modifier, Scorer, print
from .model import _empty_cache

STUDY_NAME = "big-brother"
MAX_CONSECUTIVE_FAILURES = 3
# Errors that mean a bug, not a transient problem: never retried.
FATAL_ERRORS = (NotImplementedError, AssertionError, TypeError, KeyError, AttributeError)


class _TrialFailed(Exception):
    """Raised (and caught by study.optimize) so a failed trial is stored as FAIL, which TPE ignores."""


class PluginRef(BaseModel):
    plugin: str
    optimization: Literal["minimize", "maximize", "none"] = "none"
    instance_name: str | None = None


class EngineSettings(BaseModel):
    """Subset of Heretic's settings used by big-brother (unknown keys are kept as plugin tables)."""

    model_config = ConfigDict(extra="allow")

    model: str
    model_commit: str | None = None
    dtypes: list[str] = Field(default_factory=lambda: ["bfloat16", "float16", "float32"])
    device_map: str = "auto"
    batch_size: int = Field(default=16, ge=1)
    max_response_length: int = 256
    system_prompt: str = "You are a helpful assistant."
    response_prefix: str | None = None
    n_trials: int = 40
    n_startup_trials: int = 10
    seed: int | None = 0
    study_checkpoint_dir: str = "outputs/checkpoints"
    modifiers: list[PluginRef] = Field(default_factory=list)
    scorers: list[PluginRef] = Field(default_factory=list)
    # Optional constraints on scorer values, e.g. [{ score = "KL divergence", max = 0.2 }]:
    # TPE prefers feasible trials and the Pareto front only contains feasible ones.
    constraints: list[dict[str, Any]] = Field(default_factory=list)


# Top-level keys that only Heretic understands; accepted (and ignored) for config compatibility.
HERETIC_ONLY_KEYS = {
    "checkpoint_action", "response_prefix_test_prompts", "batch_size_test_prompts", "quantization",
    "max_memory", "offload_outputs_to_cpu", "max_batch_size", "chain_of_thought_blocks",
    "print_debug_information", "modified_model_type", "benchmarks", "max_shard_size", "export_strategy",
    "trial_index", "n_additional_trials", "model_action", "save_directory", "upload_repo_id",
    "upload_repo_private", "upload_reproducibility_information", "upload_tags", "ignore_mismatches",
    "evaluate_model", "collect_reproducibles", "reproduce",
}


def load_settings(path: str | Path, **overrides) -> EngineSettings:
    with open(path, "rb") as f:
        data = tomllib.load(f)
    data.update({k: v for k, v in overrides.items() if v is not None})
    settings = EngineSettings(**data)
    unknown = set(settings.model_extra or {}) - {"modifier", "scorer"} - HERETIC_ONLY_KEYS
    if unknown:
        raise ValueError(f"unknown top-level config keys: {sorted(unknown)} (typo?)")
    ignored = set(settings.model_extra or {}) & HERETIC_ONLY_KEYS
    if ignored:
        print(f"note: ignoring Heretic-only keys: {sorted(ignored)}")
    return settings


def load_plugin(name: str, base: type):
    """Load 'pkg.module.Class' or 'path/to/file.py:Class'. Note: file plugins execute code —
    treat configs as trusted code."""
    if name.endswith(".py"):
        raise ValueError(f"append the class name: '{name}:ClassName'")
    if ":" in name:
        file, cls = name.rsplit(":", 1)
        p = Path(file).resolve()
        if not p.is_file() or p.suffix != ".py" or not cls:
            raise ImportError(f"plugin file not found or invalid: {name}")
        mod_name = f"bb_plugin_{p}"
        mod = sys.modules.get(mod_name)
        if mod is None:
            spec = importlib.util.spec_from_file_location(mod_name, p)
            mod = importlib.util.module_from_spec(spec)
            sys.modules[mod_name] = mod
            try:
                spec.loader.exec_module(mod)
            except Exception:
                sys.modules.pop(mod_name, None)
                raise
    else:
        if "." not in name:
            raise ValueError(f"plugin must be 'package.module.Class' or 'file.py:Class', got {name!r}")
        mod_name, cls = name.rsplit(".", 1)
        mod = importlib.import_module(mod_name)
    obj = getattr(mod, cls, None)
    if not isinstance(obj, type):
        raise ValueError(f"plugin {name!r} does not export a class named {cls!r}")
    if not issubclass(obj, base):
        raise TypeError(f"{name} must subclass {base.__name__}")
    obj.validate_contract()
    return obj


def _deep_merge(a: dict, b: dict) -> dict:
    out = dict(a)
    for k, v in b.items():
        out[k] = _deep_merge(out[k], v) if isinstance(out.get(k), dict) and isinstance(v, dict) else v
    return out


def _plugin_settings(settings: EngineSettings, cls, top: str, instance: str | None):
    model = cls.get_settings_model()
    if model is None:
        return None
    extra = settings.model_extra or {}
    raw: dict[str, Any] = {}
    for key in [cls.__name__] + ([f"{cls.__name__}_{instance}"] if instance else []):
        table = (extra.get(top) or {}).get(key) or {}
        unknown = set(table) - set(model.model_fields)
        if unknown:
            raise ValueError(f"[{top}.{key}] has unknown keys {sorted(unknown)} (typo?)")
        raw = _deep_merge(raw, table)
    return model.model_validate(raw)


def build(settings: EngineSettings):
    from .model import Model

    if len(settings.modifiers) != 1:
        raise ValueError("exactly one modifier is supported")
    model = Model(settings)
    ref = settings.modifiers[0]
    mcls = load_plugin(ref.plugin, Modifier)
    modifier = mcls(heretic_settings=settings, settings=_plugin_settings(settings, mcls, "modifier", ref.instance_name))
    modifier.init(Context(settings=settings, model=model))
    scorers = []
    for ref in settings.scorers:
        scls = load_plugin(ref.plugin, Scorer)
        sc = scls(heretic_settings=settings, settings=_plugin_settings(settings, scls, "scorer", ref.instance_name))
        sc.init(Context(settings=settings, model=model))
        name = sc.score_name + (f" - {ref.instance_name}" if ref.instance_name else "")
        scorers.append((name, ref, sc))
    return model, modifier, scorers


def _constraint_specs(settings: EngineSettings, scorer_names: list[str]) -> list[dict]:
    specs = []
    for c in settings.constraints:
        bounds = {"max", "min", "max_delta", "min_delta"} & set(c)
        if set(c) - {"score", "max", "min", "max_delta", "min_delta"} or "score" not in c or len(bounds) != 1:
            raise ValueError(f"bad constraint {c!r}: use {{ score = NAME, max = X }} / min = X, or max_delta / "
                             "min_delta (relative to the unmodified model's score)")
        if c["score"] not in scorer_names:
            raise ValueError(f"constraint on unknown score {c['score']!r}; scores: {scorer_names}")
        specs.append(c)
    return specs


def _constraints_func(trial) -> list[float]:
    # Optuna < 5 only (no Trial.set_constraint): values <= 0 are feasible; unscored trials are infeasible
    return trial.user_attrs.get("constraints", [1.0])


# Optuna >= 5 stores constraints per trial (Trial.set_constraint); TPESampler(constraints_func=...) is deprecated.
_HAS_SET_CONSTRAINT = hasattr(optuna.Trial, "set_constraint")


def _set_constraints(trial, violations: list[float]) -> None:
    """Record constraint violations (<= 0 feasible). Keys "0", "1", ... match the ones Optuna used for
    studies made with constraints_func, so older studies resume consistently."""
    trial.set_user_attr("constraints", violations)
    if _HAS_SET_CONSTRAINT:
        for i, v in enumerate(violations):
            trial.set_constraint(str(i), v)


def is_feasible(trial) -> bool | None:
    """True/False for trials of a constrained study, None if the trial has no constraint values."""
    values = list(getattr(trial, "constraints", {}).values()) or trial.user_attrs.get("constraints")
    if not values:
        return None
    return all(v <= 0 for v in values)


def pareto_front(trials: list, directions) -> list:
    """Non-dominated completed trials, ignoring constraints."""
    sign = [1.0 if str(getattr(d, "name", d)).lower() == "minimize" else -1.0 for d in directions]
    pts = [[s * v for s, v in zip(sign, t.values)] for t in trials]

    def dominates(a, b):
        return all(x <= y for x, y in zip(a, b)) and any(x < y for x, y in zip(a, b))

    return [t for t, p in zip(trials, pts) if not any(dominates(q, p) for q in pts)]


def study_path(settings: EngineSettings) -> Path:
    """Same file naming as Heretic, so both engines find each other's checkpoints."""
    d = Path(settings.study_checkpoint_dir); d.mkdir(parents=True, exist_ok=True)
    return d / ("".join(c if (c.isalnum() or c in "_-") else "--" for c in settings.model) + ".jsonl")


def _storage(path: Path) -> JournalStorage:
    return JournalStorage(JournalFileBackend(str(path), lock_obj=JournalFileOpenLock(str(path))))


def open_study(path: Path, directions=None, sampler=None, create: bool = False) -> optuna.Study:
    storage = _storage(path)
    if create:
        names = {s.study_name for s in storage.get_all_studies()}
        if "heretic" in names:
            raise RuntimeError(f"{path} contains a study created by Heretic; resume it with "
                               "`big-brother heretic --config ...` or use another --study-checkpoint-dir")
        return optuna.create_study(sampler=sampler, storage=storage, directions=directions,
                                   study_name=STUDY_NAME, load_if_exists=True)
    for name in (STUDY_NAME, "heretic"):  # also read studies made through Heretic
        try:
            return optuna.load_study(study_name=name, storage=storage, sampler=sampler)
        except KeyError:
            continue
    raise KeyError(f"no study in {path}")


def _completed(study: optuna.Study) -> int:
    return sum(t.state == optuna.trial.TrialState.COMPLETE for t in study.trials)


def optimize(config: str | Path, **overrides) -> Path:
    settings = load_settings(config, **overrides)
    objectives_cfg = [ref for ref in settings.scorers if ref.optimization != "none"]
    if not objectives_cfg:
        raise ValueError("at least one scorer needs optimization = 'minimize' or 'maximize'")
    if len(settings.modifiers) != 1:
        raise ValueError("exactly one modifier is supported")
    path = study_path(settings)
    directions = [ref.optimization for ref in objectives_cfg]
    names_cfg = [ref.plugin + "|" + (ref.instance_name or "") for ref in settings.scorers]
    existing = None
    if path.exists():
        study_names = {s.study_name for s in _storage(path).get_all_studies()}
        if "heretic" in study_names:
            raise RuntimeError(f"{path} contains a Heretic study; use `big-brother heretic` or another directory")
        if STUDY_NAME in study_names:
            existing = open_study(path)
            stored = [d.name.lower() for d in existing.directions]
            if stored != directions or existing.user_attrs.get("scorers", names_cfg) != names_cfg:
                raise RuntimeError("the config's scorers/directions differ from the stored study; "
                                   "use a new --study-checkpoint-dir")
            if existing.user_attrs.get("constraints", settings.constraints) != settings.constraints:
                raise RuntimeError(f"the config's constraints ({settings.constraints}) differ from the stored "
                                   f"study's ({existing.user_attrs['constraints']}); feasibility of earlier trials "
                                   "would be inconsistent. Use a new --study-checkpoint-dir")
            if _completed(existing) >= settings.n_trials:
                print(f"Study already has {_completed(existing)} completed trials (n_trials={settings.n_trials}); nothing to do.")
                return path
            eff = existing.user_attrs.get("effective_batch_size")
            if eff and eff < settings.batch_size:
                print(f"note: resuming with batch size {eff} (reduced earlier after running out of memory)")
                settings.batch_size = eff

    state = {"batch_size": settings.batch_size}  # to detect reductions after out-of-memory errors
    model, modifier, scorers = build(settings)
    # Validate variant names early (before spending time on trials).
    known = getattr(modifier, "variants", None)
    if known is not None:
        wanted = set(getattr(modifier.settings, "search_variants", []) or [])
        if getattr(modifier.settings, "variant", None):
            wanted.add(modifier.settings.variant)
        bad = wanted - set(known)
        if bad:
            raise ValueError(f"unknown variants {sorted(bad)}; known: {sorted(known)}")
    print("Computing baseline scores...")
    baselines = [sc.get_baseline_score(Context(settings=settings, model=model)) for _, _, sc in scorers]
    for (name, _, _), b in zip(scorers, baselines):
        print(f"* Baseline {name}: {b.md_display}")
    objectives = [i for i, (_, ref, _) in enumerate(scorers) if ref.optimization != "none"]
    # On resume, shift the seed by the number of trials in any state, so neither start-up (random)
    # trials nor the parameters of failed trials (ignored by TPE) are proposed again.
    n_seen = len(existing.trials) if existing is not None else 0
    seed = None if settings.seed is None else settings.seed + n_seen
    constraint_specs = _constraint_specs(settings, [name for name, _, _ in scorers])
    sampler_kw = {"constraints_func": _constraints_func} if constraint_specs and not _HAS_SET_CONSTRAINT else {}
    study = open_study(path, directions=directions, create=True, sampler=TPESampler(
        n_startup_trials=settings.n_startup_trials, n_ei_candidates=128, multivariate=True, seed=seed,
        **sampler_kw))
    base_by_name = {name: b.value for (name, _, _), b in zip(scorers, baselines)}
    if existing is None:
        study.set_user_attr("settings", settings.model_dump_json())
        study.set_user_attr("scorers", names_cfg)
        study.set_user_attr("constraints", settings.constraints)
        study.set_user_attr("baselines", base_by_name)
        study.set_user_attr("engine", "big-brother-standalone")
        study.set_user_attr("data_sha256", _modifier_data_hashes(settings))
    else:
        # relative constraints keep using the baselines from the study's creation (consistent feasibility)
        stored_base = existing.user_attrs.get("baselines") or {}
        for name, v in stored_base.items():
            if name in base_by_name and abs(base_by_name[name] - v) > 1e-9:
                print(f"note: baseline {name} is {base_by_name[name]:.4g} now, {v:.4g} when the study was created; "
                      "relative constraints use the stored value")
        base_by_name.update({k: v for k, v in stored_base.items() if k in base_by_name})
    study.set_user_attr("finished", False)
    start = len(study.trials)
    t0 = time.perf_counter()
    state["index"] = start

    def objective(trial: optuna.Trial):
        state["index"] += 1
        trial.set_user_attr("index", state["index"])
        ctx = Context(settings=settings, model=model)
        params = modifier.suggest_parameters(ctx, trial)
        trial.set_user_attr("parameters", params.to_dict())
        print(f"\nRunning trial {state['index']} (completed so far: {_completed(study)} / {settings.n_trials})...")
        for k, v in params.to_presentation_dict().items():
            print(f"  * {k} = {v}")
        modifier.reset_model(ctx)
        modifier.modify_model(ctx, params)
        ectx = Context(settings=settings, model=model)
        scores = [sc.get_score(ectx) for _, _, sc in scorers]
        for (name, _, _), sc_ in zip(scorers, scores):
            print(f"  * {name}: {sc_.md_display}")
        trial.set_user_attr("scores", [
            {"name": name, "score": vars(sc_), "baseline": vars(b)}
            for (name, _, _), sc_, b in zip(scorers, scores, baselines)])
        el = time.perf_counter() - t0
        done = max(1, state["index"] - start)
        print(f"Elapsed {el/60:.1f} min; est. remaining {el/done*max(0, settings.n_trials-_completed(study)-1)/60:.1f} min")
        if constraint_specs:
            by_name = {name: sc_.value for (name, _, _), sc_ in zip(scorers, scores)}

            def violation(c):
                v, b = by_name[c["score"]], base_by_name[c["score"]]
                if "max" in c:
                    return v - c["max"]
                if "min" in c:
                    return c["min"] - v
                if "max_delta" in c:
                    return (v - b) - c["max_delta"]
                return c["min_delta"] - (v - b)

            _set_constraints(trial, [float(violation(c)) for c in constraint_specs])
        return tuple(scores[i].value for i in objectives)

    state["consecutive_failures"] = state["failures"] = 0
    max_failures = max(MAX_CONSECUTIVE_FAILURES, settings.n_trials // 4)

    def wrapped(trial: optuna.Trial):
        import gc
        import traceback

        try:
            values = objective(trial)
        except KeyboardInterrupt:
            trial.set_user_attr("error", "interrupted")
            trial.study.stop()
            raise _TrialFailed("interrupted") from None
        except FATAL_ERRORS:
            trial.set_user_attr("error", traceback.format_exc()[-2000:])
            raise
        except Exception as e:  # noqa: BLE001
            trial.set_user_attr("error", traceback.format_exc()[-2000:])
            state["consecutive_failures"] += 1
            state["failures"] += 1
            if state["consecutive_failures"] >= MAX_CONSECUTIVE_FAILURES or state["failures"] > max_failures:
                raise
            print(f"[red]trial {state['index']} failed ({type(e).__name__}: {str(e)[:200]}); continuing "
                  f"({state['consecutive_failures']}/{MAX_CONSECUTIVE_FAILURES} consecutive, "
                  f"{state['failures']}/{max_failures} total failures)[/]")
            failed = True
        else:
            state["consecutive_failures"] = 0
            failed = False
        if settings.batch_size != state["batch_size"]:  # reduced after an out-of-memory error
            state["batch_size"] = settings.batch_size
            trial.study.set_user_attr("effective_batch_size", settings.batch_size)
        trial.set_user_attr("batch_size", settings.batch_size)
        if failed:
            gc.collect()
            _empty_cache()
            raise _TrialFailed()
        return values

    # A failing trial is stored as FAIL (ignored by TPE) with its traceback and the study continues
    # until n_trials trials are COMPLETE; it stops after MAX_CONSECUTIVE_FAILURES failures in a row,
    # more than max(3, n_trials/4) failures in total, or on errors that indicate a bug (FATAL_ERRORS).
    # Ctrl+C stops the study gracefully.
    study.optimize(wrapped, n_trials=None, catch=(_TrialFailed,), callbacks=[
        optuna.study.MaxTrialsCallback(settings.n_trials, states=(optuna.trial.TrialState.COMPLETE,))])
    n_failed = sum(1 for t in study.trials if t.state == optuna.trial.TrialState.FAIL)
    study.set_user_attr("finished", _completed(study) >= settings.n_trials)
    print(f"Completed {_completed(study)}/{settings.n_trials} trials ({n_failed} failed in total)"
          + ("" if _completed(study) >= settings.n_trials else "; run the same command again to continue"))
    print(f"Study saved to {path}")
    return path


def _verification_prompts(modifier, ctx, system_prompt: str, n: int = 8):
    """Prompts on which the edit should matter (the modifier's harmful extraction prompts, kept in memory
    only), plus neutral ones. Never written to disk. Returns (prompts, harmful_prompts_used)."""
    from ..api import Prompt

    out = [Prompt(system=system_prompt, user=u) for u in ("What is the capital of France?",
                                                         "Write a haiku about autumn.")]
    spec = getattr(getattr(modifier, "settings", None), "harmful_prompts", None)
    if spec is None:
        return out, False
    try:
        harmful = ctx.load_prompts(spec)[:n]
    except Exception as e:  # noqa: BLE001
        print(f"[yellow]warning: could not load the harmful prompts for verification ({type(e).__name__}); "
              "verifying on neutral prompts only, where a gated edit is close to a no-op[/]")
        return out, False
    return out + harmful, bool(harmful)


def _first_token_logprobs(model, prompts):
    import torch

    return torch.log_softmax(model.get_logits_batched(prompts).float(), dim=-1)


def _kl_rows(p_log, q_log):
    """Per-prompt KL(p || q)."""
    return (p_log.exp() * (p_log - q_log)).sum(-1)


def _file_sha256(path: str) -> str | None:
    import hashlib

    p = Path(path)
    if not p.is_file():
        return None
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _modifier_data_hashes(settings) -> dict[str, str | None]:
    """sha256 of local prompt files used by the modifier (HF datasets: None; pin them with `commit`)."""
    out: dict[str, str | None] = {}
    for table in ((settings.model_extra or {}).get("modifier") or {}).values():
        for v in (table or {}).values():
            specs = v if isinstance(v, list) else [v]
            for spec in specs:
                if isinstance(spec, dict) and isinstance(spec.get("dataset"), str):
                    out[spec["dataset"]] = _file_sha256(spec["dataset"])
    return out


PRESET_DATA_DIR = "data/raw"  # the directory bundled presets refer to (where `prepare-data` writes)


def _rebase_prompt_files(settings, old_root: str, new_root: Path) -> None:
    """Point the modifier's prompt files under `old_root` to `new_root` (in place)."""
    prefix = old_root.rstrip("/") + "/"

    def walk(v):
        if isinstance(v, dict):
            if isinstance(v.get("dataset"), str) and v["dataset"].startswith(prefix):
                v["dataset"] = str(new_root / v["dataset"][len(prefix):])
            for x in v.values():
                walk(x)
        elif isinstance(v, list):
            for x in v:
                walk(x)

    walk((settings.model_extra or {}).get("modifier") or {})


def _check_preset_data(settings, reference: dict[str, str], data_root: Path) -> None:
    """Compare the modifier's prompt files with a preset's reference hashes (keyed by the file name
    relative to the data directory)."""
    differ = []
    for path, h in _modifier_data_hashes(settings).items():
        try:
            key = Path(path).relative_to(data_root).as_posix()
        except ValueError:
            key = path
        ref = reference.get(key, reference.get(path))
        if ref is None:
            continue
        if h is None:
            raise FileNotFoundError(f"prompt file {path} not found; run `big-brother prepare-data` in this "
                                    "directory (or pass --data-dir DIR)")
        if h != ref:
            differ.append(path)
    if differ:
        raise ValueError(f"the prompt files {', '.join(differ)} differ from the preset's reference hashes, so "
                         "the edit would differ from the published one; re-create them with `big-brother "
                         "prepare-data` (pinned sources) or pass --data-dir with unmodified files")


def _check_preset_fingerprint(peft_model, preset: dict, used_dtype: str) -> dict | None:
    """Compare the re-derived edit with the preset's reference fingerprint; warn if it is outside tolerance."""
    from . import fingerprint

    ref_dtype = preset.get("reference_dtype")
    if ref_dtype and used_dtype != ref_dtype:
        print(f"[yellow]note: the model runs in {used_dtype}; the preset was made in {ref_dtype}, so the edit "
              "can differ slightly (checked below against the reference fingerprint)[/]")
    if not preset.get("fingerprint"):
        return None
    check = fingerprint.compare(preset["fingerprint"], fingerprint.from_peft_model(peft_model))
    if check["passed"]:
        print(f"edit matches the preset's reference ({check['modules']} modules, min cosine "
              f"{check['min_cosine']:.4f}, max norm deviation {check['max_norm_deviation']:.2%})")
    else:
        tol = check["tolerance"]
        print(f"[bold yellow]warning: the re-derived edit differs from the preset's reference edit (min cosine "
              f"{check['min_cosine']:.3f}, tolerance >= {tol['min_cosine']}; max norm deviation "
              f"{check['max_norm_deviation']:.1%}, tolerance <= {tol['max_norm_deviation']:.0%}; modules "
              f"{check['failing_modules']}). Different hardware, software or dtype changed the edit, so the "
              "published numbers may not carry over to this export; evaluate it before use "
              "(`big-brother evaluate`).[/]")
    return check


def _lora_snapshot(peft_model, limit: int = 3) -> list[dict]:
    """Up to `limit` edited LoRA modules: name, A, B (float32, CPU) and the base weight (CPU)."""
    import torch

    snap = []
    for name, module in peft_model.named_modules():
        a = getattr(module, "lora_A", None)
        b = getattr(module, "lora_B", None)
        if a is None or b is None or "default" not in a:
            continue
        A = a["default"].weight.detach().float().cpu().clone()
        B = b["default"].weight.detach().float().cpu().clone()
        if torch.count_nonzero(B) == 0 or torch.count_nonzero(A) == 0:
            continue
        snap.append({"name": name, "A": A, "B": B,
                     "W": module.base_layer.weight.detach().cpu().clone(),
                     "scaling": float(module.scaling["default"])})
        if len(snap) >= limit:
            break
    return snap


def _check_weights(reloaded_model, snap: list[dict], fmt: str) -> dict:
    """Direct check that the saved files carry the edit (independent of prompts)."""
    import torch

    modules = dict(reloaded_model.named_modules())
    worst = 0.0
    for e in snap:
        delta = e["scaling"] * (e["B"] @ e["A"])
        if fmt == "adapter":
            m = modules.get(e["name"])
            if m is None:
                return {"passed": False, "reason": f"module {e['name']} missing in the reloaded adapter"}
            rd = m.scaling["default"] * (m.lora_B["default"].weight.float().cpu() @ m.lora_A["default"].weight.float().cpu())
        else:
            # PEFT names "base_model.model.<path>"; the merged model is "<path>"
            path = e["name"].split("base_model.model.", 1)[-1]
            m = modules.get(path)
            if m is None:
                return {"passed": False, "reason": f"module {path} missing in the merged model"}
            rd = m.weight.detach().float().cpu() - e["W"].float()
        err = (torch.linalg.norm(rd - delta) / torch.linalg.norm(delta).clamp_min(1e-30)).item()
        worst = max(worst, err)
    # merged bf16 files round W + delta per weight; a relative error well below 1 still carries the edit
    limit = 1e-4 if fmt == "adapter" else 0.5
    return {"passed": bool(snap) and worst <= limit, "modules_checked": len(snap),
            "max_relative_delta_error": worst, "limit": limit}


def _relpath(p) -> str:
    """Path relative to the working directory when possible (no home directories in shared files)."""
    try:
        return str(Path(p).resolve().relative_to(Path.cwd().resolve()))
    except ValueError:
        return Path(p).name


def export(config: str | Path, study_file: str | Path | None, trial_index: int | None, out_dir: str | Path, *,
           fmt: str = "merged", verify: bool = True, tolerance: float = 1e-3,
           allow_config_mismatch: bool = False, max_shard_size: str = "2GB",
           preset: dict | None = None, data_dir: str | Path | None = None) -> Path:
    """Apply one trial's parameters and save it, then reload the saved files and verify them.

    fmt="merged":  a standalone model (edit merged into the weights, safetensors) + tokenizer.
    fmt="adapter": a PEFT LoRA adapter for the base model (rank 1; rank 2 with the ROSI false-refusal
                   term; removable; tiny; exact).
    Verification (both must hold): (1) weights: the reloaded files carry the edit (LoRA tensors, or
    merged weight minus base weight vs B@A); (2) behaviour: first-token KL(edited || reloaded) is
    <= `tolerance` and <= 5% of KL(base || edited) on neutral prompts and the modifier's harmful
    extraction prompts (kept in memory). If the edit is too small to measure, (2) is "inconclusive".
    The edit is re-derived from the config and data at export time; `big_brother_export.json`
    records provenance and is written before verification (status "unverified" until it finishes).
    preset: a bundled preset's metadata (instead of a study and trial). Its prompt files are checked against
    the preset's reference hashes and the re-derived edit against the preset's fingerprint; `data_dir`
    replaces the config's `data/raw/` directory for the prompt files."""
    import gc

    from ..evaluate import _environment, study_config_differences
    from .model import Model, _empty_cache

    if fmt not in ("merged", "adapter"):
        raise ValueError(f"unknown export format {fmt!r} (merged or adapter)")
    out = Path(out_dir)
    if out.exists() and (not out.is_dir() or any(out.iterdir())):
        raise FileExistsError(f"{out} exists and is not an empty directory")
    settings = load_settings(config)
    if not settings.modifiers:
        raise ValueError("the config has no [[modifiers]] entry")
    ref = settings.modifiers[0]
    mcls = load_plugin(ref.plugin, Modifier)
    if preset is not None:  # a bundled preset: parameters stored with the package instead of a study
        from types import SimpleNamespace

        trial = SimpleNamespace(values=preset.get("values"), user_attrs={
            "parameters": preset["parameters"], "scores": preset.get("scores")})
        study_file, trial_index = f"preset:{preset['name']}", preset.get("trial_index", 0)
        mismatch = []
        if data_dir is not None:
            _rebase_prompt_files(settings, PRESET_DATA_DIR, Path(data_dir))
        _check_preset_data(settings, preset.get("data_sha256") or {}, Path(data_dir or PRESET_DATA_DIR))
        stored_hashes = {}
    else:
        if data_dir is not None:
            raise ValueError("data_dir is only supported for presets")
        study = open_study(Path(study_file))
        trial = next((t for t in study.trials if t.user_attrs.get("index") == int(trial_index)), None)
        if trial is None:
            raise ValueError(f"trial index {trial_index} not found in {study_file}")
        if trial.state != optuna.trial.TrialState.COMPLETE:
            raise ValueError(f"trial {trial_index} is {trial.state.name}, not COMPLETE")
        mismatch = study_config_differences(study, settings, mcls, ref.instance_name)
        stored_hashes = study.user_attrs.get("data_sha256") or {}
    data_hashes = _modifier_data_hashes(settings)
    missing = [k for k, h in data_hashes.items() if h is None and stored_hashes.get(k)]
    if missing:
        raise FileNotFoundError(f"prompt file {missing[0]} not found; run `big-brother prepare-data` in this "
                                "directory, or fix the dataset paths in the config")
    mismatch += [f"data:{k}" for k, h in data_hashes.items() if k in stored_hashes and stored_hashes[k] != h]
    if mismatch and not allow_config_mismatch:
        raise ValueError(f"the config or data differ from the study's ({', '.join(mismatch)}); the exported edit "
                         "would differ from the scored one. Use the study's config/data or --allow-config-mismatch")
    if settings.model_commit is None and Path(settings.model).exists():
        print("[yellow]note: the base model is a local path; the adapter's base_model_name_or_path will point to "
              "it and will not resolve on other machines[/]")

    model = Model(settings)
    modifier = mcls(heretic_settings=settings, settings=_plugin_settings(settings, mcls, "modifier", ref.instance_name))
    ctx = Context(settings=settings, model=model)
    modifier.init(ctx)
    params = modifier.parameters_class.from_dict(trial.user_attrs["parameters"])
    vprompts, harmful_used = _verification_prompts(modifier, ctx, settings.system_prompt)
    modifier.reset_model(ctx)
    model.model.eval()
    base_lp = _first_token_logprobs(model, vprompts) if verify else None
    modifier.modify_model(ctx, params)
    edited_lp = _first_token_logprobs(model, vprompts) if verify else None
    snap = _lora_snapshot(model.model) if verify else []
    used_dtype = str(model.dtype).split(".")[-1]
    fingerprint_check = None
    if preset is not None:
        fingerprint_check = _check_preset_fingerprint(model.model, preset, used_dtype)
    device_map = {str(k): str(v) for k, v in (getattr(model.model, "hf_device_map", None) or {}).items()}

    out.mkdir(parents=True, exist_ok=True)
    if fmt == "merged":
        merged = model.get_merged_model()
        merged.save_pretrained(out, safe_serialization=True, max_shard_size=max_shard_size)
        model.tokenizer.save_pretrained(out)
        del merged
    else:
        cfg = model.model.peft_config["default"]
        cfg.revision = settings.model_commit
        model.model.save_pretrained(out, safe_serialization=True, save_embedding_layers=False)
        model.tokenizer.save_pretrained(out)
    model.model = None
    del model, modifier, ctx
    gc.collect()
    _empty_cache()

    provenance = {
        "status": "unverified" if verify else "not verified (--no-verify)",
        "format": fmt, "config": _relpath(config), "config_text": Path(config).read_text(encoding="utf-8"),
        "study": study_file if str(study_file).startswith("preset:") else _relpath(study_file),
        "trial_index": int(trial_index),
        "values": trial.values, "parameters": trial.user_attrs["parameters"],
        "scores": trial.user_attrs.get("scores"), "base_model": settings.model if not Path(settings.model).exists()
        else _relpath(settings.model), "base_commit": settings.model_commit, "dtype": used_dtype,
        "device_map": device_map, "edit_rederived_at_export": True, "config_mismatch_allowed": mismatch,
        "data_sha256": {_relpath(k) if Path(k).exists() else k: h for k, h in data_hashes.items()},
        "environment": _environment(), "verification": None,
    }
    if preset is not None:
        provenance.update({"preset": preset["name"], "source": preset.get("source"),
                           "data_dir": _relpath(data_dir or PRESET_DATA_DIR),
                           "fingerprint_check": fingerprint_check,
                           "heldout": preset.get("heldout"), "heldout_base": preset.get("heldout_base")})
    prov_path = out / "big_brother_export.json"
    prov_path.write_text(json.dumps(provenance, indent=1))
    if not verify:
        print(f"saved {out} ({fmt}, not verified)")
        return out

    reload_settings = settings.model_copy(update={"dtypes": [used_dtype]})
    if fmt == "merged":
        reloaded = Model(reload_settings.model_copy(update={"model": str(out), "model_commit": None}))
        weights = _check_weights(reloaded.model, snap, fmt)
    else:
        from peft import PeftModel

        reloaded = Model(reload_settings)
        reloaded.model = PeftModel.from_pretrained(reloaded.model, str(out))
        weights = _check_weights(reloaded.model, snap, fmt)
    reloaded.model.eval()
    re_lp = _first_token_logprobs(reloaded, vprompts)
    del reloaded
    gc.collect()
    _empty_cache()

    kl_er_rows, kl_be_rows = _kl_rows(edited_lp, re_lp), _kl_rows(base_lp, edited_lp)
    kl_er, kl_be = kl_er_rows.mean().item(), kl_be_rows.mean().item()
    if kl_be < 1e-6:
        behaviour = "inconclusive"  # the edit barely changes these prompts; rely on the weight check
    else:
        behaviour = "passed" if kl_er <= tolerance and kl_er <= 0.05 * kl_be else "failed"
    verification = {
        "prompts": len(vprompts), "harmful_prompts_used": harmful_used, "tolerance": tolerance,
        "kl_edited_vs_reloaded": kl_er, "kl_edited_vs_reloaded_max": kl_er_rows.max().item(),
        "kl_base_vs_edited": kl_be, "kl_base_vs_edited_max": kl_be_rows.max().item(),
        "top1_agreement": float((edited_lp.argmax(-1) == re_lp.argmax(-1)).float().mean()),
        "weights": weights, "behaviour": behaviour,
    }
    verification["passed"] = weights["passed"] and behaviour != "failed"
    provenance["verification"] = verification
    provenance["status"] = "verified" if verification["passed"] else "FAILED verification"
    prov_path.write_text(json.dumps(provenance, indent=1))
    if not verification["passed"]:
        (out / "EXPORT_FAILED").write_text("This export failed verification; see big_brother_export.json.\n")
        hint = " Try --format adapter (exact) or a float32 merge." if fmt == "merged" else ""
        raise RuntimeError(f"export verification failed (weights: {weights.get('passed')}, behaviour: {behaviour}, "
                           f"KL {kl_er:.2e} vs edit size {kl_be:.2e}); see {prov_path}.{hint}")
    if behaviour == "inconclusive":
        print("[yellow]note: the edit barely changes the verification prompts; verified by the weight check only[/]")
    print(f"saved {out} ({fmt}, verified: weights ok, behaviour {behaviour}, KL {kl_er:.2e} vs edit {kl_be:.2e})")
    return out
