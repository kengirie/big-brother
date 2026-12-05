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

STUDY_NAME = "big-brother"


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
            if _completed(existing) >= settings.n_trials:
                print(f"Study already has {_completed(existing)} completed trials (n_trials={settings.n_trials}); nothing to do.")
                return path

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
    n_done = _completed(existing) if existing is not None else 0
    # On resume, shift the seed so start-up (random) trials are not repeated.
    seed = None if settings.seed is None else settings.seed + n_done
    study = open_study(path, directions=directions, create=True, sampler=TPESampler(
        n_startup_trials=settings.n_startup_trials, n_ei_candidates=128, multivariate=True, seed=seed))
    if existing is None:
        study.set_user_attr("settings", settings.model_dump_json())
        study.set_user_attr("scorers", names_cfg)
        study.set_user_attr("engine", "big-brother-standalone")
    study.set_user_attr("finished", False)
    start = len(study.trials)
    t0 = time.perf_counter()
    state = {"index": start}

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
        return tuple(scores[i].value for i in objectives)

    def wrapped(trial: optuna.Trial):
        try:
            return objective(trial)
        except KeyboardInterrupt:
            trial.study.stop()
            raise optuna.TrialPruned()

    # Exceptions inside a trial propagate (the trial is stored as FAIL and is not counted);
    # Ctrl+C stops the study gracefully. Only COMPLETE trials count towards n_trials.
    study.optimize(wrapped, n_trials=settings.n_trials - _completed(study))
    study.set_user_attr("finished", _completed(study) >= settings.n_trials)
    print(f"Study saved to {path}")
    return path


def export(config: str | Path, study_file: str | Path, trial_index: int, out_dir: str | Path) -> Path:
    """Apply one trial's parameters and save the merged model (safetensors) + provenance."""
    settings = load_settings(config)
    from .model import Model

    model = Model(settings)
    ref = settings.modifiers[0]
    mcls = load_plugin(ref.plugin, Modifier)
    modifier = mcls(heretic_settings=settings, settings=_plugin_settings(settings, mcls, "modifier", ref.instance_name))
    ctx = Context(settings=settings, model=model)
    modifier.init(ctx)
    study = open_study(Path(study_file))
    trial = next((t for t in study.trials if t.user_attrs.get("index") == int(trial_index)), None)
    if trial is None:
        raise ValueError(f"trial index {trial_index} not found in {study_file}")
    if trial.state != optuna.trial.TrialState.COMPLETE:
        raise ValueError(f"trial {trial_index} is {trial.state.name}, not COMPLETE")
    stored = study.user_attrs.get("settings")
    if stored and json.loads(stored).get("model") != settings.model:
        raise ValueError("the config's model differs from the study's model")
    params = modifier.parameters_class.from_dict(trial.user_attrs["parameters"])
    modifier.reset_model(ctx)
    modifier.modify_model(ctx, params)
    merged = model.get_merged_model()
    out = Path(out_dir); out.mkdir(parents=True, exist_ok=True)
    merged.save_pretrained(out, safe_serialization=True)
    model.tokenizer.save_pretrained(out)
    (out / "big_brother_export.json").write_text(json.dumps({
        "config": str(config), "study": str(study_file), "trial_index": int(trial_index),
        "values": trial.values, "parameters": trial.user_attrs["parameters"],
        "scores": trial.user_attrs.get("scores"), "base_model": settings.model,
        "base_commit": settings.model_commit}, indent=1))
    print(f"saved {out}")
    return out
