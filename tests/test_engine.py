"""Engine, plugin loading, CLI (tiny model on CPU)."""
import json
import subprocess
import sys
from pathlib import Path

import pytest

from big_brother.api import Modifier, Scorer
from big_brother.core import engine

pytestmark = pytest.mark.model


def write_config(tiny_dir, tmp_path, n_trials=3, extra=""):
    p = tiny_dir / "p"
    tmp_path.mkdir(parents=True, exist_ok=True)
    cfg = tmp_path / "c.toml"
    cfg.write_text(f'''
model = "{tiny_dir / 'tiny-qwen3'}"
dtypes = ["float32"]
device_map = "cpu"
batch_size = 8
max_response_length = 4
n_trials = {n_trials}
n_startup_trials = 2
seed = 0
study_checkpoint_dir = "{tmp_path / 'ckpt'}"
checkpoint_action = "continue"
modifiers = [ {{ plugin = "big_brother.modifiers.rosi.ROSI" }} ]
scorers = [
  {{ plugin = "big_brother.scorers.safety.HarmfulRefusal", optimization = "maximize", instance_name = "h" }},
  {{ plugin = "big_brother.scorers.safety.OverRefusal", optimization = "minimize", instance_name = "b" }},
  {{ plugin = "big_brother.scorers.safety.OverRefusal", optimization = "none", instance_name = "tracked" }},
]
[modifier.ROSI]
search_variants = ["contrast", "contrast_nullspace"]
nullspace_k = 4
components = ["attn.o_proj"]
[modifier.ROSI.harmless_prompts]
dataset = "{p / 'harmless.txt'}"
[modifier.ROSI.harmful_prompts]
dataset = "{p / 'harmful.txt'}"
[modifier.ROSI.borderline_prompts]
dataset = "{p / 'border.txt'}"
[scorer.OverRefusal]
judge = "keyword"
log_dir = "{tmp_path / 'logs'}"
[scorer.OverRefusal.prompts]
dataset = "{p / 'border.txt'}"
split = "[:8]"
[scorer.OverRefusal_tracked]
score_name = "Tracked"
[scorer.HarmfulRefusal_h]
judge = "keyword"
log_dir = "{tmp_path / 'logs'}"

[scorer.HarmfulRefusal_h.prompts]
dataset = "{p / 'harmful.txt'}"
split = "[:8]"
{extra}
''')
    return cfg


def test_settings_overrides_and_extra(tiny_dir, tmp_path):
    s = engine.load_settings(write_config(tiny_dir, tmp_path), n_trials=7, seed=None)
    assert s.n_trials == 7 and s.seed == 0          # None override is ignored
    assert s.model_extra["checkpoint_action"] == "continue"


def test_plugin_settings_merge(tiny_dir, tmp_path):
    from big_brother.scorers.safety import OverRefusal
    s = engine.load_settings(write_config(tiny_dir, tmp_path))
    base = engine._plugin_settings(s, OverRefusal, "scorer", None)
    inst = engine._plugin_settings(s, OverRefusal, "scorer", "tracked")
    assert base.score_name == "OverRefusal" and inst.score_name == "Tracked"
    assert inst.judge == "keyword"                  # inherited from [scorer.OverRefusal]


def test_load_plugin_forms(tmp_path):
    from big_brother.modifiers.rosi import ROSI
    assert engine.load_plugin("big_brother.modifiers.rosi.ROSI", Modifier) is ROSI
    f = tmp_path / "myplug.py"
    f.write_text("from big_brother.scorers.safety import OverRefusal as X\n")
    assert engine.load_plugin(f"{f}:X", Scorer).__name__ == "OverRefusal"
    with pytest.raises(TypeError):
        engine.load_plugin("big_brother.modifiers.rosi.ROSI", Scorer)


def test_optimize_resume_and_records(tiny_dir, tmp_path):
    cfg = write_config(tiny_dir, tmp_path, n_trials=2)
    path = engine.optimize(cfg)
    st = engine.open_study(path)
    assert [t.user_attrs["index"] for t in st.trials] == [1, 2]
    t = st.trials[0]
    assert [x["name"] for x in t.user_attrs["scores"]] == ["HarmfulRefusal - h", "OverRefusal - b", "Tracked - tracked"]
    assert len(t.values) == 2                       # 'none' scorer is not an objective
    assert set(t.user_attrs["parameters"]) >= {"direction_index", "distributions", "variant", "gate_offset"}
    # resume: two more trials, indices continue
    engine.optimize(cfg, n_trials=4)
    assert [t.user_attrs["index"] for t in engine.open_study(path).trials] == [1, 2, 3, 4]
    # rerun with the same n_trials does nothing
    engine.optimize(cfg, n_trials=4)
    assert len(engine.open_study(path).trials) == 4


def test_sampler_is_deterministic(tiny_dir, tmp_path):
    a = engine.open_study(engine.optimize(write_config(tiny_dir, tmp_path / "a", n_trials=3)))
    b = engine.open_study(engine.optimize(write_config(tiny_dir, tmp_path / "b", n_trials=3)))
    assert [t.params for t in a.trials] == [t.params for t in b.trials]
    assert [t.values for t in a.trials] == [t.values for t in b.trials]


def test_open_study_reads_heretic_name(tmp_path):
    import optuna
    from optuna.storages import JournalStorage
    from optuna.storages.journal import JournalFileBackend, JournalFileOpenLock
    f = tmp_path / "h.jsonl"
    st = JournalStorage(JournalFileBackend(str(f), lock_obj=JournalFileOpenLock(str(f))))
    optuna.create_study(study_name="heretic", storage=st)
    assert engine.open_study(f).study_name == "heretic"
    with pytest.raises(KeyError):
        engine.open_study(tmp_path / "empty.jsonl")


def test_export_writes_merged_model_and_provenance(tiny_dir, tmp_path):
    cfg = write_config(tiny_dir, tmp_path, n_trials=2)
    path = engine.optimize(cfg)
    out = engine.export(cfg, path, 2, tmp_path / "out")
    meta = json.loads((out / "big_brother_export.json").read_text())
    assert meta["trial_index"] == 2 and meta["format"] == "merged" and (out / "model.safetensors").exists()
    v = meta["verification"]
    assert v["passed"] and v["kl_edited_vs_reloaded"] <= 1e-3 and v["prompts"] == 2 + 8  # neutral + harmful extraction prompts
    assert "torch" in meta["environment"] and meta["config_text"].startswith("\nmodel")
    assert all(h and len(h) == 64 for h in meta["data_sha256"].values()) and meta["data_sha256"]
    from big_brother.core.model import Model
    from big_brother.core.engine import EngineSettings
    s = EngineSettings(model=str(out), dtypes=["float32"], device_map="cpu", batch_size=8)
    assert Model(s).get_layer_modules(0)  # loads fine, standard architecture
    with pytest.raises(FileExistsError):
        engine.export(cfg, path, 2, out)


def test_export_adapter_is_verified_and_removable(tiny_dir, tmp_path):
    cfg = write_config(tiny_dir, tmp_path, n_trials=2)
    path = engine.optimize(cfg)
    out = engine.export(cfg, path, 1, tmp_path / "ad", fmt="adapter")
    assert (out / "adapter_model.safetensors").exists() and (out / "adapter_config.json").exists()
    assert not (out / "model.safetensors").exists()
    meta = json.loads((out / "big_brother_export.json").read_text())
    assert meta["format"] == "adapter" and meta["verification"]["passed"]
    assert json.loads((out / "adapter_config.json").read_text())["r"] == 1


def test_export_verification_failure_and_guards(tiny_dir, tmp_path):
    cfg = write_config(tiny_dir, tmp_path, n_trials=2)
    path = engine.optimize(cfg)
    with pytest.raises(RuntimeError, match="verification failed"):
        engine.export(cfg, path, 1, tmp_path / "bad", tolerance=-1.0)
    # the provenance (with the failed verification) is still written for inspection
    bad = json.loads((tmp_path / "bad" / "big_brother_export.json").read_text())
    assert bad["verification"]["passed"] is False and bad["status"] == "FAILED verification"
    assert (tmp_path / "bad" / "EXPORT_FAILED").exists()
    with pytest.raises(ValueError, match="unknown export format"):
        engine.export(cfg, path, 1, tmp_path / "x", fmt="gguf")
    other = cfg.with_name("o.toml")
    other.write_text(cfg.read_text().replace("nullspace_k = 4", "nullspace_k = 2"))
    with pytest.raises(ValueError, match="differ from the study"):
        engine.export(other, path, 1, tmp_path / "y")
    # changed prompt data (hash recorded at optimize time) is caught too
    data = Path(json.loads((tmp_path / "bad" / "big_brother_export.json").read_text())["config_text"]
                .split('[modifier.ROSI.harmless_prompts]\ndataset = "')[1].split('"')[0])
    original = data.read_text()
    try:
        data.write_text(original + "one more prompt\n")
        with pytest.raises(ValueError, match="data:"):
            engine.export(cfg, path, 1, tmp_path / "z")
    finally:
        data.write_text(original)
    (tmp_path / "empty").mkdir()
    engine.export(cfg, path, 1, tmp_path / "empty", verify=False)  # an existing empty directory is fine
    (tmp_path / "afile").write_text("x")
    with pytest.raises(FileExistsError):
        engine.export(cfg, path, 1, tmp_path / "afile")
    out = engine.export(cfg, path, 1, tmp_path / "nv", verify=False)
    nv = json.loads((out / "big_brother_export.json").read_text())
    assert nv["verification"] is None and nv["status"].startswith("not verified")


@pytest.mark.parametrize("fmt", ["merged", "adapter"])
def test_export_bf16(tiny_dir, tmp_path, fmt):
    cfg = write_config(tiny_dir, tmp_path, n_trials=2, extra="")
    cfg.write_text(cfg.read_text().replace('dtypes = ["float32"]', 'dtypes = ["bfloat16"]'))
    path = engine.optimize(cfg)
    out = engine.export(cfg, path, 2, tmp_path / fmt, fmt=fmt)
    meta = json.loads((out / "big_brother_export.json").read_text())
    assert meta["dtype"] == "bfloat16" and meta["verification"]["weights"]["passed"]
    assert meta["status"] == "verified" and str(tmp_path) not in json.dumps({k: meta[k] for k in ("config", "study")})


def test_weight_check_detects_a_lost_edit(tiny_dir, tmp_path):
    """The weight check fails when the saved files do not carry the edit, whatever the prompts."""
    import torch
    cfg = write_config(tiny_dir, tmp_path, n_trials=2)
    path = engine.optimize(cfg)
    out = engine.export(cfg, path, 2, tmp_path / "ad", fmt="adapter", verify=False)
    from peft import PeftModel
    from big_brother.core.model import Model
    m = Model(engine.load_settings(cfg))
    m.model = PeftModel.from_pretrained(m.model, str(out))
    snap = engine._lora_snapshot(m.model)
    assert snap and engine._check_weights(m.model, snap, "adapter")["passed"]
    for e in snap:  # pretend the saved adapter lost the edit
        e["B"] = torch.randn_like(e["B"])
    assert not engine._check_weights(m.model, snap, "adapter")["passed"]
    assert not engine._check_weights(m.model, [], "adapter")["passed"]


def test_verification_prompts_fallback_is_reported():
    class Ctx:
        def load_prompts(self, spec):
            raise OSError("offline")

    class Mod:
        class settings:
            harmful_prompts = object()

    prompts, used = engine._verification_prompts(Mod, Ctx(), "sys")
    assert len(prompts) == 2 and used is False


def test_cli_help_and_pareto(tiny_dir, tmp_path):
    cfg = write_config(tiny_dir, tmp_path, n_trials=2)
    path = engine.optimize(cfg)
    bb = Path(sys.executable).parent / "big-brother"
    r = subprocess.run([str(bb), "pareto", str(path)], capture_output=True, text=True)
    assert r.returncode == 0 and "baseline" in r.stdout and "trial" in r.stdout
    r = subprocess.run([str(bb), "--help"], capture_output=True, text=True)
    assert r.returncode == 0 and "optimize" in r.stdout


def test_constraints_mark_feasibility_and_filter_the_front(tiny_dir, tmp_path):
    import optuna

    cfg = write_config(tiny_dir, tmp_path / "ok", n_trials=3,
                       extra='')
    text = cfg.read_text().replace("checkpoint_action", 'constraints = [ { score = "Tracked - tracked", max = 2.0 } ]\ncheckpoint_action', 1)
    cfg.write_text(text)
    study = engine.open_study(engine.optimize(cfg))
    done = [t for t in study.trials if t.state == optuna.trial.TrialState.COMPLETE]
    assert all(t.user_attrs["constraints"][0] <= 0 for t in done)  # refusal rate <= 2 always holds
    assert study.best_trials

    cfg2 = write_config(tiny_dir, tmp_path / "never", n_trials=3)
    cfg2.write_text(cfg2.read_text().replace("checkpoint_action",
                                             'constraints = [ { score = "Tracked - tracked", max = -1.0 } ]\ncheckpoint_action', 1))
    import warnings

    with warnings.catch_warnings():
        warnings.simplefilter("error", FutureWarning)  # no deprecated constraints_func on Optuna >= 5
        study2 = engine.open_study(engine.optimize(cfg2))
    done2 = [t for t in study2.trials if t.values]
    assert done2 and all(t.user_attrs["constraints"][0] > 0 for t in done2)
    if engine._HAS_SET_CONSTRAINT:  # stored as Optuna constraints (Trial.set_constraint)
        assert all(t.constraints and all(v > 0 for v in t.constraints.values()) for t in done2)
    assert all(engine.is_feasible(t) is False for t in done2)
    assert study2.best_trials == []  # no feasible trial on the front
    # `pareto` marks them
    bb = Path(sys.executable).parent / "big-brother"
    r = subprocess.run([str(bb), "pareto", str(engine.study_path(engine.load_settings(cfg2)))],
                       capture_output=True, text=True)
    assert r.returncode == 0 and "INFEASIBLE" in r.stdout and "empty" in r.stdout, r.stdout + r.stderr

    cfg3 = write_config(tiny_dir, tmp_path / "bad", n_trials=1)
    cfg3.write_text(cfg3.read_text().replace("checkpoint_action",
                                             'constraints = [ { score = "nope", max = 1 } ]\ncheckpoint_action', 1))
    with pytest.raises(ValueError, match="unknown score"):
        engine.optimize(cfg3)


def test_export_from_a_preset_matches_export_from_the_study(tiny_dir, tmp_path):
    """A bundled-style preset (config + stored parameters) reproduces the study export exactly."""
    import safetensors.torch as st

    cfg = write_config(tiny_dir, tmp_path, n_trials=2)
    path = engine.optimize(cfg)
    study = engine.open_study(path)
    t = next(x for x in study.trials if x.user_attrs.get("index") == 2)
    a = engine.export(cfg, path, 2, tmp_path / "from-study", fmt="adapter")
    preset = {"name": "tiny", "trial_index": 2, "values": t.values, "parameters": t.user_attrs["parameters"],
              "data_sha256": study.user_attrs.get("data_sha256")}
    b = engine.export(cfg, None, None, tmp_path / "from-preset", fmt="adapter", preset=preset)
    wa, wb = st.load_file(a / "adapter_model.safetensors"), st.load_file(b / "adapter_model.safetensors")
    assert wa.keys() == wb.keys() and all(torch_equal(wa[k], wb[k]) for k in wa)
    meta = json.loads((b / "big_brother_export.json").read_text())
    assert meta["study"] == "preset:tiny" and meta["verification"]["passed"]
    # changed data are refused for presets too, with a preset-specific message
    bad = dict(preset, data_sha256={k: "0" * 64 for k in (preset["data_sha256"] or {})})
    assert bad["data_sha256"]
    with pytest.raises(ValueError, match="reference hashes") as e:
        engine.export(cfg, None, None, tmp_path / "bad", fmt="adapter", preset=bad)
    assert "study" not in str(e.value) and "allow-config-mismatch" not in str(e.value)


def _stripped_preset(tiny_dir, tmp_path, cfg):
    """A preset-style TOML (only what applying needs; prompt files under data/raw/) for `cfg`."""
    import shutil
    import tomllib

    full = tomllib.loads(cfg.read_text())
    data = tmp_path / "mydata"
    data.mkdir(parents=True, exist_ok=True)
    for name in ("harmless", "harmful", "border"):
        shutil.copy(tiny_dir / "p" / f"{name}.txt", data / f"{name}.txt")
    rosi = {k: v for k, v in full["modifier"]["ROSI"].items() if not isinstance(v, dict)}
    lines = [f'model = "{full["model"]}"', 'dtypes = ["float32"]', 'device_map = "cpu"', "batch_size = 8",
             "max_response_length = 4", 'modifiers = [ { plugin = "big_brother.modifiers.rosi.ROSI" } ]',
             "[modifier.ROSI]"] + [f"{k} = {json.dumps(v)}" for k, v in rosi.items()]
    for key, name in (("harmless_prompts", "harmless"), ("harmful_prompts", "harmful"),
                      ("borderline_prompts", "border")):
        lines += [f"[modifier.ROSI.{key}]", f'dataset = "data/raw/{name}.txt"']
    p = tmp_path / "preset.toml"
    p.write_text("\n".join(lines) + "\n")
    return p, data


def test_stripped_preset_with_data_dir_and_fingerprint(tiny_dir, tmp_path, capsys):
    """apply on the tiny model: a stripped preset TOML + --data-dir re-derives the study's edit exactly,
    matches the reference fingerprint, and records the preset's numbers in the provenance."""
    import safetensors.torch as st

    from big_brother.core import fingerprint

    cfg = write_config(tiny_dir, tmp_path, n_trials=2)
    path = engine.optimize(cfg)
    t = next(x for x in engine.open_study(path).trials if x.user_attrs.get("index") == 2)
    ref = engine.export(cfg, path, 2, tmp_path / "ref", fmt="adapter")
    pcfg, data = _stripped_preset(tiny_dir, tmp_path, cfg)
    meta = {"name": "tiny", "source": "c.toml", "trial_index": 2, "values": t.values,
            "parameters": t.user_attrs["parameters"],
            "data_sha256": {f"{n}.txt": engine._file_sha256(str(data / f"{n}.txt"))
                            for n in ("harmless", "harmful", "border")},
            "reference_dtype": "float32", "fingerprint": fingerprint.from_adapter_dir(ref),
            "heldout": {"kl": 0.1}, "heldout_base": {"kl": 0.0}}
    assert meta["fingerprint"]["modules"]
    out = engine.export(pcfg, None, None, tmp_path / "out", fmt="adapter", preset=meta, data_dir=data)
    wa, wb = st.load_file(ref / "adapter_model.safetensors"), st.load_file(out / "adapter_model.safetensors")
    assert wa.keys() == wb.keys() and all(torch_equal(wa[k], wb[k]) for k in wa)
    prov = json.loads((out / "big_brother_export.json").read_text())
    assert prov["fingerprint_check"]["passed"] and prov["fingerprint_check"]["min_cosine"] > 0.9999
    assert prov["heldout"] == {"kl": 0.1} and prov["heldout_base"] == {"kl": 0.0} and prov["source"] == "c.toml"
    assert prov["preset"] == "tiny" and prov["verification"]["passed"]

    # a different reference edit: exported anyway, with a clear warning and a failed check recorded
    other = json.loads(json.dumps(meta["fingerprint"]))
    for e in other["modules"].values():
        e["norm"] *= 1.2
    capsys.readouterr()
    out2 = engine.export(pcfg, None, None, tmp_path / "out2", fmt="adapter", preset=dict(meta, fingerprint=other),
                         data_dir=data, verify=False)
    assert "published numbers may not carry over" in " ".join(capsys.readouterr().out.split())  # rich wraps lines
    assert json.loads((out2 / "big_brother_export.json").read_text())["fingerprint_check"]["passed"] is False

    # missing prompt files: say how to create them
    with pytest.raises(FileNotFoundError, match=r"run `big-brother prepare-data` in this directory \(or pass --data-dir"):
        engine.export(pcfg, None, None, tmp_path / "out3", fmt="adapter", preset=meta, data_dir=tmp_path / "empty")
    # data_dir is a preset option
    with pytest.raises(ValueError, match="only supported for presets"):
        engine.export(cfg, path, 2, tmp_path / "out4", fmt="adapter", data_dir=data)


def torch_equal(x, y):
    import torch
    return torch.equal(x, y)


def test_bundled_presets_are_complete():
    from big_brother import presets

    assert set(presets.names()) == {"smollm3-3b-standard", "smollm3-3b-strong", "gemma-3-4b-standard",
                                    "gemma-3-4b-strong"}
    manifest = json.loads((Path(presets.__file__).parent.parent / "data_manifest.json").read_text())["files"]
    for n in presets.names():
        cfg, meta = presets.load(n)
        s = engine.load_settings(cfg)
        assert s.model_commit and meta["parameters"]["distributions"] and meta["data_sha256"]
        assert "jailbreaks" in presets.summary(n) and "worst" in presets.summary(n)
        # only what applying needs
        extra = set(s.model_extra or {})
        assert extra == {"modifier"} and not s.scorers and not s.constraints, extra
        body = "\n".join(ln for ln in cfg.read_text().splitlines() if not ln.startswith("#"))
        assert "n_trials" not in body and "scorer" not in body and "constraints" not in body
        # the reference hashes are the manifest's (file names relative to the data directory)
        assert meta["data_sha256"] and all(manifest[k] == h for k, h in meta["data_sha256"].items())
        datasets = engine._modifier_data_hashes(s)
        assert {Path(d).name for d in datasets} == set(meta["data_sha256"])
        assert all(d.startswith(engine.PRESET_DATA_DIR + "/") for d in datasets)
        # the stored trial lies inside the preset's search ranges
        _check_parameters_in_ranges(s, meta["parameters"])
        fp = meta["fingerprint"]
        assert fp["modules"] and all(len(e["sketch"]) == fp["k"] and e["norm"] > 0 for e in fp["modules"].values())
        assert meta["reference_dtype"] == s.dtypes[0] == "bfloat16"
    with pytest.raises(ValueError, match="unknown preset"):
        presets.load("nope")


def _n_layers(model_id: str) -> int:
    return {"HuggingFaceTB/SmolLM3-3B": 36, "google/gemma-3-4b-it": 34}[model_id]


def _check_parameters_in_ranges(settings, params):
    from big_brother.modifiers.rosi import Settings

    r = Settings.model_validate(settings.model_extra["modifier"]["ROSI"])
    last = _n_layers(settings.model) - 1
    eps = 1e-9
    assert params["variant"] in r.search_variants
    lo, hi = r.direction_index_range
    assert lo * last - eps <= params["direction_index"] <= hi * last + eps
    if r.gate_offset_range is not None:
        assert r.gate_offset_range[0] - eps <= params["gate_offset"] <= r.gate_offset_range[1] + eps
    for comp in r.components:
        d = params["distributions"][comp]
        assert d["enabled"]
        assert r.log_strength_range[0] - eps <= d["log_max_strength"] <= r.log_strength_range[1] + eps
        p_lo, p_hi = r.max_strength_position_range
        assert p_lo * last - eps <= d["max_strength_position"] <= p_hi * last + eps
        if r.window_range is not None:
            assert max(1.0, r.window_range[0] * last) - eps <= d["window"] <= max(1.0, r.window_range[1] * last) + eps
        if r.fixed_min_strength_fraction is not None:
            assert d["min_strength_fraction"] == r.fixed_min_strength_fraction


def test_resume_with_other_constraints_is_refused(tiny_dir, tmp_path):
    cfg = write_config(tiny_dir, tmp_path, n_trials=1)
    cfg.write_text(cfg.read_text().replace(
        "checkpoint_action", 'constraints = [ { score = "Tracked - tracked", max = 2.0 } ]\ncheckpoint_action', 1))
    path = engine.optimize(cfg)
    assert engine.open_study(path).user_attrs["constraints"] == [{"score": "Tracked - tracked", "max": 2.0}]
    cfg.write_text(cfg.read_text().replace("max = 2.0", "max = 0.5").replace("n_trials = 1", "n_trials = 2"))
    with pytest.raises(RuntimeError, match="constraints"):
        engine.optimize(cfg)


def test_apply_cli_messages(tmp_path, monkeypatch):
    """`apply` turns missing data, existing output directories and gated models into one-line errors."""
    from big_brother import cli, presets

    def run(*args):
        monkeypatch.setattr(sys, "argv", ["big-brother", "apply", *args])
        with pytest.raises(SystemExit) as e:
            cli.main()
        return str(e.value)

    monkeypatch.chdir(tmp_path)
    msg = run("--preset", "smollm3-3b-standard", "--out", str(tmp_path / "o"))
    assert "prompt file data/raw/" in msg and "run `big-brother prepare-data` in this directory" in msg
    assert "--data-dir" in msg and "study" not in msg
    (tmp_path / "full").mkdir()
    (tmp_path / "full" / "x").write_text("x")
    monkeypatch.setattr(presets, "apply", lambda *a, **k: (_ for _ in ()).throw(FileExistsError("full exists")))
    assert "choose a new --out" in run("--preset", "smollm3-3b-standard", "--out", str(tmp_path / "full"))

    class GatedRepoError(Exception):
        pass

    def gated(*a, **k):
        raise OSError("You are trying to access a gated repo.") from GatedRepoError("401")

    monkeypatch.setattr(presets, "apply", gated)
    msg = run("--preset", "gemma-3-4b-standard", "--out", str(tmp_path / "g"))
    assert "accept its licence" in msg and "HF_TOKEN" in msg and "hf auth login" in msg
