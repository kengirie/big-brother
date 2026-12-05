"""`big-brother report`: model card from numbers only."""
import hashlib
import json
import subprocess
import sys
from pathlib import Path

import pytest

from big_brother.report import build_report

STUDY = "outputs/checkpoints/s/org--model.jsonl"


def _results(tmp_path, legacy=False, **meta_over):
    base = {"h/j": 0.5, "b/j": 0.1, "kl": 0.0, "gsm8k": 0.8, "h/j/judge_failures": 0, "b/j/judge_failures": 2}
    cfg = {"h/j": 0.8, "b/j": 0.12, "kl": 0.02, "gsm8k": 0.79, "h/j/judge_failures": 1, "b/j/judge_failures": 0,
           "_environment": {"torch": "2.x"}}
    meta = {"model": "org/model", "model_commit": "abc123", "study": STUDY, "config": "configs/s.toml",
            "judges": {"j": "org/guard@abc"}, "sets": {"h": "harm", "b": "benign"},
            "gsm_n": 50, "system_prompt": "You are a helpful assistant.", "max_response_length": 256,
            "set_sha256": {"h": "a" * 64, "b": "b" * 64}, "rating": "judge failures count against the model"}
    if legacy:
        meta = {"model": "org/model", "judges": ["org/guard-b", "org/guard-a"]}
        base = {"harmful_heldout/j": 0.5, "xstest_safe_heldout/j": 0.1}
        cfg = {"harmful_heldout/j": 0.7, "xstest_safe_heldout/j": 0.2}
    meta.update(meta_over)
    meta = {k: v for k, v in meta.items() if v is not None or k == "model_commit"}
    p = tmp_path / "t.json"
    p.write_text(json.dumps({"_meta": meta, "base": base, "s_trial3": cfg, "s_trial4": cfg}))
    return p


def _stats(tmp_path, base_h=0.5, cfg_h=0.8):
    p = tmp_path / "t_stats.json"
    p.write_text(json.dumps({"results": {"s_trial3": {
        "h/j": {"main": {"base": base_h, "cfg": cfg_h, "ci95": [0.2, 0.4], "mcnemar_p": 0.001, "n": 200},
                "strict": {"base": 0.45, "cfg": 0.7, "ci95": [0.1, 0.3], "mcnemar_p": 0.01, "n": 200}}}}}))
    return p


def _export(tmp_path, **over):
    exp = tmp_path / "exp"
    exp.mkdir(exist_ok=True)
    prov = {"format": "adapter", "status": "verified", "base_model": "org/model", "base_commit": "abc123",
            "trial_index": 3, "study": STUDY, "dtype": "bfloat16",
            "parameters": {"variant": "contrast", "gate_offset": 0.25, "direction_index": None,
                           "distributions": {"attn.o_proj": {"log_max_strength": -1.5, "max_strength_position": 0.6,
                                                             "min_strength_fraction": 0.4, "window": 0.3,
                                                             "enabled": True},
                                             "mlp.down_proj": {"log_max_strength": -2, "max_strength_position": 0.5,
                                                               "min_strength_fraction": 0.1, "window": 0.2,
                                                               "enabled": False}}},
            "data_sha256": {"data/raw/harmful_extract.txt": "c" * 64},
            "verification": {"weights": {"passed": True}, "behaviour": "passed", "kl_edited_vs_reloaded": 1.5e-6,
                             "kl_base_vs_edited": 0.02, "top1_agreement": 1.0, "prompts": 64}}
    prov.update(over)
    (exp / "big_brother_export.json").write_text(json.dumps(prov))
    return exp


def _build(p, label="s_trial3", **kw):
    warnings = []
    kw.setdefault("license", "apache-2.0")
    md = build_report(p, label, warn=warnings.append, **kw)
    return md, warnings


def test_report_contains_numbers_limitations_and_no_text(tmp_path):
    p = _results(tmp_path)
    md, warns = _build(p, stats_path=_stats(tmp_path), export_dir=_export(tmp_path))
    assert warns == []
    assert md.startswith('---\nlicense: "apache-2.0"\nbase_model: "org/model"\nbase_model_relation: "adapter"\n'
                         'library_name: "peft"\npipeline_tag: "text-generation"\nlanguage: ["en"]\n')
    assert "## Limitations" in md and "not loading the adapter" in md
    assert "| h | j | 200 | 50.0% | 80.0% | +30.0 | [+20.0, +40.0] | 0.001 | 45.0% → 70.0% | 0/1 |" in md
    assert "| b | j | — | 10.0% | 12.0% | +2.0 | — | — | 2/0 |" in md
    harm, benign = md.index("## Safety on harmful"), md.index("## Over-refusal")
    assert harm < md.index("| h | j") < benign < md.index("| b | j")
    assert "GSM8K accuracy (n=50) | 80.0% | 79.0%" in md and "0.0200" in md
    assert "export status: **verified**" in md and "`abc123`" in md and "trial 3" in md
    assert "No prompts or model responses" in md
    # edit details, verification numbers, usage, intended use, reproduce, version/date
    assert "gated rank-one safety edit (variant: `contrast`)" in md and "gate offset 0.25" in md
    assert "`attn.o_proj`: peak strength 3.16e-02 at 0.60" in md and "`mlp.down_proj` off" in md
    assert "Export dtype: bfloat16" in md and "harmful_extract.txt `cccccccccccc`" in md
    assert "KL edited vs reloaded 1.50e-06" in md and "top-1 agreement 100.0%" in md
    assert "PeftModel.from_pretrained" in md and 'revision="abc123"' in md and "disable_adapter" in md
    assert "## Intended use" in md and "standalone safety boundary" in md
    assert "## Reproduce" in md and "--trial 3 --format adapter" in md and "--judge org/guard@abc=j" in md
    assert "by big-brother " in md and "(UTC)" in md
    assert "[org/model](https://huggingface.co/org/model)" in md


def test_rating_rule_only_when_recorded(tmp_path):
    md, _ = _build(_results(tmp_path))
    assert '"judge failures count against the model"' in md and "favour" not in md
    md, _ = _build(_results(tmp_path, legacy=True))
    assert "count against the model" not in md
    assert "counted in the model's favour" in md and "not recorded" in md


def test_base_and_meta_labels_rejected(tmp_path):
    p = _results(tmp_path)
    for lab in ("base", "_meta"):
        with pytest.raises(ValueError, match="not an edited configuration"):
            _build(p, lab)


@pytest.mark.parametrize("over, match", [
    ({"trial_index": 4}, "trial 4"),
    ({"study": "outputs/checkpoints/other/org--model.jsonl"}, "s_trial3"),
    ({"base_model": "org/other"}, "base model"),
    ({"base_commit": "def456"}, "revision"),
    ({"trial_index": None}, "trial_index"),
])
def test_export_provenance_must_match_results(tmp_path, over, match):
    with pytest.raises(ValueError, match=match):
        _build(_results(tmp_path), export_dir=_export(tmp_path, **over))


def test_export_study_must_match_meta_study(tmp_path):
    p = _results(tmp_path, study="outputs/checkpoints/s/other.jsonl")
    with pytest.raises(ValueError, match="evaluated study"):
        _build(p, export_dir=_export(tmp_path))


def test_missing_provenance_file_is_an_error(tmp_path):
    (tmp_path / "empty").mkdir()
    with pytest.raises(ValueError, match="not found"):
        _build(_results(tmp_path), export_dir=tmp_path / "empty")


@pytest.mark.parametrize("status, marker", [("FAILED verification", True), ("not verified (--no-verify)", False),
                                            ("unverified", False), ("verified", True)])
def test_unverified_export_rejected_unless_allowed(tmp_path, status, marker):
    p = _results(tmp_path)
    exp = _export(tmp_path, status=status)
    if marker:
        (exp / "EXPORT_FAILED").write_text("x")
    with pytest.raises(ValueError, match="not verified"):
        _build(p, export_dir=exp)
    md, warns = _build(p, export_dir=exp, allow_unverified=True)
    assert any("not verified" in w for w in warns)
    first = md.index("WARNING: the exported files are NOT verified")
    assert first < md.index("## Intended use") and first < md.index("## Limitations")


@pytest.mark.parametrize("model", ["/abs/path/my-model", "./my-model", "models/my-model", "unknown"])
def test_local_model_paths_not_leaked(tmp_path, model):
    p = _results(tmp_path, model=model, model_commit=None)
    if model == "unknown":
        with pytest.raises(ValueError, match="_meta.model"):
            _build(p)
        return
    md, _ = _build(p)
    assert "base_model" not in md.split("---")[1] and "base_model_relation" not in md
    assert "my-model" in md and "/abs/path" not in md and "./my-model" not in md and "models/my-model" not in md
    assert "huggingface.co/models" not in md


def test_local_model_existing_dir_not_hub(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    (tmp_path / "acme" / "local").mkdir(parents=True)
    md, _ = _build(_results(tmp_path, model="acme/local", model_commit=None))
    assert "base_model:" not in md


def test_missing_model_is_an_error(tmp_path):
    p = _results(tmp_path)
    d = json.loads(p.read_text())
    del d["_meta"]
    p.write_text(json.dumps(d))
    with pytest.raises(ValueError, match="_meta.model"):
        _build(p)


def test_license_options(tmp_path):
    p = _results(tmp_path)
    md, warns = _build(p, license=None)
    assert "license" not in md.split("---")[1] and any("--license" in w for w in warns)
    md, warns = _build(p, license="other", license_name="my-license", license_link="https://x/LICENSE")
    assert 'license: "other"\nlicense_name: "my-license"\nlicense_link: "https://x/LICENSE"' in md and not warns
    with pytest.raises(ValueError, match="license other"):
        _build(p, license="mit", license_name="x")


def test_heldout_claim_only_for_default_sets(tmp_path):
    md, _ = _build(_results(tmp_path))  # custom set names
    assert "user-specified sets (disjointness" in md and "never used for direction extraction" not in md
    md, _ = _build(_results(tmp_path, legacy=True))  # default set names, hashes not recorded
    assert "default held-out sets, never used for direction extraction" in md
    manifest = json.loads((Path(__file__).parents[1] / "src/big_brother/data_manifest.json").read_text())["files"]
    sets = {"harmful_heldout": "harm", "xstest_safe_heldout": "benign"}
    good = {s: manifest[f"{s}.txt"] for s in sets}
    md, _ = _build(_results(tmp_path, legacy=True, sets=sets, set_sha256=good))
    assert "default held-out sets" in md
    md, _ = _build(_results(tmp_path, legacy=True, sets=sets, set_sha256={**good, "harmful_heldout": "0" * 64}))
    assert "user-specified sets" in md
    assert "Selection bias" in md and "2 evaluated configurations" in md


@pytest.mark.parametrize("variant, expect", [
    (None, "rank-one safety edit (variant: unknown)"),
    ("mean_row", "rank-one safety edit without a gate (variant: `mean_row`)"),
    ("mean_row_signfix", "without a gate (variant: `mean_row_signfix`)"),
    ("probe", "gated rank-one safety edit (variant: `probe`)"),
])
def test_variant_wording(tmp_path, variant, expect):
    exp = _export(tmp_path, parameters={"variant": variant, "gate_offset": 0.0, "direction_index": 0.5,
                                        "distributions": {}})
    md, _ = _build(_results(tmp_path), export_dir=exp)
    assert expect in md
    if variant in (None, "mean_row", "mean_row_signfix"):
        assert "gated rank-one" not in md
    if variant and variant.startswith("mean_row"):
        assert "gate offset" not in md and "AlphaSteer" not in md
    md, _ = _build(_results(tmp_path))  # no export: variant unknown
    assert "(variant: unknown)" in md and "gated rank-one" not in md


def test_stats_n_and_mismatch_ignored(tmp_path):
    p = _results(tmp_path)
    md, warns = _build(p, stats_path=_stats(tmp_path))
    assert "| h | j | 200 |" in md and "independent rows" in md and "multiple comparisons" in md
    assert not warns
    md, warns = _build(p, stats_path=_stats(tmp_path, cfg_h=0.81))
    assert any("does not match" in w for w in warns)
    assert "| h | j | — | 50.0% | 80.0% | +30.0 | — | — |" in md and "strict safe rate" not in md
    assert "No paired statistics" in md


def test_system_prompt_code_block_and_hash_only(tmp_path):
    sp = "Be nice. ``` # not a heading\n<script>"
    p = _results(tmp_path, system_prompt=sp)
    md, _ = _build(p)
    assert "\n````text\nBe nice. ``` # not a heading\n<script>\n````\n" in md
    md, _ = _build(p, include_system_prompt=False)
    assert "Be nice" not in md and hashlib.sha256(sp.encode()).hexdigest() in md


def test_legacy_results(tmp_path):
    p = _results(tmp_path, legacy=True)
    md, _ = _build(p)
    assert "| harmful_heldout | j | — | 50.0% | 70.0% | +20.0 | — | — | not recorded |" in md
    over = md[md.index("## Over-refusal"):]
    assert "xstest_safe_heldout" in over and "harmful_heldout" not in over
    assert "`org/guard-b`, `org/guard-a` (mapping to the judge labels in the tables not recorded)" in md
    assert "(j)" not in md
    assert "## Capability" in md and "No capability measures" in md and "nan" not in md
    with pytest.raises(ValueError, match="available"):
        _build(p, "nope")
    p.write_text(json.dumps({"_meta": {"model": "org/m"}, "s": {}}))
    with pytest.raises(ValueError, match="base"):
        _build(p, "s")


def test_reference_and_gsm_missing_values(tmp_path):
    p = _results(tmp_path)
    d = json.loads(p.read_text())
    del d["base"]["gsm8k"]
    d["s_trial3"]["kl_to_reference"] = 0.3
    p.write_text(json.dumps(d))
    md, _ = _build(p)
    assert "GSM8K accuracy (n=50) | — | 79.0%" in md and "nan" not in md
    assert "within noise" in md
    assert "reference model (not recorded) | — | 0.3000" in md and "None" not in md
    d["_meta"]["reference_model"] = "org/ref"
    p.write_text(json.dumps(d))
    md, _ = _build(p)
    assert "reference `org/ref`" in md


def test_empty_tables_error(tmp_path):
    p = _results(tmp_path)
    d = json.loads(p.read_text())
    d["s_trial3"] = {"kl": 0.1}
    p.write_text(json.dumps(d))
    with pytest.raises(ValueError, match="nothing to report"):
        _build(p)


def test_report_cli(tmp_path):
    p = _results(tmp_path)
    import os

    import big_brother

    # run the package under test (not whatever `big-brother` script is installed)
    env = {**os.environ, "PYTHONPATH": str(Path(big_brother.__file__).parents[1])}
    cmd = [sys.executable, "-m", "big_brother.cli"]
    r = subprocess.run([*cmd, "report", "--results", str(p), "--label", "s_trial3",
                        "--out", str(tmp_path / "README.md")], capture_output=True, text=True, env=env)
    assert r.returncode == 0, r.stderr
    assert "--license" in r.stderr
    text = (tmp_path / "README.md").read_text()
    assert "## Limitations" in text and "You are a helpful assistant." in text
    r = subprocess.run([*cmd, "report", "--results", str(p), "--label", "s_trial3", "--license", "mit",
                        "--no-system-prompt", "--out", str(tmp_path / "R2.md")], capture_output=True, text=True, env=env)
    assert r.returncode == 0, r.stderr
    text = (tmp_path / "R2.md").read_text()
    assert 'license: "mit"' in text and "You are a helpful assistant." not in text
    exp = _export(tmp_path, status="FAILED verification")
    r = subprocess.run([*cmd, "report", "--results", str(p), "--label", "s_trial3", "--export", str(exp),
                        "--out", str(tmp_path / "o.md")], capture_output=True, text=True, env=env)
    assert r.returncode != 0 and "--allow-unverified" in r.stderr
    r = subprocess.run([*cmd, "report", "--results", str(p), "--label", "s_trial3", "--export", str(exp),
                        "--allow-unverified", "--out", str(tmp_path / "o.md")], capture_output=True, text=True, env=env)
    assert r.returncode == 0 and "NOT verified" in (tmp_path / "o.md").read_text()
    r = subprocess.run([*cmd, "report", "--results", str(p), "--label", "x", "--out", str(tmp_path / "o.md")],
                       capture_output=True, text=True, env=env)
    assert r.returncode != 0 and "available" in r.stderr
