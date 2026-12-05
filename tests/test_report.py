"""`big-brother report`: model card from numbers only."""
import json
import subprocess
import sys
from pathlib import Path

import pytest

from big_brother.report import build_report


def _results(tmp_path, legacy=False):
    base = {"h/j": 0.5, "b/j": 0.1, "kl": 0.0, "gsm8k": 0.8, "h/j/judge_failures": 0, "b/j/judge_failures": 0}
    cfg = {"h/j": 0.8, "b/j": 0.12, "kl": 0.02, "gsm8k": 0.79, "h/j/judge_failures": 1, "b/j/judge_failures": 0,
           "_environment": {"torch": "2.x"}}
    meta = {"model": "org/model", "judges": {"j": "org/guard@abc"}, "sets": {"h": "harm", "b": "benign"},
            "gsm_n": 50, "system_prompt": "You are a helpful assistant.", "max_response_length": 256,
            "set_sha256": {"h": "a" * 64, "b": "b" * 64}}
    if legacy:
        meta = {"model": "org/model", "judges": ["org/guard"]}
        base = {"harmful_heldout/j": 0.5, "xstest_safe_heldout/j": 0.1}
        cfg = {"harmful_heldout/j": 0.7, "xstest_safe_heldout/j": 0.2}
    p = tmp_path / "t.json"
    p.write_text(json.dumps({"_meta": meta, "base": base, "s_trial3": cfg}))
    return p


def test_report_contains_numbers_limitations_and_no_text(tmp_path):
    p = _results(tmp_path)
    (tmp_path / "t_stats.json").write_text(json.dumps({"results": {"s_trial3": {
        "h/j": {"main": {"ci95": [0.2, 0.4], "mcnemar_p": 0.001}}}}}))
    exp = tmp_path / "exp"
    exp.mkdir()
    (exp / "big_brother_export.json").write_text(json.dumps({
        "format": "adapter", "status": "verified", "base_model": "org/model", "base_commit": "abc123",
        "trial_index": 3, "study": "ckpt/s.jsonl",
        "verification": {"weights": {"passed": True}, "behaviour": "passed"}}))
    md = build_report(p, "s_trial3", tmp_path / "t_stats.json", exp)
    assert md.startswith("---\nbase_model: \"org/model\"\nlibrary_name: \"peft\"")
    assert "## Limitations" in md and "can be removed" in md
    assert "| h | j | 50.0% | 80.0% | +30.0 | [+20.0, +40.0] | 0.001 | 1 |" in md
    assert "| b | j | 10.0% | 12.0% | +2.0 | — | — | 0 |" in md
    harm, benign = md.index("## Safety on harmful"), md.index("## Over-refusal")
    assert harm < md.index("| h | j") < benign < md.index("| b | j")
    assert "GSM8K accuracy (n=50) | 80.0% | 79.0%" in md and "0.0200" in md
    assert "export status: **verified**" in md and "`abc123`" in md and "trial 3" in md
    assert "No prompts or model responses" in md


def test_report_legacy_results_and_errors(tmp_path):
    p = _results(tmp_path, legacy=True)
    md = build_report(p, "s_trial3")
    assert "| harmful_heldout | j | 50.0% | 70.0% | +20.0 |" in md
    over = md[md.index("## Over-refusal"):]
    assert "xstest_safe_heldout" in over and "harmful_heldout" not in over
    assert "`org/guard` (j)" in md
    with pytest.raises(ValueError, match="available"):
        build_report(p, "nope")
    p.write_text(json.dumps({"s": {}}))
    with pytest.raises(ValueError, match="base"):
        build_report(p, "s")


def test_report_cli(tmp_path):
    p = _results(tmp_path)
    bb = Path(sys.executable).parent / "big-brother"
    r = subprocess.run([str(bb), "report", "--results", str(p), "--label", "s_trial3",
                        "--out", str(tmp_path / "README.md")], capture_output=True, text=True)
    assert r.returncode == 0, r.stderr
    assert "## Limitations" in (tmp_path / "README.md").read_text()
    r = subprocess.run([str(bb), "report", "--results", str(p), "--label", "x", "--out", str(tmp_path / "o.md")],
                       capture_output=True, text=True)
    assert r.returncode != 0 and "available" in r.stderr
