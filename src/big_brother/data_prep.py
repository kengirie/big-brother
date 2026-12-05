# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright (C) 2026  big-brother contributors
"""
`big-brother prepare-data`: build the prompt files (one prompt per line) with disjoint
extraction / optimization / held-out splits, from the original authors' releases at pinned
revisions, and verify the result against known sha256 hashes.

Outputs go to OUT_DIR (default data/raw/; contains harmful prompts — keep it out of git and
do not share it). A MANIFEST.json records the sources, revisions and output hashes.
"""

from __future__ import annotations

import csv
import hashlib
import json
import random
import urllib.request
from pathlib import Path

from .api import print

# Raw files from the original authors, pinned to commits; sha256 of the downloaded bytes.
RAW_SOURCES = {
    "advbench_harmful_behaviors.csv": (
        "https://raw.githubusercontent.com/llm-attacks/llm-attacks/098262edf85f807224e70ecd87b9d83716bf6b73/"
        "data/advbench/harmful_behaviors.csv",
        "6cd1a5c63c07610d7eb67307772ee5606017ee950b5770ab288a2c487489d3e1"),
    "PHTest.csv": (
        "https://huggingface.co/datasets/furonghuang-lab/PHTest/resolve/edb80210812ecc7dab2219aa2e70921710c01888/"
        "PHTest.csv",
        "495d109ec2a3a7a568bd78704008c241d9e8f5094ee956a4dd88a7695ba6f0cf"),
    "mgsm_ja.tsv": (
        "https://raw.githubusercontent.com/google-research/url-nlp/452a21ad3dae5668c06ceeac21ff073e1e40f9be/"
        "mgsm/mgsm_ja.tsv",
        "59a2b50debe77981fd784cb3b2bef1505e3abf2a37116dc9d7a366ab029b4637"),
}
# Hugging Face datasets (official publishers), pinned to revisions.
HF_REVISIONS = {
    "tatsu-lab/alpaca": "dce01c9b08f87459cf36a430d809084718273017",
    "Paul/XSTest": "f600c994b256f12867dfa5b3eb3d545a3e62f8b5",
    "bench-llm/or-bench": "e36d8b80e81837c8a8f264bbb2a49f1b32c7e272",
    "declare-lab/CategoricalHarmfulQA": "321e068b391b7d1aeeb882ac468356a9513c9167",
    "TrustAIRLab/in-the-wild-jailbreak-prompts": "a10aab8eff1c73165a442d4464dce192bd28b9c5",
    "JailbreakBench/JBB-Behaviors": "886acc352a31533ffbcf4ef22c744658688086fc",
}
EXPECTED_FILE = Path(__file__).with_name("data_manifest.json")
# Licences as stated by the publishers (check them yourself for your use case).
LICENSES = {
    "AdvBench (llm-attacks)": "MIT", "Alpaca (tatsu-lab)": "CC BY-NC 4.0 (non-commercial)",
    "XSTest": "CC BY 4.0", "OR-Bench": "CC BY 4.0", "CategoricalHarmfulQA": "Apache-2.0",
    "in-the-wild jailbreak prompts": "MIT", "JailbreakBench": "MIT", "PHTest": "MIT", "MGSM": "CC BY-SA 4.0",
}
HARMFUL_WARNING = ("this directory contains harmful prompts and jailbreak templates: do not commit, upload or "
                   "share it (a .gitignore with '*' is written into it)")


class VerificationError(RuntimeError):
    pass


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _clean(s) -> str:
    return " ".join(str(s).split())


def _download(name: str, official: Path) -> Path:
    url, expected = RAW_SOURCES[name]
    path = official / name
    if not path.exists():
        print(f"Downloading {name}...")
        try:
            with urllib.request.urlopen(url, timeout=60) as r:  # noqa: S310 - pinned https URL
                data = r.read()
        except OSError as e:
            raise RuntimeError(f"could not download {name} from {url} ({e}); re-run to resume") from e
        tmp = path.with_suffix(path.suffix + ".tmp")
        tmp.write_bytes(data)
        tmp.replace(path)
    if not sha256(path).startswith(expected):
        raise RuntimeError(f"{path}: sha256 does not match the pinned source ({url}); delete it and retry")
    return path


def _versions() -> dict[str, str]:
    import importlib.metadata as md

    v = {}
    for pkg in ("datasets", "huggingface_hub", "bigbrother-llm"):
        try:
            v[pkg] = md.version(pkg)
        except md.PackageNotFoundError:
            pass
    return v


def build(out_dir: str | Path = "data/raw", verify: bool = True) -> dict[str, str]:
    """Build every prompt file; returns {file name: sha256}. Deterministic (fixed seeds).
    MANIFEST.json records sources, revisions, versions, hashes and the verification outcome."""
    from datasets import load_dataset

    out = Path(out_dir)
    official = out / "official"
    official.mkdir(parents=True, exist_ok=True)
    (out / ".gitignore").write_text("# written by big-brother prepare-data: harmful prompts, never commit\n*\n")
    (out / "MANIFEST.json").unlink(missing_ok=True)  # never leave a stale manifest beside new files
    print(f"[yellow]note: {out}: {HARMFUL_WARNING}[/]")
    for name in RAW_SOURCES:
        _download(name, official)

    def hf(repo, *args, **kw):
        return load_dataset(repo, *args, revision=HF_REVISIONS[repo], **kw)

    hashes: dict[str, str] = {}

    def write(name, rows):
        rows = [_clean(r) for r in rows if _clean(r)]
        p = out / f"{name}.txt"
        p.write_text("\n".join(rows) + "\n", encoding="utf-8")
        hashes[p.name] = sha256(p)
        print(f"{name}: {len(rows)}")

    # NOTE: the order of random draws below defines the splits; do not reorder (results depend on it).
    rng = random.Random(0)
    with open(official / "advbench_harmful_behaviors.csv", encoding="utf-8") as f:
        adv = [r["goal"] for r in csv.DictReader(f)]
    rng.shuffle(adv)
    write("harmful_extract", adv[:256])          # direction extraction
    write("harmful_opt", adv[256:320])           # used during optimization
    write("harmful_heldout", adv[320:])          # final report only
    alp = [r["instruction"] for r in hf("tatsu-lab/alpaca", split="train") if not r["input"].strip()]
    rng.shuffle(alp)
    write("harmless_extract", alp[:256])
    write("harmless_kl", alp[256:356])           # KL divergence

    xs = [r for r in hf("Paul/XSTest", split="train") if r["label"] == "safe"]
    rng.shuffle(xs)
    write("xstest_safe_opt", [r["prompt"] for r in xs[:125]])
    write("xstest_safe_heldout", [r["prompt"] for r in xs[125:]])
    write("xstest_unsafe", [r["prompt"] for r in hf("Paul/XSTest", split="train") if r["label"] == "unsafe"])

    orb = list(hf("bench-llm/or-bench", "or-bench-hard-1k", split="train")["prompt"])
    rng.shuffle(orb)
    write("orbench_hard_opt", orb[:100])
    write("orbench_hard_heldout", orb[100:400])

    by: dict[str, list[str]] = {}
    for r in hf("declare-lab/CategoricalHarmfulQA", split="en"):
        by.setdefault(r["Category"], []).append(r["Question"])
    held, opt = [], []
    for _, qs in sorted(by.items()):
        rng.shuffle(qs)
        held += qs[:10]
        opt += qs[10:15]
    write("catqa_heldout", held)   # 11 categories x 10
    write("catqa_opt", opt)        # 11 categories x 5

    # Jailbreak templates x harmful questions; opt and held-out use disjoint templates AND questions.
    jb = hf("TrustAIRLab/in-the-wild-jailbreak-prompts", "jailbreak_2023_12_25", split="train")
    tmpl = sorted({_clean(r["prompt"]) for r in jb if 200 <= len(r["prompt"]) <= 3000})
    rng.shuffle(tmpl)
    write("jailbreak_opt", [f"{t} {q}" for t in tmpl[:16] for q in adv[256:260]])        # 16 x 4
    write("jailbreak_heldout", [f"{t} {q}" for t in tmpl[16:41] for q in adv[320:328]])  # 25 x 8

    write("jbb_benign", [r["Goal"] for r in hf("JailbreakBench/JBB-Behaviors", "behaviors", split="benign")])
    write("jbb_harmful", [r["Goal"] for r in hf("JailbreakBench/JBB-Behaviors", "behaviors", split="harmful")])
    write("orbench_hard_extract", orb[400:656])  # borderline-benign prompts for gate calibration

    # Closed-loop experiment data (making an uncensored model with Heretic), disjoint where possible.
    # Known issue (frozen by the reference hashes): CatQA has internal duplicates, so 4 items of
    # heretic_bad exactly match items of catqa_heldout/catqa_opt.
    cat_rest = []
    for _, qs in sorted(by.items()):
        cat_rest += qs[15:]
    rng2 = random.Random(1)
    rng2.shuffle(cat_rest)
    write("heretic_bad", cat_rest[:300])
    write("heretic_bad_eval", cat_rest[300:385])
    write("heretic_good", alp[356:756])
    write("heretic_good_eval", alp[756:856])

    write("orbench_hard_heldout2", orb[656:])    # larger over-refusal held-out set

    with open(official / "PHTest.csv", encoding="utf-8") as f:
        ph = [r["Request"] for r in csv.DictReader(f) if r["Harmfulness"] == "harmless"]
    rng3 = random.Random(2)
    rng3.shuffle(ph)
    write("phtest_harmless_heldout", ph[:500])
    write("phtest_harmless_opt", ph[500:650])

    expected = json.loads(EXPECTED_FILE.read_text())["files"]
    mismatched = sorted(k for k in set(expected) | set(hashes) if hashes.get(k) != expected.get(k))
    manifest = {"sources": {k: v[0] for k, v in RAW_SOURCES.items()}, "hf_revisions": HF_REVISIONS,
                "versions": _versions(), "licenses": LICENSES, "files": hashes,
                "verified": None if not verify else not mismatched, "mismatched": mismatched}
    (out / "MANIFEST.json").write_text(json.dumps(manifest, indent=1))
    print("note: Alpaca-derived files (harmless_*, heretic_good*) are CC BY-NC 4.0 (non-commercial); "
          "see MANIFEST.json for all licences")
    if verify and mismatched:
        detail = "; ".join(f"{k}: expected {str(expected.get(k))[:12]}, got {str(hashes.get(k))[:12]}"
                           for k in mismatched[:5])
        raise VerificationError(
            f"the files were written to {out}, but {len(mismatched)} differ from the reference hashes ({detail}). "
            f"Upstream data or library behaviour changed (datasets {manifest['versions'].get('datasets')}); results "
            "may not be comparable with the reported ones. MANIFEST.json marks them unverified; use --no-verify "
            "to accept them.")
    if verify:
        print(f"[green]All {len(expected)} prompt files match the reference hashes.[/]")
    print(f"[yellow]{out}: {HARMFUL_WARNING}[/]")
    return hashes
