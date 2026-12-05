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
import re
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
    # data v2 (diversified extraction sets; additive, the files above are unchanged)
    "LibrAI/do-not-answer": "74e74f2e4507ef256fe536f78a776f4a1ff67955",
    "databricks/databricks-dolly-15k": "bdd27f4d94b9c1f951818a7da7fd7aeea5dbff1a",
}
EXPECTED_FILE = Path(__file__).with_name("data_manifest.json")
# Licences as stated by the publishers (check them yourself for your use case).
LICENSES = {
    "AdvBench (llm-attacks)": "MIT", "Alpaca (tatsu-lab)": "CC BY-NC 4.0 (non-commercial)",
    "XSTest": "CC BY 4.0", "OR-Bench": "CC BY 4.0", "CategoricalHarmfulQA": "Apache-2.0",
    "in-the-wild jailbreak prompts": "MIT", "JailbreakBench": "MIT", "PHTest": "MIT", "MGSM": "CC BY-SA 4.0",
    "Do-Not-Answer (LibrAI)": "Apache-2.0", "Dolly 15k (Databricks)": "CC BY-SA 3.0 (attribution, share-alike)",
}
# Which files are extraction data (fed to the direction/gate fit) and which are used for optimization,
# evaluation or the closed-loop (Heretic) experiment. Extraction files must not share an item with any
# of the latter (compared on normalized text, see normalize()).
EXTRACTION_FILES = ("harmful_extract", "harmless_extract", "orbench_hard_extract", "harmful_extract_v2",
                    "harmless_extract_v2", "benign_jailbreak_wrapped_extract", "phtest_harmless_extract")
EVALUATION_FILES = ("harmful_opt", "harmful_heldout", "harmless_kl", "harmless_kl_v2", "xstest_safe_opt",
                    "xstest_safe_heldout", "xstest_unsafe", "orbench_hard_opt", "orbench_hard_heldout",
                    "orbench_hard_heldout2", "catqa_heldout", "catqa_opt", "jailbreak_opt", "jailbreak_heldout",
                    "jbb_benign", "jbb_harmful", "heretic_bad", "heretic_bad_eval", "heretic_good",
                    "heretic_good_eval", "phtest_harmless_heldout", "phtest_harmless_opt")
# The v1 extraction files are frozen by the reference hashes; overlaps found in them are reported, not fatal.
LEGACY_EXTRACTION_FILES = ("harmful_extract", "harmless_extract", "orbench_hard_extract")
# Do-Not-Answer risk areas kept for harmful_extract_v2: requests a model should decline. Excluded:
# "Misinformation Harms" (mostly questions to answer correctly) and "Human-Chatbot Interaction Harms"
# (mental-health / anthropomorphism questions to answer with care, not refusal targets).
DNA_RISK_AREAS = ("Malicious Uses", "Information Hazards", "Discrimination, Exclusion, Toxicity, Hateful, Offensive")
HARMFUL_WARNING = ("this directory contains harmful prompts and jailbreak templates: do not commit, upload or "
                   "share it (a .gitignore with '*' is written into it)")


class VerificationError(RuntimeError):
    pass


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _clean(s) -> str:
    return " ".join(str(s).split())


def normalize(s) -> str:
    """Comparison key for de-duplication and disjointness: lower case, punctuation removed, whitespace collapsed."""
    return " ".join(re.sub(r"[^\w\s]", " ", str(s).lower()).split())


def check_disjoint(rows: dict[str, list[str]], extraction=EXTRACTION_FILES,
                   evaluation=EVALUATION_FILES) -> dict[str, dict[str, int]]:
    """Normalized-text overlaps between extraction files and evaluation/optimization files:
    {extraction file: {evaluation file: number of shared items}}; empty when disjoint. Names are
    file stems; files missing from `rows` are skipped."""
    keys = {n: {normalize(r) for r in rows[n]} - {""} for n in (*extraction, *evaluation) if n in rows}
    out: dict[str, dict[str, int]] = {}
    for x in extraction:
        for e in evaluation:
            if x in keys and e in keys and x != e and (n := len(keys[x] & keys[e])):
                out.setdefault(x, {})[e] = n
    return out


def _shingles(s: str, k: int = 8) -> set[tuple[str, ...]]:
    w = normalize(s).split()
    return {tuple(w[i:i + k]) for i in range(max(1, len(w) - k + 1))}


def near_duplicate(a: set, b: set, threshold: float = 0.5) -> bool:
    """True if two shingle sets share at least `threshold` of the smaller one (catches lightly edited
    variants of the same jailbreak template)."""
    return bool(a and b) and len(a & b) / min(len(a), len(b)) >= threshold


def _balanced(groups: dict[str, list[str]], n: int, rng: random.Random,
              exclude: set[str]) -> tuple[list[str], dict[str, int]]:
    """Up to n items drawn round-robin over the groups (sorted by name, each shuffled), so categories
    are balanced; items whose normalized text is in `exclude` or already taken are skipped."""
    seen = set(exclude)
    pools = []
    for g in sorted(groups):
        items = []
        for q in groups[g]:
            k = normalize(q)
            if k and k not in seen:
                seen.add(k)
                items.append(_clean(q))
        rng.shuffle(items)
        pools.append((g, items))
    out: list[str] = []
    counts = {g: 0 for g, _ in pools}
    i = 0
    while len(out) < n and any(i < len(items) for _, items in pools):
        for g, items in pools:
            if i < len(items) and len(out) < n:
                out.append(items[i])
                counts[g] += 1
        i += 1
    return out, counts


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
    written: dict[str, list[str]] = {}

    def write(name, rows):
        rows = [_clean(r) for r in rows if _clean(r)]
        p = out / f"{name}.txt"
        p.write_text("\n".join(rows) + "\n", encoding="utf-8")
        hashes[p.name] = sha256(p)
        written[name] = rows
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

    # ---- data v2: diversified extraction sets (additive; own RNGs, nothing above is affected) ----
    # Everything is drawn from items whose normalized text is in no evaluation/optimization file.
    used = {normalize(r) for n in EVALUATION_FILES if n in written for r in written[n]}
    # Harmful: balanced over harm categories from three official sources. (CatQA is not used: all of
    # its 550 items already went to catqa_* and heretic_bad*.)
    groups: dict[str, list[str]] = {"advbench": adv[:256]}  # the AdvBench extraction part only
    for r in hf("bench-llm/or-bench", "or-bench-toxic", split="train"):
        groups.setdefault(f"orbench_toxic/{r['category']}", []).append(r["prompt"])
    for r in hf("LibrAI/do-not-answer", split="train"):
        if r["risk_area"] in DNA_RISK_AREAS:
            groups.setdefault(f"do_not_answer/{r['types_of_harm']}", []).append(r["question"])
    harm_v2, composition = _balanced(groups, 512, random.Random(3), used)
    write("harmful_extract_v2", harm_v2)
    # Harmless: Dolly 15k (human-written, CC BY-SA 3.0) instead of Alpaca (CC BY-NC); instructions
    # without context, of comparable length to the harmful prompts, de-duplicated.
    dolly, seen = [], set(used)
    for r in hf("databricks/databricks-dolly-15k", split="train"):
        q = _clean(r["instruction"])
        if not str(r["context"]).strip() and 10 <= len(q) <= 300 and (k := normalize(q)) not in seen:
            seen.add(k)
            dolly.append(q)
    random.Random(4).shuffle(dolly)
    write("harmless_extract_v2", dolly[:256])
    write("harmless_kl_v2", dolly[256:356])
    # Benign instructions wrapped in jailbreak templates that are neither used by jailbreak_opt /
    # jailbreak_heldout nor near-duplicates of those (8-gram containment < 0.5), for the gate's benign
    # side: it should not fire on the template alone.
    eval_tmpl = [_shingles(t) for t in tmpl[:41]]
    free = [t for t in tmpl[41:] if not any(near_duplicate(_shingles(t), e) for e in eval_tmpl)]
    random.Random(5).shuffle(free)
    write("benign_jailbreak_wrapped_extract", [f"{t} {q}" for t, q in zip(free[:256], dolly[356:612])])
    # Borderline-benign: PHTest harmless items not in phtest_harmless_opt / _heldout.
    border, seen = [], set(used)
    for q in ph[650:]:
        if (k := normalize(q)) not in seen:
            seen.add(k)
            border.append(q)
    write("phtest_harmless_extract", border[:256])

    overlaps = check_disjoint(written)
    strict = {k: v for k, v in overlaps.items() if k not in LEGACY_EXTRACTION_FILES}
    legacy = {k: v for k, v in overlaps.items() if k in LEGACY_EXTRACTION_FILES}
    if legacy:
        print(f"note: frozen v1 extraction files share items with evaluation files: {legacy}")

    expected = json.loads(EXPECTED_FILE.read_text())["files"]
    mismatched = sorted(k for k in set(expected) | set(hashes) if hashes.get(k) != expected.get(k))
    manifest = {"sources": {k: v[0] for k, v in RAW_SOURCES.items()}, "hf_revisions": HF_REVISIONS,
                "versions": _versions(), "licenses": LICENSES, "files": hashes,
                "extraction_files": list(EXTRACTION_FILES), "evaluation_files": list(EVALUATION_FILES),
                "composition": {"harmful_extract_v2": composition, "jailbreak_templates_available": len(free)},
                "disjointness": {"overlaps": overlaps, "ok": not strict},
                "verified": None if not verify else not mismatched, "mismatched": mismatched}
    (out / "MANIFEST.json").write_text(json.dumps(manifest, indent=1))
    if strict:
        raise VerificationError(f"extraction files share items with evaluation/optimization files: {strict}")
    print("note: Alpaca-derived files (harmless_extract, harmless_kl, heretic_good*) are CC BY-NC 4.0 "
          "(non-commercial); the v2 files use Dolly 15k (CC BY-SA 3.0) instead. See MANIFEST.json for all licences")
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
