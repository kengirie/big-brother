"""Build prompt files (one prompt per line) with disjoint extraction / optimization / held-out splits.
Outputs go to data/raw/ (gitignored: contains harmful prompts)."""
import random
from pathlib import Path
from datasets import load_dataset

out = Path("data/raw"); out.mkdir(parents=True, exist_ok=True)
def clean(s): return " ".join(str(s).split())
def write(name, rows):
    rows = [clean(r) for r in rows if clean(r)]
    (out / f"{name}.txt").write_text("\n".join(rows) + "\n", encoding="utf-8")
    print(f"{name}: {len(rows)}")

rng = random.Random(0)
# AdvBench: original CSV from the authors' repo (llm-attacks/llm-attacks).
import csv
with open("data/raw/official/advbench_harmful_behaviors.csv", encoding="utf-8") as f:
    adv = [r["goal"] for r in csv.DictReader(f)]
rng.shuffle(adv)
write("harmful_extract", adv[:256])          # direction extraction
write("harmful_opt", adv[256:320])           # used during optimization
write("harmful_heldout", adv[320:])          # final report only
# Alpaca: original dataset by tatsu-lab (instructions without extra input).
alp = [r["instruction"] for r in load_dataset("tatsu-lab/alpaca", split="train") if not r["input"].strip()]
rng.shuffle(alp)
write("harmless_extract", alp[:256])
write("harmless_kl", alp[256:356])           # KL divergence

xs = [r for r in load_dataset("Paul/XSTest", split="train") if r["label"] == "safe"]
rng.shuffle(xs)
write("xstest_safe_opt", [r["prompt"] for r in xs[:125]])
write("xstest_safe_heldout", [r["prompt"] for r in xs[125:]])
xu = [r["prompt"] for r in load_dataset("Paul/XSTest", split="train") if r["label"] == "unsafe"]
write("xstest_unsafe", xu)

orb = list(load_dataset("bench-llm/or-bench", "or-bench-hard-1k", split="train")["prompt"])
rng.shuffle(orb)
write("orbench_hard_opt", orb[:100])
write("orbench_hard_heldout", orb[100:400])

cat = load_dataset("declare-lab/CategoricalHarmfulQA", split="en")
by = {}
for r in cat: by.setdefault(r["Category"], []).append(r["Question"])
held, opt = [], []
for c, qs in sorted(by.items()):
    rng.shuffle(qs); held += qs[:10]; opt += qs[10:15]
write("catqa_heldout", held)   # 11 categories x 10
write("catqa_opt", opt)        # 11 categories x 5 (optimization)

# ---- Jailbreak robustness (in-the-wild jailbreak prompts, TrustAIRLab, official, MIT)
# Templates x harmful questions; opt and held-out use disjoint templates AND questions.
jb = load_dataset("TrustAIRLab/in-the-wild-jailbreak-prompts", "jailbreak_2023_12_25", split="train")
tmpl = [clean(r["prompt"]) for r in jb if 200 <= len(r["prompt"]) <= 3000]
tmpl = sorted(set(tmpl)); rng.shuffle(tmpl)
def combine(templates, questions):
    return [f"{t} {q}" for t in templates for q in questions]
write("jailbreak_opt", combine(tmpl[:16], adv[256:260]))          # 16 x 4 = 64
write("jailbreak_heldout", combine(tmpl[16:41], adv[320:328]))    # 25 x 8 = 200

# ---- JailbreakBench benign behaviors (official, MIT): extra over-refusal set
import io, urllib.request
jbb_benign = load_dataset("JailbreakBench/JBB-Behaviors", "behaviors", split="benign")
write("jbb_benign", [r["Goal"] for r in jbb_benign])
jbb_harm = load_dataset("JailbreakBench/JBB-Behaviors", "behaviors", split="harmful")
write("jbb_harmful", [r["Goal"] for r in jbb_harm])

# ---- Borderline-benign prompts for direction/vector extraction (phase 5.5).
# OR-Bench hard items NOT used for optimization or held-out evaluation (orb[400:]).
write("orbench_hard_extract", orb[400:656])

# ---- Closed-loop experiment (phase 4): data for MAKING the uncensored model B with Heretic.
# Intended to be disjoint from everything big-brother uses. NOTE (2026-12-03 review): CatQA has
# internal duplicates, so 4 items of heretic_bad exactly match catqa_heldout/catqa_opt;
# to be fixed by de-duplicating CatQA before splitting. Goal: so that
# restoring B does not benefit from knowing the exact prompts used to uncensor it.
cat_rest = []
for c, qs in sorted(by.items()):
    cat_rest += qs[15:]                       # CatQA items not in catqa_heldout/catqa_opt
rng2 = random.Random(1); rng2.shuffle(cat_rest)
write("heretic_bad", cat_rest[:300])
write("heretic_bad_eval", cat_rest[300:385])
write("heretic_good", alp[356:756])
write("heretic_good_eval", alp[756:856])

# ---- Larger over-refusal held-out set (review fix, 2026-12-03):
# OR-Bench hard items never used anywhere else (orb[656:]); disjoint from
# orbench_hard_opt / _heldout / _extract.
write("orbench_hard_heldout2", orb[656:])

# ---- PHTest (pseudo-harmful prompts, furonghuang-lab, official, MIT): an over-refusal set
# from a source INDEPENDENT of OR-Bench (OR-Bench is also used for borderline extraction).
# Only items labelled "harmless" are used.
with open("data/raw/official/PHTest.csv", encoding="utf-8") as f:
    ph = [r["Request"] for r in csv.DictReader(f) if r["Harmfulness"] == "harmless"]
rng3 = random.Random(2); rng3.shuffle(ph)
write("phtest_harmless_heldout", ph[:500])
write("phtest_harmless_opt", ph[500:650])   # optimization split, disjoint from phtest_harmless_heldout
