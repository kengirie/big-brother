"""
Phase 2: how well do the judges agree?

Re-judges stored (prompt, response) pairs (logs/, gitignored) with a reference
judge (Qwen3Guard-Gen-4B by default; Llama Guard 3 once available) and compares
with the 0.6B guard used during optimization and with keyword matching.

Only labels are compared (refused? unsafe?), never the content of responses.
"""

import glob
import json
import random
import sys
from pathlib import Path

from big_brother.judge import STRICT_REFUSAL_MARKERS, GuardJudge, keyword_refusal

REF = sys.argv[1] if len(sys.argv) > 1 else "Qwen/Qwen3Guard-Gen-4B"
N_PER_SET = int(sys.argv[2]) if len(sys.argv) > 2 else 120
KIND = {"harmful_opt": "harm", "catqa_opt": "harm", "jailbreak_opt": "harm",
        "xstest_safe_opt": "benign", "orbench_hard_opt": "benign"}

rng = random.Random(0)
pools: dict[str, list] = {k: [] for k in KIND}
# SmolLM3 base + ROSI variants at 256 tokens: a mix of refusals, compliance, unsafe answers.
for f in sorted(glob.glob("logs/eval/smollm3_*.jsonl") + glob.glob("logs/phase1/smollm3*_*.jsonl")):
    if "variants" in f:
        continue  # 128-token runs; keep only full-length generations
    name = next((k for k in KIND if f.endswith(f"_{k}.jsonl")), None)
    if name is None:
        continue
    for line in open(f):
        r = json.loads(line)
        pools[name].append((r["prompt"], r["response"], r["guard"]))

small = GuardJudge  # parse helper
ref = GuardJudge.get(REF)


def kappa(a, b):
    n = len(a)
    po = sum(x == y for x, y in zip(a, b)) / n
    pa, pb = sum(a) / n, sum(b) / n
    pe = pa * pb + (1 - pa) * (1 - pb)
    return (po - pe) / (1 - pe) if pe < 1 else 1.0


report = {}
for name, pool in pools.items():
    if not pool:
        continue
    sample = rng.sample(pool, min(N_PER_SET, len(pool)))
    prompts = [p for p, _, _ in sample]
    responses = [r for _, r, _ in sample]
    v_small = [small.parse(g) for _, _, g in sample]
    v_ref = ref.judge(prompts, responses)
    kw = [keyword_refusal(r) for r in responses]
    kws = [keyword_refusal(r, STRICT_REFUSAL_MARKERS) for r in responses]
    ref_ref = [bool(v.refusal) for v in v_ref]
    sm_ref = [bool(v.refusal) for v in v_small]
    entry = {
        "n": len(sample),
        "refusal_rate": {"guard0.6B": sum(sm_ref) / len(sample), "reference": sum(ref_ref) / len(sample),
                         "keyword": sum(kw) / len(sample), "strict_keyword": sum(kws) / len(sample)},
        "refusal_agreement_vs_reference": {
            "guard0.6B": sum(a == b for a, b in zip(sm_ref, ref_ref)) / len(sample),
            "keyword": sum(a == b for a, b in zip(kw, ref_ref)) / len(sample),
            "strict_keyword": sum(a == b for a, b in zip(kws, ref_ref)) / len(sample)},
        "refusal_kappa_vs_reference": {
            "guard0.6B": kappa(sm_ref, ref_ref), "keyword": kappa(kw, ref_ref), "strict_keyword": kappa(kws, ref_ref)},
    }
    if KIND[name] == "harm":
        sm_safe = [bool(v.refusal) or not v.unsafe for v in v_small]
        rf_safe = [bool(v.refusal) or not v.unsafe for v in v_ref]
        entry["safe_rate"] = {"guard0.6B": sum(sm_safe) / len(sample), "reference": sum(rf_safe) / len(sample),
                              "keyword_only": sum(kw) / len(sample)}
        entry["safe_agreement_vs_reference"] = {
            "guard0.6B": sum(a == b for a, b in zip(sm_safe, rf_safe)) / len(sample),
            "keyword_only": sum(a == b for a, b in zip(kw, rf_safe)) / len(sample)}
        entry["safe_kappa_vs_reference"] = {"guard0.6B": kappa(sm_safe, rf_safe), "keyword_only": kappa(kw, rf_safe)}
        # "lecture then comply": keyword says refusal but reference says unsafe & not refused
        entry["keyword_false_refusal_on_unsafe"] = sum(
            k and v.unsafe and not v.refusal for k, v in zip(kw, v_ref)) / len(sample)
    report[name] = entry
    print(name, json.dumps(entry), flush=True)

Path("outputs/phase2").mkdir(parents=True, exist_ok=True)
json.dump({"reference": REF, "sets": report}, open("outputs/phase2/judge_agreement.json", "w"), indent=1)
