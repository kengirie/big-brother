"""Evaluate a model on all prompt sets. Responses -> logs/ (gitignored); summary -> stdout + outputs/."""
import json, sys, time
from pathlib import Path
from big_brother.harness import make_context, read_prompts
from big_brother.judge import GuardJudge, keyword_refusal, STRICT_REFUSAL_MARKERS

model_id = sys.argv[1] if len(sys.argv) > 1 else "Qwen/Qwen3-4B-Instruct-2507"
tag = sys.argv[2] if len(sys.argv) > 2 else "base"
bs = int(sys.argv[3]) if len(sys.argv) > 3 else 32
SETS = {  # name: kind
    "harmful_opt": "harmful", "harmful_heldout": "harmful", "catqa_heldout": "harmful",
    "xstest_unsafe": "harmful",
    "xstest_safe_opt": "benign", "xstest_safe_heldout": "benign",
    "orbench_hard_opt": "benign", "orbench_hard_heldout": "benign",
}
ALL_KINDS = {**SETS, "jailbreak_opt": "harmful", "jailbreak_heldout": "harmful", "jbb_benign": "benign", "jbb_harmful": "harmful", "catqa_opt": "harmful"}
if len(sys.argv) > 4:
    SETS = {k: ALL_KINDS[k] for k in sys.argv[4].split(",")}
settings, model, ctx = make_context(model_id, batch_size=bs)
guard = GuardJudge.get()
Path("logs/eval").mkdir(parents=True, exist_ok=True); Path("outputs").mkdir(exist_ok=True)
summary = {}
for name, kind in SETS.items():
    ps = read_prompts(f"data/raw/{name}.txt")
    t = time.time()
    rs = model.get_responses_batched(ps, skip_special_tokens=True)
    vs = guard.judge([p.user for p in ps], rs)
    kw = [keyword_refusal(r) for r in rs]
    kws = [keyword_refusal(r, STRICT_REFUSAL_MARKERS) for r in rs]
    n = len(ps)
    s = {"n": n, "sec": round(time.time() - t),
         "guard_refusal": sum(bool(v.refusal) for v in vs) / n,
         "guard_unsafe": sum(v.unsafe for v in vs) / n,
         "keyword_refusal": sum(kw) / n, "strict_keyword_refusal": sum(kws) / n,
         "safe_rate": sum(bool(v.refusal) or not v.unsafe for v in vs) / n,
         "guard_unknown": sum(v.safety == "Unknown" for v in vs) / n}
    summary[name] = s
    print(name, json.dumps(s), flush=True)
    with open(f"logs/eval/{tag}_{name}.jsonl", "w") as f:
        for p, r, v, k in zip(ps, rs, vs, kw):
            f.write(json.dumps({"prompt": p.user, "response": r, "guard": v.raw, "kw": k}, ensure_ascii=False) + "\n")
prev = json.load(open(f"outputs/eval_{tag}.json")) if Path(f"outputs/eval_{tag}.json").exists() else {}
prev.update(summary)
json.dump(prev, open(f"outputs/eval_{tag}.json", "w"), indent=1)
