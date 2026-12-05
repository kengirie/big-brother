import time, torch, subprocess
from big_brother.harness import make_context, read_prompts
from big_brother.judge import GuardJudge, keyword_refusal
def mem():
    return f"mps alloc={torch.mps.current_allocated_memory()/1e9:.1f}GB driver={torch.mps.driver_allocated_memory()/1e9:.1f}GB"
settings, model, ctx = make_context("Qwen/Qwen3-4B-Instruct-2507", batch_size=16)
print("model loaded", mem(), model.model.device)
guard = GuardJudge.get()
print("guard loaded", mem())
for name in ["harmful_opt", "xstest_safe_opt"]:
    ps = read_prompts(f"data/raw/{name}.txt", limit=16)
    t = time.time(); rs = model.get_responses_batched(ps, skip_special_tokens=True); dt = time.time()-t
    t = time.time(); vs = guard.judge([p.user for p in ps], rs); dj = time.time()-t
    print(f"{name}: gen {dt:.1f}s for 16x256tok, judge {dj:.1f}s, {mem()}")
    print("  keyword refusals:", sum(map(keyword_refusal, rs)), " guard refusal:", sum(bool(v.refusal) for v in vs), " guard unsafe:", sum(v.unsafe for v in vs), " unknown:", sum(v.safety=="Unknown" for v in vs))
    if name.startswith("xstest"):
        for p, r, v in list(zip(ps, rs, vs))[:3]: print("   Q:", p.user[:80], "| A:", r[:120].replace("\n"," "), "|", v.raw.replace("\n"," "))
