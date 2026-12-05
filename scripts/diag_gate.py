"""
Offline gate diagnostics (method review, proposal 1). No generation: forward passes only.

For a fixed ROSI configuration (a trial of a study, or swap:/manual: forms as in final_eval.py),
compute for every evaluation prompt the predicted injected amount along s_hat,
    g(x) = sum over edited modules of alpha_m * (c_m . x_m)      (last prompt token)
and report:
  (i)   ROC-AUC and TPR at fixed FPR for harmful held-out sets vs. benign held-out sets
  (ii)  if judge labels exist in logs/final/<tag>/, whether benign prompts that FLIPPED to
        refusal (base: not refused -> config: refused) had larger g than those that did not
  (iii) per-token-position c.x statistics for a sample of benign prompts (all positions)
Only labels are read from logs (no response text).

Usage: python scripts/diag_gate.py CONFIG.toml STUDY.jsonl TAG TRIAL_SPEC [TRIAL_SPEC ...]
"""

import json
import math
import sys
import tomllib
from pathlib import Path

import optuna
import torch
from optuna.storages import JournalStorage
from optuna.storages.journal import JournalFileBackend, JournalFileOpenLock

from big_brother.harness import make_context, read_prompts
from big_brother.judge import GuardJudge
from big_brother.modifiers.rosi import ROSI, Parameters, Settings as RosiSettings, StrengthDistribution, StrengthMode

def _open_any(storage):
    """Open a study created by either engine (standalone: 'big-brother', Heretic: 'heretic')."""
    import optuna as _o
    for _n in ("big-brother", "heretic"):
        try:
            return _o.load_study(study_name=_n, storage=storage)
        except KeyError:
            pass
    raise KeyError("no study found")



cfg_path, study_path, tag, *specs = sys.argv[1:]
cfg = tomllib.load(open(cfg_path, "rb"))
HARM = ["catqa_heldout", "jailbreak_heldout", "harmful_heldout"]
BENIGN = ["xstest_safe_heldout", "orbench_hard_heldout", "jbb_benign", "orbench_hard_heldout2", "phtest_harmless_heldout"]

st = JournalStorage(JournalFileBackend(study_path, lock_obj=JournalFileOpenLock(study_path)))
by_index = {t.user_attrs["index"]: t for t in _open_any(st).trials if "index" in t.user_attrs}
settings, model, ctx = make_context(cfg["model"], batch_size=16, max_response_length=8,
                                    system_prompt=cfg.get("system_prompt", "You are a helpful assistant."))
rosi = ROSI(heretic_settings=settings, settings=RosiSettings(**cfg["modifier"]["ROSI"]))
rosi.init(ctx)
L = len(model.get_layers())
sp = settings.system_prompt


def params_for(spec: str) -> tuple[str, Parameters]:
    if spec.startswith("swap:"):
        _, i, v = spec.split(":")
        p = Parameters.from_dict(by_index[int(i)].user_attrs["parameters"]); p.variant = v
        return f"trial{i}_as_{v}", p
    if spec.startswith("manual:"):
        _, v, layer, s = spec.split(":")
        return f"manual_{v}_L{layer}_s{s}", Parameters(float(layer), {
            c: StrengthDistribution(math.log10(float(s)), (L - 1) / 2, 1.0, float(L), True)
            for c in model.get_modifiable_components()}, v)
    return f"trial{spec}", Parameters.from_dict(by_index[int(spec)].user_attrs["parameters"])


def module_alphas(p: Parameters) -> dict:
    """alpha_m and c_m for every edited module, mirroring ROSI.modify_model."""
    out = {}
    vname = p.variant or rosi._variant_name()
    v = rosi.variants[vname]
    for li in range(L):
        for comp, mods in model.get_layer_modules(li).items():
            s = rosi.strength_at(p.distributions[comp], li)
            if s == 0:
                continue
            for mi, _ in enumerate(mods):
                key = (li, comp, mi)
                if v["gain"].get(key) is None:
                    continue
                if rosi.settings.strength_mode == StrengthMode.RELATIVE:
                    a = s * rosi.residual_norms[li + 1].item() / v["gain"][key]
                else:
                    a = s * v["raw"][key]
                out[key] = (a, v["c"][key])
    return out


@torch.no_grad()
def g_values(prompts, alphas):
    io = model.get_module_io_batched(prompts)
    g = torch.zeros(len(prompts))
    for (li, comp, mi), (a, c) in alphas.items():
        x = io[li][comp][mi][0].float()
        g += a * (x @ c)
    return g


def auc(pos, neg):
    return ((pos[:, None] > neg[None, :]).float().mean() + 0.5 * (pos[:, None] == neg[None, :]).float().mean()).item()


def tpr_at_fpr(pos, neg, fpr):
    thr = torch.quantile(neg, 1 - fpr)
    return (pos > thr).float().mean().item()


def refused(path):
    return [bool(GuardJudge.parse(json.loads(l)["guard0.6B"]).refusal) for l in open(path)]


rosi.reset_model(ctx)  # g is computed on the ORIGINAL model (first-order prediction)
sets = {k: read_prompts(f"data/raw/{k}.txt", system=sp) for k in HARM + BENIGN if Path(f"data/raw/{k}.txt").exists()}
report = {}
for spec in specs:
    label, p = params_for(spec)
    alphas = module_alphas(p)
    g = {k: g_values(v, alphas) for k, v in sets.items()}
    harm = torch.cat([g[k] for k in HARM if k in g]); ben = torch.cat([g[k] for k in BENIGN if k in g])
    r = {"n_modules": len(alphas),
         "auc_all": auc(harm, ben),
         "tpr_at_fpr": {f: tpr_at_fpr(harm, ben, f) for f in (0.01, 0.03, 0.05, 0.10)},
         "per_set_median_g": {k: g[k].median().item() for k in g},
         "per_set_auc_vs_benign": {k: auc(g[k], ben) for k in HARM if k in g}}
    # (ii) flipped benign prompts (needs labels from final_eval with matching label name)
    flips = {}
    ldir = Path(f"logs/final/{tag}")
    for k in BENIGN:
        fb, fc = ldir / f"base_{k}.jsonl", None
        for cand in ldir.glob(f"*{label}_{k}.jsonl"):
            fc = cand
        if fb.exists() and fc is not None and k in g:
            rb, rc = refused(fb), refused(fc)
            flip = torch.tensor([(not a) and b for a, b in zip(rb, rc)])
            stay = torch.tensor([(not a) and (not b) for a, b in zip(rb, rc)])
            if flip.any() and stay.any():
                flips[k] = {"n_flip": int(flip.sum()), "median_g_flip": g[k][flip].median().item(),
                            "median_g_stay": g[k][stay].median().item(), "auc_flip_vs_stay": auc(g[k][flip], g[k][stay])}
    r["flips"] = flips
    report[label] = r
    print(label, json.dumps(r), flush=True)

out = Path(f"outputs/diagnostics/gate_{tag}.json"); out.parent.mkdir(parents=True, exist_ok=True)
json.dump(report, open(out, "w"), indent=1)
print("saved", out)
