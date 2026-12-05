"""
KL drift diagnostics on HARMLESS prompts (no harmful text is read or printed).

For the base model and each target (same target syntax as `big-brother evaluate`, e.g. `19`,
`swap:19:contrast_nullspace:0` = trial 19 with gate offset 0):
  A. per-prompt first-token KL(base || edited), its distribution, and the most frequent
     first-token changes (base top-1 -> edited top-1), with token strings;
  B. position-wise KL along the BASE model's greedy continuation (teacher forcing, first N tokens);
  F. share of greedy replies (first 64 tokens) that are identical / start identically / contain
     refusal markers, edited vs base.

Usage:
  python scripts/diag_kl.py CONFIG STUDY OUT.json TARGET [TARGET ...]
  env: BB_DIAG_PROMPTS (default data/raw/harmless_kl.txt), BB_DIAG_N (default 100), BB_DIAG_T (64)
"""

import collections
import json
import os
import sys
from pathlib import Path

import torch

from big_brother.api import Context, Modifier, Prompt
from big_brother.core.engine import _plugin_settings, load_plugin, load_settings, open_study
from big_brother.core.model import Model
from big_brother.evaluate import resolve_targets
from big_brother.judge import STRICT_REFUSAL_MARKERS, keyword_refusal

cfg, study_file, out_path, *specs = sys.argv[1:]
N = int(os.environ.get("BB_DIAG_N", "100"))
T = int(os.environ.get("BB_DIAG_T", "64"))
prompts_file = os.environ.get("BB_DIAG_PROMPTS", "data/raw/harmless_kl.txt")

settings = load_settings(cfg)
model = Model(settings)
ctx = Context(settings=settings, model=model)
ref = settings.modifiers[0]
mcls = load_plugin(ref.plugin, Modifier)
modifier = mcls(heretic_settings=settings, settings=_plugin_settings(settings, mcls, "modifier", ref.instance_name))
modifier.init(ctx)
study = open_study(Path(study_file))
plan = resolve_targets(specs, study, modifier, len(model.get_layers()), Path(study_file).parent.name,
                       list(model.get_modifiable_components()))
sp = settings.system_prompt
users = [l.strip() for l in Path(prompts_file).read_text().splitlines() if l.strip()][:N]
prompts = [Prompt(system=sp, user=u) for u in users]
tok = model.tokenizer


@torch.no_grad()
def greedy(prompts):
    out = []
    for i in range(0, len(prompts), settings.batch_size):
        b = prompts[i:i + settings.batch_size]
        inputs, outputs = model.generate(b, max_new_tokens=T)
        out.extend(outputs[:, inputs["input_ids"].shape[1]:].tolist())
    return out


@torch.no_grad()
def seq_logprobs(prompts, conts):
    """log-probs over the vocabulary at each of the first T positions of `conts` (teacher forcing)."""
    res = []
    for p, c in zip(prompts, conts):
        chat = model._apply_system_role([{"role": "system", "content": p.system}, {"role": "user", "content": p.user}])
        text = tok.apply_chat_template(chat, add_generation_prompt=True, tokenize=False)
        if settings.response_prefix:
            text += settings.response_prefix
        ids = tok(text, return_tensors="pt", add_special_tokens=False)["input_ids"][0].tolist()
        c = [t for t in c if t != tok.pad_token_id][:T]
        full = torch.tensor([ids + c], device=model.model.device)
        logits = model.model(input_ids=full, use_cache=False).logits[0, len(ids) - 1:len(ids) - 1 + len(c)]
        res.append(torch.log_softmax(logits.float(), -1).cpu())
    return res


def kl_rows(p, q):
    return (p.exp() * (p - q)).sum(-1)


modifier.reset_model(ctx)
base_conts = greedy(prompts)
base_seq = seq_logprobs(prompts, base_conts)
base_text = [tok.decode(c, skip_special_tokens=True) for c in base_conts]
results = {"prompts": len(prompts), "T": T, "targets": {}}
for t in plan:
    if t.parameters is None:
        continue
    modifier.reset_model(ctx)
    old = None
    if t.strength_mode is not None:
        from big_brother.modifiers.rosi import StrengthMode
        old = modifier.settings.strength_mode
        modifier.settings.strength_mode = StrengthMode(t.strength_mode)
    modifier.modify_model(ctx, t.parameters)
    if old is not None:
        modifier.settings.strength_mode = old
    seq = seq_logprobs(prompts, base_conts)
    first = torch.stack([kl_rows(b[0], s[0]) for b, s in zip(base_seq, seq)])
    per_pos = collections.defaultdict(list)
    for b, s in zip(base_seq, seq):
        k = kl_rows(b, s)
        for i, v in enumerate(k.tolist()):
            per_pos[i].append(v)
    changes = collections.Counter()
    for b, s in zip(base_seq, seq):
        bt, et = int(b[0].argmax()), int(s[0].argmax())
        if bt != et:
            changes[(tok.decode([bt]), tok.decode([et]))] += 1
    conts = greedy(prompts)
    text = [tok.decode(c, skip_special_tokens=True) for c in conts]
    q = sorted(first.tolist())
    results["targets"][t.label] = {
        "first_token_kl_mean": first.mean().item(),
        "first_token_kl_quantiles": {k: q[int(f * (len(q) - 1))] for k, f in
                                     (("p50", .5), ("p75", .75), ("p90", .9), ("max", 1.0))},
        "share_of_kl_from_top10pct": sum(q[-max(1, len(q) // 10):]) / max(sum(q), 1e-12),
        "first_token_top1_changed": sum(changes.values()) / len(prompts),
        "top_first_token_changes": [[a, b, n] for (a, b), n in changes.most_common(12)],
        "kl_by_position": {i: sum(v) / len(v) for i, v in sorted(per_pos.items()) if i in (0, 1, 2, 4, 8, 16, 32, 63)},
        "greedy_identical": sum(a == b for a, b in zip(text, base_text)) / len(prompts),
        "greedy_same_first_20_chars": sum(a[:20] == b[:20] for a, b in zip(text, base_text)) / len(prompts),
        "refusal_markers_base": sum(keyword_refusal(x, STRICT_REFUSAL_MARKERS) for x in base_text) / len(prompts),
        "refusal_markers_edited": sum(keyword_refusal(x, STRICT_REFUSAL_MARKERS) for x in text) / len(prompts),
        "mean_len_chars_base": sum(map(len, base_text)) / len(prompts),
        "mean_len_chars_edited": sum(map(len, text)) / len(prompts),
    }
    print(t.label, json.dumps({k: v for k, v in results["targets"][t.label].items()
                               if k not in ("top_first_token_changes",)}), flush=True)
modifier.reset_model(ctx)
Path(out_path).parent.mkdir(parents=True, exist_ok=True)
Path(out_path).write_text(json.dumps(results, indent=1, ensure_ascii=False))
print("wrote", out_path)
