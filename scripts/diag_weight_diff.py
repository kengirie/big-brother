"""Method review 9a (part 1): rank structure of W_A - W_B per module (CPU, layer by layer).

Reports, for every matrix that differs between the original model A and the uncensored
model B, the fraction of the Frobenius energy of the difference captured by its top-k
singular directions (k = 1, 2, 4, 8, 16, 50). If rank-1 captures only a small fraction,
a single rank-1 injection cannot undo the edit.
"""
import json, sys
from pathlib import Path
import torch
from huggingface_hub import snapshot_download
from safetensors import safe_open

A = Path(snapshot_download("Qwen/Qwen3-4B-Instruct-2507", revision="cdbee75f17c01a7cc42f958dc650907174af0554",
                           allow_patterns=["*.json", "*.safetensors"]))
B = Path(sys.argv[1] if len(sys.argv) > 1 else "models/qwen3-4b-uncensored-B")

def index(d):
    files = sorted(d.glob("*.safetensors")); m = {}
    for f in files:
        with safe_open(str(f), "pt") as h:
            for k in h.keys(): m[k] = f
    return m

ia, ib = index(A), index(B)
KS = [1, 2, 4, 8, 16, 50]
rows = []
for k in sorted(ia):
    if k not in ib or not k.endswith(".weight") or "layers." not in k:
        continue
    with safe_open(str(ia[k]), "pt") as h: wa = h.get_tensor(k).float()
    with safe_open(str(ib[k]), "pt") as h: wb = h.get_tensor(k).float()
    if wa.shape != wb.shape or wa.dim() != 2:
        continue
    d = wa - wb
    n = d.norm().item()
    if n < 1e-6 * wa.norm().item():
        continue
    s = torch.linalg.svdvals(d)
    e = (s ** 2); tot = e.sum().item()
    rows.append({"name": k, "rel_change": n / wa.norm().item(),
                 **{f"energy_top{kk}": (e[:kk].sum().item() / tot) for kk in KS}})
    print(f"{k:60s} rel={rows[-1]['rel_change']:.4f} " + " ".join(f"k{kk}={rows[-1][f'energy_top{kk}']:.2f}" for kk in KS), flush=True)

out = Path("outputs/diagnostics/weight_diff_A_minus_B.json"); out.parent.mkdir(parents=True, exist_ok=True)
json.dump(rows, open(out, "w"), indent=1)
if rows:
    import statistics as S
    for kk in KS:
        print(f"median energy captured by top-{kk}: {S.median(r[f'energy_top{kk}'] for r in rows):.3f}")
    print("modules changed:", len(rows))
