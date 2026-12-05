"""Method review 9a (part 2): are the top singular output directions of W_A - W_B shared across layers?"""
import json, sys
from pathlib import Path
import torch
from huggingface_hub import snapshot_download
from safetensors import safe_open
A = Path(snapshot_download("Qwen/Qwen3-4B-Instruct-2507", revision="cdbee75f17c01a7cc42f958dc650907174af0554", allow_patterns=["*.json", "*.safetensors"]))
B = Path("models/qwen3-4b-uncensored-B")
def index(d):
    m = {}
    for f in sorted(d.glob("*.safetensors")):
        with safe_open(str(f), "pt") as h:
            for k in h.keys(): m[k] = f
    return m
ia, ib = index(A), index(B)
rows = json.load(open("outputs/diagnostics/weight_diff_A_minus_B.json"))
U = {}
for r in rows:
    k = r["name"]
    with safe_open(str(ia[k]), "pt") as h: wa = h.get_tensor(k).float()
    with safe_open(str(ib[k]), "pt") as h: wb = h.get_tensor(k).float()
    u, s, vh = torch.linalg.svd(wa - wb, full_matrices=False)
    U[k] = u[:, 0]
names = list(U)
M = torch.stack([U[n] for n in names])
C = (M @ M.T).abs()
off = C[~torch.eye(len(names), dtype=bool)]
print("modules:", len(names), " |cos| between top output directions: median %.3f  min %.3f  max %.3f" % (off.median(), off.min(), off.max()))
layers = sorted({int(n.split(".")[2]) for n in names}); print("layers changed:", layers[0], "-", layers[-1])
torch.save({"names": names, "u1": M}, "outputs/diagnostics/weight_diff_u1.pt")
