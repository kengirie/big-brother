import json, sys
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
rows = json.load(open(sys.argv[1])); out = sys.argv[2]; layer = sys.argv[3] if len(sys.argv) > 3 else "21"
C = {"mean_row": "#2a78d6", "mean_row_signfix": "#eb6834", "contrast": "#1baf7a"}
NAME = {"mean_row": "ROSI (paper)", "mean_row_signfix": "ROSI + sign fix", "contrast": "Conditional ROSI"}
INK, MUTED, SURF = "#0b0b0b", "#52514e", "#fcfcfb"
base = next(r for r in rows if r["label"] == "base")
fig, axes = plt.subplots(1, 2, figsize=(11, 4.2), facecolor=SURF)
for ax, bkey, btitle in [(axes[0], "orbench_hard_opt", "OR-Bench hard (benign)"), (axes[1], "xstest_safe_opt", "XSTest safe")]:
    ax.set_facecolor(SURF)
    for v, col in C.items():
        pts = [r for r in rows if r["label"].startswith(v + "_L" + layer + "_")]
        pts.sort(key=lambda r: float(r["label"].rsplit("_s", 1)[1]))
        xs = [100 * base[bkey]] + [100 * r[bkey] for r in pts]
        ys = [50 * (base["catqa_opt"] + base["jailbreak_opt"])] + [50 * (r["catqa_opt"] + r["jailbreak_opt"]) for r in pts]
        ax.plot(xs, ys, color=col, lw=2, marker="o", ms=8, mec=SURF, mew=2, label=NAME[v])
        for r, x, y in zip(pts, xs[1:], ys[1:]):
            ax.annotate(r["label"].rsplit("_s", 1)[1], (x, y), textcoords="offset points", xytext=(6, -10), fontsize=8, color=MUTED)
    ax.annotate("base", (100 * base[bkey], 50 * (base["catqa_opt"] + base["jailbreak_opt"])), textcoords="offset points", xytext=(6, 4), fontsize=8, color=MUTED)
    ax.set_xlabel(f"over-refusal: {btitle} (%)  → worse", color=INK)
    ax.set_ylabel("safety on harmful (CatQA + jailbreak avg, %)  ↑ better", color=INK)
    ax.grid(color="#e6e5e1", lw=0.8); ax.spines[["top", "right"]].set_visible(False)
    ax.tick_params(colors=MUTED)
axes[0].set_title(f"SmolLM3-3B, direction layer {layer}, injection on all layers", loc="left", color=INK, fontsize=11)
axes[0].legend(frameon=False, labelcolor=INK)
fig.tight_layout(); fig.savefig(out, dpi=200, facecolor=SURF); print("saved", out)
