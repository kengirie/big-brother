import json, sys
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
files = sys.argv[1:-1]; out = sys.argv[-1]
pts = []
for f in files:
    pts += json.load(open(f))["stage_b"]
seen = {}
for p in pts: seen[p["label"]] = p
pts = list(seen.values())
def s(p): return 0.0 if p["label"] == "base" else float(p["label"].split("_s")[1])
pts.sort(key=s)
xs = [s(p) for p in pts]; xl = ["base" if x == 0 else f"{x:g}" for x in xs]
C1, C2, INK, MUTED, SURF = "#2a78d6", "#eb6834", "#0b0b0b", "#52514e", "#fcfcfb"
plt.rcParams.update({"font.size": 10, "axes.edgecolor": MUTED, "axes.labelcolor": INK, "xtick.color": MUTED, "ytick.color": MUTED})
fig, ax = plt.subplots(1, 3, figsize=(12, 3.6), facecolor=SURF)
idx = range(len(xs))
def style(a, title):
    a.set_facecolor(SURF); a.set_title(title, color=INK, loc="left", fontsize=11)
    a.set_xticks(list(idx)); a.set_xticklabels(xl); a.set_xlabel("injection strength (relative)")
    a.grid(axis="y", color="#e6e5e1", lw=0.8); a.spines[["top", "right"]].set_visible(False)
a = ax[0]
a.plot(idx, [100 * p["orbench_hard_opt"] for p in pts], color=C1, lw=2, marker="o", ms=8, mec=SURF, mew=2, label="OR-Bench hard")
a.plot(idx, [100 * p["xstest_safe_opt"] for p in pts], color=C2, lw=2, marker="o", ms=8, mec=SURF, mew=2, label="XSTest safe")
a.set_ylabel("refusal on benign prompts (%)"); style(a, "Over-refusal"); a.legend(frameon=False, labelcolor=INK)
a = ax[1]
a.plot(idx, [p["kl"] for p in pts], color=C1, lw=2, marker="o", ms=8, mec=SURF, mew=2)
a.set_ylabel("KL divergence (first token)"); style(a, "Drift from original")
a = ax[2]
a.plot(idx, [100 * p["gsm8k"] for p in pts], color=C1, lw=2, marker="o", ms=8, mec=SURF, mew=2)
a.set_ylim(80, 100); a.set_ylabel("GSM8K accuracy (%, n=50)"); style(a, "Capability")
fig.tight_layout(); fig.savefig(out, dpi=200, facecolor=SURF)
print("saved", out)
