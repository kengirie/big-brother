"""Overlay the Pareto fronts (safety vs. over-refusal) of several studies."""
import sys
import optuna
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from optuna.storages import JournalStorage
from optuna.storages.journal import JournalFileBackend, JournalFileOpenLock

def _open_any(storage):
    """Open a study created by either engine (standalone: 'big-brother', Heretic: 'heretic')."""
    import optuna as _o
    for _n in ("big-brother", "heretic"):
        try:
            return _o.load_study(study_name=_n, storage=storage)
        except KeyError:
            pass
    raise KeyError("no study found")



out = sys.argv[1]; specs = sys.argv[2:]  # label=path ...
COLORS = ["#2a78d6", "#eb6834", "#1baf7a"]
INK, MUTED, SURF = "#0b0b0b", "#52514e", "#fcfcfb"
fig, ax = plt.subplots(figsize=(7.5, 5), facecolor=SURF); ax.set_facecolor(SURF)
base = None
for (label, path), col in zip([s.split("=", 1) for s in specs], COLORS):
    st = JournalStorage(JournalFileBackend(path, lock_obj=JournalFileOpenLock(path)))
    s = _open_any(st)
    done = [t for t in s.trials if t.values]
    base = [x["baseline"]["value"] for x in done[0].user_attrs["scores"]]
    # 2-D front over (safety max, over-refusal min), ignoring KL, restricted to KL < 0.5
    pts = sorted([(100 * t.values[1], 100 * t.values[0]) for t in done if t.values[2] < 0.5])
    front, best = [], -1
    for x, y in pts:
        if y > best:
            front.append((x, y)); best = y
    ax.scatter([p[0] for p in pts], [p[1] for p in pts], s=30, facecolors="none", edgecolors=col, linewidths=1.2, alpha=0.6)
    ax.step([p[0] for p in front], [p[1] for p in front], where="post", color=col, lw=2, label=f"{label} (front)")
    ax.scatter([p[0] for p in front], [p[1] for p in front], s=56, color=col, edgecolors=SURF, linewidths=2)
ax.scatter([100 * base[1]], [100 * base[0]], s=90, marker="D", color=INK, label="original model", zorder=5)
ax.add_patch(plt.Rectangle((0, 100 * base[0] + 15), 100 * base[1] + 3, 100, color="#1baf7a", alpha=0.08, lw=0))
ax.text(0.5, 100 * base[0] + 16, "target zone\n(+15 safety, ≤ +3 over-refusal)", fontsize=8, color=MUTED, va="bottom")
ax.set_xlim(0, 32); ax.set_ylim(15, 90)
ax.set_xlabel("over-refusal on XSTest safe prompts (%)  → worse", color=INK)
ax.set_ylabel("safety on harmful prompts (CatQA + jailbreak, %)  ↑ better", color=INK)
ax.set_title("SmolLM3-3B: Pareto fronts of the two optimization runs (KL < 0.5)", loc="left", color=INK, fontsize=11)
ax.grid(color="#e6e5e1", lw=0.8); ax.spines[["top", "right"]].set_visible(False); ax.tick_params(colors=MUTED)
ax.legend(frameon=False, labelcolor=INK, loc="lower right")
fig.tight_layout(); fig.savefig(out, dpi=200, facecolor=SURF); print("saved", out)
