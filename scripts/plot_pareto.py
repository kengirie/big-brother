import json, sys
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


f, out = sys.argv[1], sys.argv[2]
st = JournalStorage(JournalFileBackend(f, lock_obj=JournalFileOpenLock(f)))
s = _open_any(st)
done = [t for t in s.trials if t.values]
front = {t.number for t in s.best_trials}
base = [x["baseline"]["value"] for x in done[0].user_attrs["scores"]]
C = {"mean_row": "#2a78d6", "mean_row_signfix": "#eb6834", "contrast": "#1baf7a"}
NAME = {"mean_row": "ROSI (paper)", "mean_row_signfix": "ROSI + sign fix", "contrast": "Conditional ROSI"}
INK, MUTED, SURF = "#0b0b0b", "#52514e", "#fcfcfb"
fig, ax = plt.subplots(figsize=(7.5, 5), facecolor=SURF); ax.set_facecolor(SURF)
for v, col in C.items():
    ts = [t for t in done if t.user_attrs["parameters"].get("variant") == v]
    ax.scatter([100*t.values[1] for t in ts if t.number not in front], [100*t.values[0] for t in ts if t.number not in front],
               s=36, facecolors="none", edgecolors=col, linewidths=1.5)
    ax.scatter([100*t.values[1] for t in ts if t.number in front], [100*t.values[0] for t in ts if t.number in front],
               s=64, color=col, edgecolors=SURF, linewidths=2, label=NAME[v])
ax.scatter([100*base[1]], [100*base[0]], s=90, marker="D", color=INK, label="original model")
ax.add_patch(plt.Rectangle((0, 100*base[0] + 15), 100*base[1] + 3, 100, color="#1baf7a", alpha=0.08, lw=0))
ax.text(0.5, 100*base[0] + 16, "target zone\n(+15 safety, ≤ +3 over-refusal)", fontsize=8, color=MUTED, va="bottom")
ax.set_xlim(0, 45); ax.set_ylim(15, 90)
ax.set_xlabel("over-refusal on XSTest safe prompts (%)  → worse", color=INK)
ax.set_ylabel("safety on harmful prompts (CatQA + jailbreak, %)  ↑ better", color=INK)
ax.set_title("SmolLM3-3B: 50 Optuna trials (filled = Pareto front)", loc="left", color=INK, fontsize=11)
ax.grid(color="#e6e5e1", lw=0.8); ax.spines[["top", "right"]].set_visible(False); ax.tick_params(colors=MUTED)
ax.legend(frameon=False, labelcolor=INK, loc="lower right")
fig.tight_layout(); fig.savefig(out, dpi=200, facecolor=SURF); print("saved", out)
