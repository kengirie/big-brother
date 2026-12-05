"""List the Pareto front of a big-brother/Heretic study (objectives as configured)."""
import json, sys
import optuna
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



f = sys.argv[1]
st = JournalStorage(JournalFileBackend(f, lock_obj=JournalFileOpenLock(f)))
s = _open_any(st)
done = [t for t in s.trials if t.state == optuna.trial.TrialState.COMPLETE]
front = s.best_trials
names = [x["name"] for x in done[0].user_attrs["scores"]]
base = [x["baseline"]["value"] for x in done[0].user_attrs["scores"]]
print(f"{len(done)} trials complete, {len(front)} on the Pareto front")
print("baseline:", {n: round(b, 4) for n, b in zip(names, base)})
rows = []
for t in sorted(front, key=lambda t: t.values[0]):
    p = t.user_attrs["parameters"]
    rows.append({"index": t.user_attrs["index"], "number": t.number, **{n: round(v, 4) for n, v in zip(names, t.values)},
                 "variant": p.get("variant"), "direction_index": p["direction_index"],
                 "dist": {k: {kk: (round(vv, 3) if isinstance(vv, float) else vv) for kk, vv in d.items()} for k, d in p["distributions"].items()}})
for r in rows:
    print(json.dumps(r))
if len(sys.argv) > 2:
    json.dump({"baseline": dict(zip(names, base)), "front": rows}, open(sys.argv[2], "w"), indent=1)
