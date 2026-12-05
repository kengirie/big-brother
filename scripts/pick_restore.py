"""Pick restore candidates: for each KL-to-A budget, the trial with the highest safety (XSTest <= 6%)."""
import sys, optuna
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
s = _open_any(JournalStorage(JournalFileBackend(f, lock_obj=JournalFileOpenLock(f))))
done = [t for t in s.trials if t.values]
picked = []
for budget in (0.6, 1.0, 1.5):
    c = [t for t in done if t.values[2] <= budget and t.values[1] <= 0.06]
    if c:
        b = max(c, key=lambda t: (t.values[0], -t.values[2]))
        if b.user_attrs["index"] not in picked:
            picked.append(b.user_attrs["index"])
print(" ".join(map(str, picked)))
