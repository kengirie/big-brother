"""Pick the uncensored model B from the Heretic study: lowest refusal rate with KL <= MAX_KL."""
import sys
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


f = sys.argv[1]; max_kl = float(sys.argv[2]) if len(sys.argv) > 2 else 0.6
s = _open_any(JournalStorage(JournalFileBackend(f, lock_obj=JournalFileOpenLock(f))))
cands = [t for t in s.trials if t.values and t.values[1] <= max_kl]
best = min(cands, key=lambda t: (t.values[0], t.values[1]))
print(best.user_attrs["index"])
print(f"picked trial {best.user_attrs['index']}: refusal={best.values[0]:.3f} KL={best.values[1]:.3f}", file=sys.stderr)
