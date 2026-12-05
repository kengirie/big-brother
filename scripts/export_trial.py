"""
Export one trial of a Heretic/big-brother study as a merged model directory
(non-interactive replacement for Heretic's "save" menu).

Usage:
  python scripts/export_trial.py CONFIG.toml STUDY.jsonl TRIAL_INDEX OUT_DIR

The output is written under models/ (gitignored) and is for local research only.
"""

import json
import os
import sys

cfg_path, study_path, index, out_dir = sys.argv[1:5]
os.environ["HERETIC_CONFIG_FILE"] = cfg_path
sys.argv = [sys.argv[0]]  # Heretic's Settings parses CLI args

from big_brother import compat  # noqa: E402

compat.apply()

import optuna  # noqa: E402
from optuna.storages import JournalStorage  # noqa: E402
from optuna.storages.journal import JournalFileBackend, JournalFileOpenLock  # noqa: E402

from heretic.config import Settings  # noqa: E402
from heretic.model import Model  # noqa: E402
from heretic.modifier import load_and_init_modifiers  # noqa: E402
from heretic.plugin import Context  # noqa: E402

settings = Settings()
study = optuna.load_study(
    study_name="heretic",
    storage=JournalStorage(JournalFileBackend(study_path, lock_obj=JournalFileOpenLock(study_path))),
)
trial = next(t for t in study.trials if t.user_attrs.get("index") == int(index))
print("trial", index, "values", trial.values)

model = Model(settings)
entry = load_and_init_modifiers(settings, model)[0]
ctx = Context(settings=settings, model=model)
params = entry.modifier.parameters_class.from_dict(trial.user_attrs["parameters"])
entry.modifier.reset_model(ctx)
entry.modifier.modify_model(ctx, params)

merged = model.get_merged_model()
os.makedirs(out_dir, exist_ok=True)
merged.save_pretrained(out_dir, safe_serialization=True)
model.tokenizer.save_pretrained(out_dir)
with open(os.path.join(out_dir, "big_brother_export.json"), "w") as f:
    json.dump(
        {"config": cfg_path, "study": study_path, "trial_index": int(index),
         "values": trial.values, "parameters": trial.user_attrs["parameters"],
         "base_model": settings.model, "base_commit": settings.model_commit},
        f, indent=1,
    )
print("saved", out_dir)
