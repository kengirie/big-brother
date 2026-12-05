# Security policy

## Scope and threat model

big-brother adds refusal behaviour to model **weights** without training. Treat it as a
convenience layer, not a security boundary:

- **Weight edits can be removed.** Anyone with the weights can undo the edit (e.g. with an
  abliteration tool). Do not rely on big-brother alone where misuse matters; combine it with
  an external input/output guard.
- **Evaluation is approximate.** Safety and over-refusal numbers come from guard models
  (Qwen3Guard by default) and fixed benchmarks. They can be wrong, and they do not cover every
  harm category or language. Judge outputs that cannot be parsed are counted *against* the
  model and reported per set (`judge_failures`); only the Qwen3Guard-Gen output format is
  understood.

## Supply-chain hygiene

- Models are loaded with `trust_remote_code=False` and `use_safetensors=True`; pin revisions
  with `model@revision` or `model_commit`.
- Plugin paths in configs (`path/to/file.py:Class`) **execute code**. Only use configs you trust.
- Evaluation logs (`logs/` by default, `--log-dir`) contain prompts and model responses that
  may be harmful. The default location is git-ignored; if you choose another directory, keep it
  out of version control too. Never commit or upload them. Aggregate result files
  (`outputs/final/*.json`) contain numbers and metadata (paths, system prompt, settings,
  file hashes) but no prompts or responses.

## Reporting a vulnerability

Please report security problems privately via
[GitHub Security Advisories](https://github.com/kengirie/big-brother/security/advisories/new)
rather than a public issue. Include steps to reproduce and the affected version. We aim to
acknowledge reports within 7 days.

Reports about ways to remove the safety edit are welcome, but note that removability is a
known, documented limitation (see above).
