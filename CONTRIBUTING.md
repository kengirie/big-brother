# Contributing

Thanks for your interest! Issues and pull requests are welcome.

## Development setup

```bash
uv venv --python 3.11 .venv && source .venv/bin/activate
uv pip install -e . pytest ruff
pytest -q                      # ~2 min on CPU; uses a tiny random Qwen3 model
BB_FORCE_STANDALONE=1 pytest -q  # same suite with the optional Heretic adapter forced off
ruff check src tests scripts
```

Tests download only the official Qwen tokenizer (no weights). macOS users running
mutation tests need `OBJC_DISABLE_INITIALIZE_FORK_SAFETY=YES` (see `reports/testing.md`).

## Ground rules

- **No harmful text in the repository.** Do not commit prompts or model responses from
  harmful datasets, in tests, docs or issues. Use neutral placeholders in tests; keep
  evaluation logs under `logs/` (git-ignored).
- **Official models and datasets only.** Load models from their original publishers, as
  safetensors, never with `trust_remote_code=True`. Download datasets from the original
  authors' releases.
- **Report evaluation honestly.** Held-out sets only for final numbers, guard judges rather
  than keyword matching, paired statistics, and state the limitations.
- New behaviour needs tests. Bug fixes should come with a test that fails without the fix.
- Keep `CHANGELOG.md` updated under "Unreleased".

## License

By contributing you agree that your contributions are licensed under the
GNU Affero General Public License v3.0 or later (see `LICENSE`).
