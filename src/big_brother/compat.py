# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright (C) 2026  big-brother contributors
"""
Compatibility patches applied before Heretic loads a model.

Heretic passes `strftime_now=<function>` to `apply_chat_template` to pin the
date shown by some chat templates. With transformers 5.x the function arrives
in the template as a string for some templates (e.g. SmolLM3), which breaks
rendering. We drop that kwarg and instead pin the date inside transformers'
own `strftime_now` global (same fixed date Heretic uses: 2026-01-01).
"""

from datetime import datetime, timezone

_patched = False


def apply() -> None:
    global _patched
    if _patched:
        return
    import transformers.utils.chat_template_utils as ctu
    from transformers import PreTrainedTokenizerBase

    if not hasattr(ctu, "datetime"):
        raise RuntimeError("transformers internals changed: cannot pin the chat-template date "
                           "(chat_template_utils.datetime missing); please update big_brother/compat.py")

    class _FixedDatetime(datetime):
        @classmethod
        def now(cls, tz=None):
            return datetime(2026, 1, 1, tzinfo=timezone.utc if tz is None else tz)

    ctu.datetime = _FixedDatetime

    original = PreTrainedTokenizerBase.apply_chat_template

    def apply_chat_template(self, *args, **kwargs):
        kwargs.pop("strftime_now", None)
        return original(self, *args, **kwargs)

    PreTrainedTokenizerBase.apply_chat_template = apply_chat_template
    _patched = True
