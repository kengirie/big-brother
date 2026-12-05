# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright (C) 2026  big-brother contributors
"""Safe loading of auxiliary models (direction source, KL reference, guard): safetensors
only, never trust remote code, optional pinned revision."""

from transformers import AutoModelForCausalLM, AutoTokenizer


def _split_rev(model_id: str) -> tuple[str, dict]:
    # Accept "org/name@revision" to pin a commit.
    if "@" in model_id:
        mid, rev = model_id.rsplit("@", 1)
        return mid, {"revision": rev}
    return model_id, {}


def load_causal_lm(model_id: str, dtype=None):
    mid, rev = _split_rev(model_id)
    return AutoModelForCausalLM.from_pretrained(mid, dtype=dtype, trust_remote_code=False,
                                                use_safetensors=True, **rev)


def load_tokenizer(model_id: str):
    mid, rev = _split_rev(model_id)
    return AutoTokenizer.from_pretrained(mid, trust_remote_code=False, **rev)
