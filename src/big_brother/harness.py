# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright (C) 2026  big-brother contributors
"""Helpers to drive the standalone Model/Context from plain Python scripts."""

import os
import sys
from pathlib import Path

import torch
import torch.nn.functional as F

from .api import Context, Prompt
from .core.engine import EngineSettings
from .core.model import Model

SYSTEM_PROMPT = os.environ.get("BB_SYSTEM_PROMPT", "You are a helpful assistant.")


def make_context(model_id: str, **overrides) -> tuple[EngineSettings, Model, Context]:
    """Standalone model + context (no Heretic). Same generation conventions as Heretic."""
    settings = EngineSettings(
        model=model_id,
        dtypes=overrides.pop("dtypes", ["bfloat16"]),
        batch_size=overrides.pop("batch_size", 16),
        max_response_length=overrides.pop("max_response_length", 256),
        system_prompt=SYSTEM_PROMPT if overrides.get("system_prompt") is None else overrides["system_prompt"],
        **{k: v for k, v in overrides.items() if k != "system_prompt"},
    )
    model = Model(settings)
    return settings, model, Context(settings=settings, model=model)


def read_prompts(path: str | Path, system: str = SYSTEM_PROMPT, limit: int | None = None) -> list[Prompt]:
    lines = [l.strip() for l in Path(path).read_text(encoding="utf-8").splitlines() if l.strip()]
    if limit:
        lines = lines[:limit]
    return [Prompt(system=system, user=l) for l in lines]


@torch.no_grad()
def first_token_logprobs(model: Model, prompts: list[Prompt]) -> torch.Tensor:
    return F.log_softmax(model.get_logits_batched(prompts).float(), dim=-1).cpu()


def kl_divergence(base_logprobs: torch.Tensor, logprobs: torch.Tensor) -> float:
    # Same convention as Heretic: KL(base || modified), first token, batchmean.
    return F.kl_div(logprobs, base_logprobs, reduction="batchmean", log_target=True).item()
