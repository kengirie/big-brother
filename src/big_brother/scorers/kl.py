# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright (C) 2026  big-brother contributors
"""First-token KL divergence to the UNMODIFIED model (same definition as Heretic's
KLDivergence scorer: KL(original || edited), batchmean), without depending on Heretic."""

import torch.nn.functional as F
from pydantic import BaseModel, Field

from ..api import Context, DatasetSpecification, Score, Scorer, SingleDatasetSpecification


class Settings(BaseModel):
    prompts: DatasetSpecification = Field(default=SingleDatasetSpecification(dataset="data/raw/harmless_kl.txt"))


class KLDivergence(Scorer):
    settings: Settings

    @property
    def reproducible(self) -> bool:
        return True

    @property
    def score_name(self) -> str:
        return "KL divergence"

    def init(self, ctx: Context) -> None:
        self.prompts = ctx.load_prompts(self.settings.prompts)
        if not self.prompts:
            raise ValueError("KLDivergence: no prompts")
        self._baseline = F.log_softmax(ctx.get_logits(self.prompts).float(), dim=-1).cpu()

    def get_score(self, ctx: Context) -> Score:
        lp = F.log_softmax(ctx.get_logits(self.prompts).float(), dim=-1).cpu()
        kl = F.kl_div(lp, self._baseline, reduction="batchmean", log_target=True).item()
        return Score(value=kl, rich_display=f"[bold]{kl:.4f}[/]", md_display=f"{kl:.4f}")

    def get_baseline_score(self, ctx: Context) -> Score:
        return Score(value=0.0, rich_display="[bold]0[/] [italic](by definition)[/]", md_display="0 *(by definition)*")
