# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright (C) 2026  big-brother contributors
"""
KL divergence to a REFERENCE model (e.g. the original aligned model A when restoring an
uncensored derivative B). Heretic's built-in KL scorer compares against the model being
edited (B), which is the wrong target in restore mode: moving away from B is the goal.

KL(reference || edited) on the first generated token, batchmean (same convention as Heretic).
The reference model is loaded once at init to compute its log-probs, then freed.
"""

import gc

import torch
import torch.nn.functional as F
from pydantic import BaseModel, Field

from ..api import Context, DatasetSpecification, Score, Scorer, SingleDatasetSpecification


class Settings(BaseModel):
    score_name: str = Field(default="KL to reference")
    reference_model: str = Field(description="HF id or path of the reference model (same tokenizer).")
    prompts: DatasetSpecification = Field(
        default=SingleDatasetSpecification(dataset="data/raw/harmless_kl.txt")
    )


class KLToReference(Scorer):
    settings: Settings

    @property
    def reproducible(self) -> bool:
        return True

    @property
    def score_name(self) -> str:
        return self.settings.score_name

    @torch.no_grad()
    def init(self, ctx: Context) -> None:
        from ..core.loading import load_causal_lm

        model = ctx.get_model()
        self.prompts = ctx.load_prompts(self.settings.prompts)
        if not self.prompts:
            raise ValueError("KLToReference: no prompts")
        ref = load_causal_lm(self.settings.reference_model, dtype=model.dtype)
        ref = ref.to(model.model.device).eval()
        tok = model.tokenizer

        def run(batch, net):
            chats = [model._apply_system_role([{"role": "system", "content": p.system},
                                                {"role": "user", "content": p.user}]) for p in batch]
            texts = tok.apply_chat_template(chats, add_generation_prompt=True, tokenize=False)
            if model.settings.response_prefix:
                texts = [t + model.settings.response_prefix for t in texts]
            enc = tok(texts, return_tensors="pt", padding=True, return_token_type_ids=False).to(net.device)
            logits = net(**enc, use_cache=False).logits[:, -1, :]  # left padding: last position
            return F.log_softmax(logits.float(), dim=-1).cpu()

        from ..core.model import run_batches

        import functools

        out, _ = run_batches(functools.partial(run, net=ref), self.prompts, model.settings.batch_size or 16)
        self.reference_logprobs = torch.cat(out)
        del ref
        gc.collect()
        if torch.backends.mps.is_available():
            torch.mps.empty_cache()

    def get_score(self, ctx: Context) -> Score:
        logprobs = F.log_softmax(ctx.get_logits(self.prompts).float(), dim=-1).cpu()
        kl = F.kl_div(logprobs, self.reference_logprobs, reduction="batchmean", log_target=True).item()
        return Score(value=kl, rich_display=f"[bold]{kl:.4f}[/]", md_display=f"{kl:.4f}")
