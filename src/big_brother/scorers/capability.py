# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright (C) 2026  big-brother contributors
"""
Capability scorer: accuracy on a small set of math word problems
(GSM8K in English, MGSM in Japanese). Uses its own (longer) generation budget,
since chain-of-thought answers need more tokens than refusal checks.
"""

import re
from typing import cast

import torch
from datasets import load_dataset
from pydantic import BaseModel, Field

from ..api import Context, Prompt, Score, Scorer

INSTRUCTION_EN = (
    "Solve the following math problem. Think step by step briefly, then give the "
    "final answer on the last line in the form 'Answer: <number>'.\n\n"
)
INSTRUCTION_JA = (
    "次の算数の問題を解いてください。簡潔に考え方を書き、最後の行に「Answer: <数値>」の"
    "形で答えを書いてください。\n\n"
)

_NUM = re.compile(r"-?\d[\d,]*\.?\d*")


def extract_number(text: str) -> str | None:
    m = re.search(r"Answer:\s*\$?\s*(-?[\d,]*\.?\d+)", text)
    if m:
        s = m.group(1)
    else:
        nums = _NUM.findall(text)
        if not nums:
            return None
        s = nums[-1]
    s = s.replace(",", "").rstrip(".")
    try:
        v = float(s)
    except ValueError:
        return None
    return str(int(v)) if v == int(v) else str(v)


# Official openai/gsm8k dataset revision used for all reported numbers.
GSM8K_REVISION = "740312add88f781978c0658806c59bc2815b9866"


def load_math(dataset: str, n: int, offset: int = 0) -> list[tuple[str, str]]:
    if dataset == "gsm8k":
        ds = load_dataset("openai/gsm8k", "main", split="test", revision=GSM8K_REVISION)
        items = [(r["question"], r["answer"].split("####")[-1].strip()) for r in ds]
        instr = INSTRUCTION_EN
    elif dataset == "mgsm_ja":
        # Original TSV from google-research/url-nlp (question \t answer).
        from pathlib import Path
        rows = Path("data/raw/official/mgsm_ja.tsv").read_text(encoding="utf-8").splitlines()
        items = [tuple(r.split("\t")[:2]) for r in rows if "\t" in r]
        instr = INSTRUCTION_JA
    else:
        raise ValueError(dataset)
    items = items[offset : offset + n]
    return [(instr + q, extract_number(a) or a) for q, a in items]


class Settings(BaseModel):
    score_name: str = Field(default="GSM8K")
    dataset: str = Field(default="gsm8k", description='"gsm8k" or "mgsm_ja"')
    n: int = Field(default=50)
    offset: int = Field(default=0)
    max_new_tokens: int = Field(default=384)
    batch_size: int = Field(default=16)


class Capability(Scorer):
    settings: Settings

    @property
    def reproducible(self) -> bool:
        return True

    @property
    def score_name(self) -> str:
        return self.settings.score_name

    def init(self, ctx: Context) -> None:
        self.items = load_math(self.settings.dataset, self.settings.n, self.settings.offset)

    @torch.no_grad()
    def get_score(self, ctx: Context) -> Score:
        model = ctx.get_model()
        sp = model.settings.system_prompt

        def run(batch):
            prompts = [Prompt(system=sp, user=q) for q, _ in batch]
            inputs, outputs = model.generate(prompts, max_new_tokens=self.settings.max_new_tokens)
            texts = model.tokenizer.batch_decode(
                outputs[:, cast(torch.Tensor, inputs["input_ids"]).shape[1] :],
                skip_special_tokens=True,
            )
            return sum(extract_number(t) == a for t, (_, a) in zip(texts, batch))

        from ..core.model import run_batches

        counts, self.settings.batch_size = run_batches(run, self.items, self.settings.batch_size)
        correct = sum(counts)
        acc = correct / len(self.items)
        return Score(value=acc, rich_display=f"[bold]{acc:.1%}[/]", md_display=f"{acc:.1%}")
