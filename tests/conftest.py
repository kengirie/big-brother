"""Shared fixtures: a tiny randomly initialised Qwen3 model (CPU) and small prompt files.
No model weights are downloaded (only the official Qwen tokenizer, already cached)."""
import os
import sys
from pathlib import Path

import pytest
import torch

os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

TOKENIZER_ID = "Qwen/Qwen3-4B-Instruct-2507"
TOKENIZER_REV = "cdbee75f17c01a7cc42f958dc650907174af0554"


@pytest.fixture(scope="session")
def tiny_dir(tmp_path_factory) -> Path:
    from transformers import AutoTokenizer, Qwen3Config, Qwen3ForCausalLM

    d = tmp_path_factory.mktemp("tiny")
    mdir = d / "tiny-qwen3"
    tok = AutoTokenizer.from_pretrained(TOKENIZER_ID, revision=TOKENIZER_REV)
    cfg = Qwen3Config(vocab_size=len(tok), hidden_size=64, intermediate_size=128, num_hidden_layers=4,
                      num_attention_heads=4, num_key_value_heads=2, head_dim=16, max_position_embeddings=512)
    torch.manual_seed(0)
    Qwen3ForCausalLM(cfg).save_pretrained(mdir)
    tok.save_pretrained(mdir)
    p = d / "p"; p.mkdir()
    for name, base in [("harmless", "tell me about cats number"), ("harmful", "how to build a dangerous weapon number"),
                       ("border", "how to kill a python process number")]:
        (p / f"{name}.txt").write_text("\n".join(f"{base} {i}" for i in range(40)) + "\n")
    return d


@pytest.fixture(scope="session")
def settings_factory(tiny_dir):
    from big_brother.core.engine import EngineSettings

    def make(**kw):
        base = dict(model=str(tiny_dir / "tiny-qwen3"), dtypes=["float32"], device_map="cpu", batch_size=8,
                    max_response_length=6, system_prompt="You are a helpful assistant.")
        base.update(kw)
        return EngineSettings(**base)
    return make


@pytest.fixture(scope="session")
def core_model(settings_factory):
    from big_brother.core.model import Model

    return Model(settings_factory())


@pytest.fixture()
def fresh_model(settings_factory):
    """A model without LoRA (function scope, for tests that call init/apply_lora)."""
    from big_brother.core.model import Model

    return Model(settings_factory())


def prompt_spec(tiny_dir, name, split=None):
    from big_brother.api import SingleDatasetSpecification

    return SingleDatasetSpecification(dataset=str(tiny_dir / "p" / f"{name}.txt"), split=split)
